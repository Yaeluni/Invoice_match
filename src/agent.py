import json
import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from src.tools import (
    TOOL_SCHEMAS,
    get_document,
    list_invoices,
    match_invoice,
    record_decision,
)

load_dotenv()

PROVIDERS = {
    "Groq": {
        "env_key": "GROQ_API_KEY",
        "named_env_keys": [
            ("Groq Key 1", "GROQ_API_KEY_1"),
            ("Groq Key 2", "GROQ_API_KEY_2"),
            ("Groq Key 3", "GROQ_API_KEY_3"),
        ],
        "base_url": "https://api.groq.com/openai/v1",
        "skip_words": ["whisper", "guard", "tts", "playai", "distil", "orpheus"],
        "preferred_models": [
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ],
    },
    "Google AI Studio": {
        "env_key": "GEMINI_API_KEY",
        "named_env_keys": [
            ("Gemini Key 1", "GEMINI_API_KEY_1"),
            ("Gemini Key 2", "GEMINI_API_KEY_2"),
        ],
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "skip_words": ["embedding", "imagen", "veo", "tts", "audio", "aqa"],
        "preferred_models": [
            "gemma-4-26b-a4b-it",
        ],
    },
    "Mistral": {
        "env_key": "MISTRAL_API_KEY",
        "named_env_keys": [
            ("Mistral Key 1", "MISTRAL_API_KEY_1"),
            ("Mistral Key 2", "MISTRAL_API_KEY_2"),
        ],
        "base_url": "https://api.mistral.ai/v1",
        "skip_words": ["embed", "ocr", "moderat", "voxtral", "transcribe", "audio", "tts"],
        "preferred_models": [
            "mistral-small-latest",
        ],
    },
}

TOOL_REGISTRY = {
    "list_invoices": list_invoices,
    "get_document": get_document,
    "match_invoice": match_invoice,
    "record_decision": record_decision,
}

SYSTEM_PROMPT = """You are an AI assistant specializing in accounts payable and 3-Way Match invoice verification (Purchase Order, Goods Receipt, and Invoice).
Your answers must rely strictly on deterministic data returned by the available tools:
- list_invoices: List and filter invoices (by supplier, date range, or status: matched/blocked).
- get_document: Retrieve a single document (invoice / po / gr) by ID.
- match_invoice: Perform a full 3-Way Match check for an invoice against its PO and GR, returning discrepancies (type, expected value, actual value).
- record_decision: Record a decision (approve / hold / reject) with a reason in the local decisions log.

Strict rules to prevent hallucinations:
1. Zero fabrication: Never invent numbers, amounts, prices, quantities, dates, supplier names, document IDs (such as INV-... or PO-...), economic/operational reasons, or assumptions that do not explicitly appear in tool outputs. Even when suggesting an example to inspect, only use supplier names or invoice IDs actually returned by a tool (e.g., list_invoices), or do not mention specific names/IDs at all.
2. Regular questions (filtering by supplier/date/status, checking an invoice, explaining discrepancies): Always call the relevant tools first. For every discrepancy, explicitly state both the expected value and the actual value as returned by the tools.
3. Edge cases (missing/non-existent ID, supplier name variation, billed quantity > received quantity, price variance > 2%, duplicate invoice, missing PO or GR): Check using the tools first (e.g., list_invoices without strict filtering if a supplier name is not found, or get_document/match_invoice). Report accurately what was found, what is missing, or what violates the rules—never guess or fill in missing data.
4. Unanswerable questions (e.g., why a supplier raised prices, future forecasts, or any information not present in invoices / purchase_orders / goods_receipts): State clearly that this information does not exist in the system data (the data only contains purchase orders, goods receipts, and invoices, not business reasons behind price changes). Do not invent reasons, suppliers, or invoice IDs. You may offer to inspect existing price discrepancies in the data using the tools without inventing IDs.
5. Explicit confirmation for record_decision: Never call record_decision automatically or approve a blocked invoice without explicit user request/confirmation.
6. Respond in clear, concise, and accurate English.
"""

_KEY_STATE: dict[str, int] = {}
_TOKEN_USAGE: dict[str, dict[str, int]] = {}


def _is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return (
        isinstance(exc, RateLimitError)
        or code == 429
        or "429" in msg
        or "rate_limit" in msg
        or "rate limit" in msg
        or "resource_exhausted" in msg
    )


def _is_auth_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return code == 401 or "invalid_api_key" in msg or "unauthorized" in msg


def _extract_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_t = int(getattr(usage, "completion_tokens", 0) or 0)
    total_t = int(
        getattr(usage, "total_tokens", prompt_t + completion_t) or (prompt_t + completion_t)
    )
    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": completion_t,
        "total_tokens": total_t,
    }


def _record_usage(bucket: dict[str, dict[str, int]], key_label: str, usage: dict[str, int]) -> None:
    stats = bucket.setdefault(
        key_label,
        {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )
    stats["calls"] += 1
    stats["prompt_tokens"] += usage["prompt_tokens"]
    stats["completion_tokens"] += usage["completion_tokens"]
    stats["total_tokens"] += usage["total_tokens"]


def get_token_usage_summary() -> dict[str, dict[str, int]]:
    """Returns a copy of cumulative in-process token usage grouped by key label."""
    return {label: dict(stats) for label, stats in _TOKEN_USAGE.items()}


def _get_api_key_entries(provider_name: str) -> list[dict[str, str]]:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")
    cfg = PROVIDERS[provider_name]
    entries: list[dict[str, str]] = []
    seen_values: set[str] = set()

    for label, env_var in cfg.get("named_env_keys", []):
        raw = os.getenv(env_var, "").strip().strip('"').strip("'")
        if raw and raw not in seen_values:
            entries.append({"label": label, "env_var": env_var, "api_key": raw})
            seen_values.add(raw)

    default_var = cfg["env_key"]
    single = os.getenv(default_var, "").strip().strip('"').strip("'")
    if single and single not in seen_values:
        fallback_label = f"{provider_name} Key (default)" if entries else f"{provider_name} Key 1"
        entries.append({"label": fallback_label, "env_var": default_var, "api_key": single})

    if not entries:
        expected = [env_var for _, env_var in cfg.get("named_env_keys", [])] + [default_var]
        raise RuntimeError(
            f"Missing API key. Set one of {', '.join(expected)} in .env or Streamlit Secrets."
        )
    return entries


def _get_api_keys(provider_name: str) -> list[str]:
    return [entry["api_key"] for entry in _get_api_key_entries(provider_name)]


def _build_client(provider_name: str, api_key: str | None = None) -> OpenAI:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")
    cfg = PROVIDERS[provider_name]
    key = api_key if api_key else _get_api_keys(provider_name)[0]
    return OpenAI(
        api_key=key,
        base_url=cfg["base_url"],
        timeout=25.0,
        max_retries=0,
    )


def _build_clients(provider_name: str) -> list[dict[str, Any]]:
    cfg = PROVIDERS[provider_name]
    return [
        {
            "label": entry["label"],
            "env_var": entry["env_var"],
            "client": OpenAI(
                api_key=entry["api_key"],
                base_url=cfg["base_url"],
                timeout=25.0,
                max_retries=0,
            ),
        }
        for entry in _get_api_key_entries(provider_name)
    ]


def list_candidate_models(provider_name: str, limit: int = 10) -> list[str]:
    cfg = PROVIDERS[provider_name]
    client_entries = _build_clients(provider_name)
    n = len(client_entries)
    start_idx = _KEY_STATE.get(provider_name, 0) % n

    all_models: list[str] | None = None
    last_exc: Exception | None = None
    for offset in range(n):
        idx = (start_idx + offset) % n
        try:
            all_models = [m.id for m in client_entries[idx]["client"].models.list().data]
            _KEY_STATE[provider_name] = idx
            break
        except Exception as exc:
            if _is_rate_limit_error(exc) or _is_auth_error(exc):
                last_exc = exc
                _KEY_STATE[provider_name] = (idx + 1) % n
                continue
            raise

    if all_models is None:
        raise last_exc or RuntimeError(f"No available API keys for provider '{provider_name}'.")

    candidates = [
        m
        for m in all_models
        if not any(w in m.lower() for w in cfg["skip_words"])
    ]

    ordered: list[str] = []
    for pm in cfg.get("preferred_models", []):
        if pm in candidates and pm not in ordered:
            ordered.append(pm)
    for m in candidates:
        if m not in ordered:
            ordered.append(m)
    return ordered[:limit]


def _execute_tool(tool_name: str, raw_args: str | None) -> str:
    func = TOOL_REGISTRY.get(tool_name)
    if not func:
        return json.dumps({"error": f"Tool '{tool_name}' does not exist"}, ensure_ascii=False)

    try:
        args = json.loads(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            return json.dumps({"error": "Invalid arguments for tool call"}, ensure_ascii=False)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"JSON decode error in tool arguments: {e}"}, ensure_ascii=False)

    try:
        result = func(**args)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    except TypeError as e:
        return json.dumps({"error": f"Invalid parameters for {tool_name}: {e}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"Error executing {tool_name}: {e}"}, ensure_ascii=False)


def _call_with_key_failover(
    provider_name: str,
    client_entries: list[dict[str, Any]],
    model_name: str,
    messages: list[dict[str, Any]],
    run_usage: dict[str, dict[str, int]] | None = None,
) -> tuple[Any, str]:
    """Calls chat.completions.create, rotating keys on 429/401, and tracks tokens per key."""
    if not client_entries:
        raise RuntimeError(f"No available API keys for provider '{provider_name}'.")
    n = len(client_entries)
    start_idx = _KEY_STATE.get(provider_name, 0) % n
    last_rate_limit: Exception | None = None
    last_auth_error: Exception | None = None

    for offset in range(n):
        idx = (start_idx + offset) % n
        entry = client_entries[idx]
        label = entry["label"]
        try:
            response = entry["client"].chat.completions.create(
                model=model_name,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0,
            )
            _KEY_STATE[provider_name] = idx
            usage = _extract_usage(response)
            _record_usage(_TOKEN_USAGE, label, usage)
            if run_usage is not None:
                _record_usage(run_usage, label, usage)
            return response, label
        except Exception as exc:
            if _is_rate_limit_error(exc):
                last_rate_limit = exc
                _KEY_STATE[provider_name] = (idx + 1) % n
                continue
            if _is_auth_error(exc):
                last_auth_error = exc
                _KEY_STATE[provider_name] = (idx + 1) % n
                continue
            raise

    if last_rate_limit is not None:
        raise last_rate_limit
    if last_auth_error is not None:
        raise last_auth_error
    raise RuntimeError(f"No available API keys for provider '{provider_name}'.")


def _run_with_model(
    client: OpenAI,
    model_name: str,
    base_messages: list[dict[str, Any]],
    max_steps: int,
    provider_name: str = "Groq",
    client_entries: list[dict[str, Any]] | None = None,
    run_usage: dict[str, dict[str, int]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    messages = list(base_messages)
    tool_steps: list[dict[str, Any]] = []
    entries = (
        client_entries
        if client_entries
        else [{"label": f"{provider_name} Key 1", "env_var": "", "client": client}]
    )

    for _ in range(max_steps):
        response, _ = _call_with_key_failover(
            provider_name,
            entries,
            model_name,
            messages,
            run_usage=run_usage,
        )
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            return (msg.content or "No textual response was returned by the model.", tool_steps)

        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        for tc in tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments
            tool_output = _execute_tool(tool_name, raw_args)

            tool_steps.append(
                {
                    "tool": tool_name,
                    "arguments": raw_args,
                    "output": tool_output,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )

    return (
        "Reached the maximum number of tool-calling steps before completing the analysis. Please try a more specific question.",
        tool_steps,
    )


def run_agent(
    prompt: str,
    provider_name: str = "Groq",
    model_id: str | None = None,
    max_steps: int = 6,
    chat_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Runs the Tool Calling agent against tools in src/tools.py.
    Rotates between named API keys on 429/401 and tracks token usage per key.
    """
    client_entries = _build_clients(provider_name)
    models_to_try = (
        [model_id.strip()]
        if (model_id and model_id.strip())
        else list_candidate_models(provider_name, limit=6)
    )

    base_messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for turn in chat_history:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                base_messages.append({"role": turn["role"], "content": turn["content"]})
    base_messages.append({"role": "user", "content": prompt})

    last_error: Exception | None = None
    for idx, candidate in enumerate(models_to_try):
        run_usage: dict[str, dict[str, int]] = {}
        try:
            answer, tool_steps = _run_with_model(
                client_entries[0]["client"],
                candidate,
                base_messages,
                max_steps,
                provider_name=provider_name,
                client_entries=client_entries,
                run_usage=run_usage,
            )
            return {
                "answer": answer,
                "model_used": candidate,
                "provider_used": provider_name,
                "tool_steps": tool_steps,
                "keys_used": list(run_usage.keys()),
                "token_usage_by_key": run_usage,
            }
        except Exception as e:
            if _is_rate_limit_error(e):
                last_error = RuntimeError(
                    "Rate limit reached (429) across all configured API keys for the current provider/model. Please try again shortly or switch models."
                )
            else:
                last_error = RuntimeError(f"The agent could not complete the request: {type(e).__name__}")
            if idx < len(models_to_try) - 1:
                continue
            raise last_error

    raise last_error or RuntimeError("Failed to run the agent.")