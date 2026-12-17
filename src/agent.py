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
        "base_url": "https://api.groq.com/openai/v1",
        "skip_words": ["whisper", "guard", "tts", "playai", "distil"],
        "preferred_models": [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
        ],
    },
    "Google AI Studio": {
        "env_key": "GEMINI_API_KEY",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "skip_words": ["embedding", "imagen", "veo", "tts", "audio", "aqa"],
        "preferred_models": ["gemini-2.5-flash", "gemini-2.0-flash"],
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


def _build_client(provider_name: str) -> OpenAI:
    if provider_name not in PROVIDERS:
        raise ValueError(f"Unsupported provider: {provider_name}")
    cfg = PROVIDERS[provider_name]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError(
            f"Missing API key in environment variable {cfg['env_key']} (check .env or Streamlit Secrets)."
        )
    return OpenAI(
        api_key=api_key,
        base_url=cfg["base_url"],
        timeout=25.0,
        max_retries=0,
    )


def list_candidate_models(provider_name: str, limit: int = 10) -> list[str]:
    cfg = PROVIDERS[provider_name]
    client = _build_client(provider_name)
    all_models = [m.id for m in client.models.list().data]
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


def _run_with_model(
    client: OpenAI,
    model_name: str,
    base_messages: list[dict[str, Any]],
    max_steps: int,
) -> tuple[str, list[dict[str, Any]]]:
    messages = list(base_messages)
    tool_steps: list[dict[str, Any]] = []

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0,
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
    If a model hits a rate limit (429) and no single model was forced, falls back to another model.
    """
    client = _build_client(provider_name)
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
        try:
            answer, tool_steps = _run_with_model(client, candidate, base_messages, max_steps)
            return {
                "answer": answer,
                "model_used": candidate,
                "provider_used": provider_name,
                "tool_steps": tool_steps,
            }
        except RateLimitError:
            last_error = RuntimeError(
                "Rate limit reached (429) for the current provider/model. Please try again shortly or switch models."
            )
            if idx < len(models_to_try) - 1:
                continue
            raise last_error
        except Exception as e:
            last_error = RuntimeError(f"The agent could not complete the request: {type(e).__name__}")
            if idx < len(models_to_try) - 1:
                continue
            raise last_error

    raise last_error or RuntimeError("Failed to run the agent.")