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
        "preferred_models": ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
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

SYSTEM_PROMPT = """את סוכנת AI מומחית לבקרת חשבוניות ולהתאמתן להזמנות רכש וקבלות טובין (3-Way Match).
יש לך גישה לכלים דטרמיניסטיים שמבצעים את השליפה, הבדיקה והתיעוד מול נתוני המערכת:
- list_invoices: רשימת וסינון חשבוניות (לפי ספק, טווח תאריכים או סטטוס matched/blocked).
- get_document: שליפת מסמך בודד (invoice / po / gr) לפי מזהה.
- match_invoice: בדיקת התאמה מלאה (3-Way Match) של חשבונית מול PO ו-GR, כולל פירוט חריגות.
- record_decision: תיעוד החלטה (approve / hold / reject) עם נימוק בקובץ ההחלטות.

כללי עבודה:
1. תמיד הסתמכי על תוצאות הכלים עבור מספרים, סכומים, כמויות, מחירים וסטטוסים — לעולם אל תמציאי נתונים.
2. כשנשאלת שאלה כללית על חשבוניות, ספקים או חריגות, קודם שלפי את הנתונים בעזרת הכלים המתאימים ורק אז נסחי מסקנה, תוך ציון ערך צפוי מול ערך בפועל לכל פער.
3. לעולם אל תפעילי record_decision אוטומטית על דעת עצמך: המליצי על החלטה והסבירי את הסיבה, והפעילי record_decision רק אם המשתמשת ביקשה במפורש לאשר, להקפיא או לדחות חשבונית (או אישרה בפירוש את הפעולה). אם לחשבונית יש פערים והמשתמשת לא אישרה במפורש אישור — אל תרשמי "approve".
4. עני בעברית ברורה, תמציתית ומדויקת.
"""


def _build_client(provider_name: str) -> OpenAI:
    if provider_name not in PROVIDERS:
        raise ValueError(f"ספק לא נתמך: {provider_name}")
    cfg = PROVIDERS[provider_name]
    api_key = os.getenv(cfg["env_key"])
    if not api_key:
        raise RuntimeError(f"חסר מפתח API במשתנה הסביבה {cfg['env_key']} (בדקי קובץ .env)")
    return OpenAI(api_key=api_key, base_url=cfg["base_url"])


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
        return json.dumps({"error": f"הכלי '{tool_name}' אינו קיים"}, ensure_ascii=False)

    try:
        args = json.loads(raw_args) if raw_args else {}
        if not isinstance(args, dict):
            return json.dumps({"error": "ארגומנטים לא תקינים להפעלת כלי"}, ensure_ascii=False)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"שגיאת JSON בארגומנטים: {e}"}, ensure_ascii=False)

    try:
        result = func(**args)
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
    except TypeError as e:
        return json.dumps({"error": f"פרמטרים שגויים עבור {tool_name}: {e}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"שגיאה בהפעלת {tool_name}: {e}"}, ensure_ascii=False)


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
        )
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            return (msg.content or "לא התקבלה תשובה טקסטואלית מהמודל.", tool_steps)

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
        "הגעתי למספר המקסימלי של צעדי הפעלת כלים לפני סיום הניתוח. נסי לנסח את הבקשה בצורה ממוקדת יותר.",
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
    מריץ סוכן עם Tool Calling מול הכלים ב-src/tools.py.
    אם מודל נתקל במגבלת קצב (429) ולא נבחר מודל יחיד בכוח, מנסה מודל חלופי בספק.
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
                "הגענו למגבלת הקצב (429) של הספק/המודל כרגע. נסי שוב בעוד רגע או החליפי מודל/ספק."
            )
            if idx < len(models_to_try) - 1:
                continue
            raise last_error
        except Exception as e:
            last_error = RuntimeError(f"הסוכן לא הצליח להשלים את הבקשה מול הספק: {type(e).__name__}")
            if idx < len(models_to_try) - 1:
                continue
            raise last_error

    raise last_error or RuntimeError("לא הצלחתי להפעיל את הסוכן")


if __name__ == "__main__":
    sample_prompt = "בדקי אילו חשבוניות חסומות יש במערכת, והסבירי את החריגות בשתי חשבוניות חסומות."
    for prov in ("Groq", "Google AI Studio"):
        if os.getenv(PROVIDERS[prov]["env_key"]):
            print(f"\n=== בדיקת סוכן עם {prov} ===")
            out = run_agent(sample_prompt, provider_name=prov)
            print("מודל:", out["model_used"])
            print("כלים שהופעלו:", [s["tool"] for s in out["tool_steps"]])
            print("תשובה:\n", out["answer"])
            break
    else:
        print("לא נמצא מפתח GEMINI_API_KEY או GROQ_API_KEY ב-.env")