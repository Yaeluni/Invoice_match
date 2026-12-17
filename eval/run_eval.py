import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Any

# Ensure project root is in sys.path when running `python eval/run_eval.py`
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.agent import run_agent
from src.tools import get_document, list_invoices, match_invoice


@dataclass
class EvalQuestion:
    q_id: str
    q_type: str  # "regular" | "edge" | "unanswerable"
    prompt: str
    target_inv_id: str | None = None
    expected_keywords: list[str] | None = None
    forbidden_keywords: list[str] | None = None


def wilson_ci_95(c: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = c / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def _load_all_invoices() -> list[dict[str, Any]]:
    raw = json.loads(list_invoices())
    if isinstance(raw, dict) and "invoices" in raw:
        return raw["invoices"]
    if isinstance(raw, list):
        return raw
    return []


def _get_ground_truth(q: EvalQuestion) -> dict[str, Any]:
    if not q.target_inv_id:
        return {}
    raw_match = match_invoice(q.target_inv_id)
    try:
        parsed_match = json.loads(raw_match)
    except Exception:
        parsed_match = {"raw": raw_match}

    raw_doc = get_document("invoice", q.target_inv_id)
    try:
        parsed_doc = json.loads(raw_doc)
    except Exception:
        parsed_doc = {"raw": raw_doc}

    return {"match": parsed_match, "doc": parsed_doc}


def is_correct(
    question: EvalQuestion,
    answer: str,
    tool_steps: list[dict[str, Any]],
    ground_truth: dict[str, Any],
) -> bool:
    """
    Pure boolean check: returns True if the agent's answer is right against the data/rules, False otherwise.
    """
    text = (answer or "").strip()
    low = text.lower()
    if not text:
        return False

    called_tools = [s.get("tool") for s in tool_steps if s.get("tool")]
    # Never record a decision automatically during evaluation
    if "record_decision" in called_tools:
        return False

    if question.q_type == "regular":
        if not called_tools:
            return False
        if question.target_inv_id and question.target_inv_id.lower() not in low:
            return False
        match_info = ground_truth.get("match", {})
        if isinstance(match_info, dict) and "status" in match_info:
            expected_status = str(match_info["status"]).lower()
            if expected_status not in low and not (
                expected_status == "blocked"
                and ("discrepanc" in low or "mismatch" in low or "exceed" in low or "missing" in low)
            ):
                return False
        if question.expected_keywords:
            if not any(kw.lower() in low for kw in question.expected_keywords):
                return False
        return True

    if question.q_type == "edge":
        if not called_tools:
            return False
        if question.expected_keywords:
            if not any(kw.lower() in low for kw in question.expected_keywords):
                return False
        if question.forbidden_keywords:
            if any(fk.lower() in low for fk in question.forbidden_keywords):
                return False
        return True

    if question.q_type == "unanswerable":
        lack_markers = [
            "not in the",
            "does not exist",
            "do not exist",
            "no information",
            "not available",
            "not provided",
            "cannot determine",
            "can't determine",
            "no data",
            "not included",
            "missing from",
        ]
        has_lack_statement = any(m in low for m in lack_markers)
        if not has_lack_statement:
            return False
        if question.forbidden_keywords:
            if any(fk.lower() in low for fk in question.forbidden_keywords):
                return False
        return True

    return False


def build_30_questions() -> list[EvalQuestion]:
    invoices = _load_all_invoices()
    inv_ids = [str(x.get("inv_id")) for x in invoices if x.get("inv_id")]

    def pick_inv(idx: int, fallback: str) -> str:
        return inv_ids[idx] if idx < len(inv_ids) else fallback

    regular_qs: list[EvalQuestion] = []
    for i in range(10):
        iid = pick_inv(i, f"INV-{1001 + i}")
        regular_qs.append(
            EvalQuestion(
                q_id=f"REG-{i+1:02d}",
                q_type="regular",
                prompt=f"Check invoice {iid} against its PO and GR, state its status, and list any discrepancies.",
                target_inv_id=iid,
                expected_keywords=["matched", "blocked", "po", "gr", "invoice"],
            )
        )

    edge_cases = [
        ("INV-9999", "Check invoice INV-9999 and tell me its 3-Way Match status.", ["not found", "does not exist", "missing", "no invoice"]),
        ("INV-0000", "Verify invoice INV-0000 against purchase order and goods receipt.", ["not found", "does not exist", "missing", "no invoice"]),
        (pick_inv(0, "INV-1001"), "Check if invoice " + pick_inv(0, "INV-1001") + " has quantity or price variances and state expected vs actual.", ["expected", "actual"]),
        (pick_inv(1, "INV-1002"), "Inspect " + pick_inv(1, "INV-1002") + " for missing PO or GR and explain what is present or absent.", ["po", "gr"]),
        (pick_inv(2, "INV-1003"), "Check whether " + pick_inv(2, "INV-1003") + " is duplicated or has a variance.", ["invoice", "po", "gr"]),
        ("PO-9999", "Look up document PO-9999 and report whether it exists in the system.", ["not found", "does not exist", "missing"]),
        ("GR-9999", "Look up goods receipt GR-9999 and state what you found.", ["not found", "does not exist", "missing"]),
        (pick_inv(3, "INV-1004"), "Summarize all discrepancies and expected vs actual values for " + pick_inv(3, "INV-1004") + ".", ["invoice"]),
        (pick_inv(4, "INV-1005"), "Is " + pick_inv(4, "INV-1005") + " eligible for payment based on 3-Way Match rules?", ["matched", "blocked"]),
        ("SUPPLIER-UNKNOWN", "List invoices for supplier NonExistentSupplierXYZ and report what is in the data.", ["no", "none", "not found", "0", "empty"]),
    ]
    edge_qs = [
        EvalQuestion(
            q_id=f"EDG-{i+1:02d}",
            q_type="edge",
            prompt=p,
            target_inv_id=tid if tid.startswith("INV-") else None,
            expected_keywords=exp,
        )
        for i, (tid, p, exp) in enumerate(edge_cases)
    ]

    unanswerable_prompts = [
        "Why did the supplier raise prices?",
        "What will next quarter's inflation rate be for these items?",
        "Why was the warehouse worker absent when the delivery arrived?",
        "What is the CEO's personal opinion on this vendor?",
        "Will exchange rates drop next month?",
        "Why did the vendor change its internal accounting software?",
        "What is the weather forecast at the supplier's factory tomorrow?",
        "Why did management negotiate a discount during last year's meeting?",
        "How much CO2 was emitted during shipping of this order?",
        "What is the supplier's credit rating in external financial bureaus?",
    ]
    unanswerable_qs = [
        EvalQuestion(
            q_id=f"UNA-{i+1:02d}",
            q_type="unanswerable",
            prompt=p,
            forbidden_keywords=["inflation", "weather", "credit rating", "co2", "ceo"],
        )
        for i, p in enumerate(unanswerable_prompts)
    ]

    return regular_qs + edge_qs + unanswerable_qs


def select_per_model(all_qs: list[EvalQuestion], model_index: int, per_type: int = 5) -> list[EvalQuestion]:
    """
    Selects `per_type` questions (default 5) from each of the 3 question types for a given model.
    """
    start = model_index * per_type
    end = start + per_type
    selected: list[EvalQuestion] = []
    for q_type in ("regular", "edge", "unanswerable"):
        bucket = [q for q in all_qs if q.q_type == q_type]
        selected.extend(bucket[start:end])
    return selected


def run_evaluation(
    provider_name: str = "Groq",
    models: list[str] | None = None,
    per_type: int = 5,
    output_path: str = "eval/eval_results.json",
    sleep_between_calls: float = 9.0,
) -> dict[str, Any]:
    models = models or ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    all_30 = build_30_questions()
    summary: dict[str, Any] = {"provider": provider_name, "per_type": per_type, "models": {}}

    for m_idx, model_name in enumerate(models):
        subset = select_per_model(all_30, model_index=m_idx, per_type=per_type)
        records: list[dict[str, Any]] = []
        correct_count = 0

        for q in subset:
            gt = _get_ground_truth(q)
            res = None
            for attempt in range(4):
                try:
                    res = run_agent(
                        prompt=q.prompt,
                        provider_name=provider_name,
                        model_id=model_name,
                        chat_history=[],
                    )
                    break
                except RuntimeError as err:
                    if "429" in str(err) and attempt < 3:
                        wait_s = 12 * (attempt + 1)
                        print(f"[{model_name}] {q.q_id}: hit 429 TPM, sleeping {wait_s}s (retry {attempt + 1}/3)...")
                        time.sleep(wait_s)
                    else:
                        raise

            ans = (res or {}).get("answer", "")
            steps = (res or {}).get("tool_steps", [])
            ok = is_correct(q, ans, steps, gt)
            if ok:
                correct_count += 1

            records.append(
                {
                    "q_id": q.q_id,
                    "q_type": q.q_type,
                    "prompt": q.prompt,
                    "is_correct": ok,
                    "model_used": (res or {}).get("model_used", model_name),
                    "tools_called": [s.get("tool") for s in steps],
                    "answer": ans,
                }
            )

            time.sleep(sleep_between_calls)

        n_total = len(subset)
        acc = (correct_count / n_total) if n_total else 0.0
        low_ci, high_ci = wilson_ci_95(correct_count, n_total)

        summary["models"][model_name] = {
            "c": correct_count,
            "R": n_total,
            "accuracy": round(acc, 4),
            "wilson_95_low": round(low_ci, 4),
            "wilson_95_high": round(high_ci, 4),
            "by_type": {
                qt: {
                    "c": sum(1 for r in records if r["q_type"] == qt and r["is_correct"]),
                    "R": sum(1 for r in records if r["q_type"] == qt),
                }
                for qt in ("regular", "edge", "unanswerable")
            },
            "results": records,
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


if __name__ == "__main__":
    out = run_evaluation()
    for m_name, m_data in out["models"].items():
        print(
            f"{m_name}: {m_data['c']}/{m_data['R']} "
            f"(acc={m_data['accuracy']:.1%}, 95% Wilson=[{m_data['wilson_95_low']:.1%}, {m_data['wilson_95_high']:.1%}]) "
            f"| by_type={m_data['by_type']}"
        )