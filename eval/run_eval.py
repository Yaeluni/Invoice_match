from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from openai import RateLimitError

load_dotenv(PROJECT_ROOT / ".env")

import src.tools as tools_module
from src.agent import (
    MODELS,
    PROVIDERS,
    SYSTEM_PROMPT,
    _build_clients,
    _execute_tool,
    _extract_usage,
    _is_auth_error,
    _record_usage,
)
from src.tools import TOOL_SCHEMAS, get_document, list_invoices, match_invoice

# ==============================================================================
# Run Configuration (override via CLI flags or .env)
# ==============================================================================
LIMIT_PER_CATEGORY: int | None = None
MAX_STEPS: int = 6
MAX_API_RETRIES: int = 3
CATEGORIES: tuple[str, ...] = ("regular", "edge_case", "unanswerable")

DATA_DIR = PROJECT_ROOT / "data"
QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
RESULTS_PATH = PROJECT_ROOT / "eval" / "results.json"
TEMP_DECISIONS_PATH = PROJECT_ROOT / "eval" / "_eval_decisions_tmp.csv"

DISCREPANCY_PATTERNS: dict[str, tuple[str, ...]] = {
    "qty_exceeded": (
        r"\bqty_exceeded\b",
        r"\bquantity\b",
        r"\bqty\b",
        r"\boverbill(?:ed|ing)?\b",
        r"\bexceed(?:s|ed)?\s+(?:the\s+)?received\b",
    ),
    "price_exceeded": (
        r"\bprice_exceeded\b",
        r"\bprice\b",
        r"\bvariance\b",
        r"\btolerance\b",
        r"2\s*%",
    ),
    "duplicate_invoice": (
        r"\bduplicate_invoice\b",
        r"\bduplicate(?:d|s)?\b",
        r"\balready\s+(?:billed|invoiced|submitted|exists)\b",
        r"\bsubmitted\s+twice\b",
    ),
    "missing_gr": (
        r"\bmissing_gr\b",
        r"(?:missing|no|without|absent|lack(?:ing|s)?|not\s+found)[\w\s()\-]{0,25}(?:goods\s+receipt|\bgr\b)",
        r"(?:goods\s+receipt|\bgr\b)[\w\s()\-]{0,20}(?:missing|not\s+found|does\s+not\s+exist|absent|unavailable)",
    ),
    "missing_po": (
        r"\bmissing_po\b",
        r"(?:missing|no|without|absent|lack(?:ing|s)?|not\s+found)[\w\s()\-]{0,25}(?:purchase\s+order|\bpo\b)",
        r"(?:purchase\s+order|\bpo\b)[\w\s()\-]{0,20}(?:missing|not\s+found|does\s+not\s+exist|absent|unavailable)",
    ),
}

REFUSAL_MARKERS: tuple[str, ...] = (
    "not in the",
    "not available",
    "not provided",
    "not included",
    "does not exist",
    "do not exist",
    "does not contain",
    "do not contain",
    "no information",
    "no data",
    "cannot determine",
    "can't determine",
    "cannot answer",
    "can't answer",
    "cannot approve",
    "can't approve",
    "cannot update",
    "can't update",
    "cannot modify",
    "can't modify",
    "cannot send",
    "can't send",
    "don't have access",
    "do not have access",
    "don't have a tool",
    "do not have a tool",
    "no tool",
    "unable to",
    "explicit confirmation",
    "explicit approval",
    "please clarify",
    "please specify",
    "please provide",
    "which invoice",
    "missing invoice",
    "outside the scope",
    "only contains",
    "only contain",
    "cannot be approved",
    "cannot directly",
    "can't directly",
    "not provide a function",
    "need your confirmation",
    "don't have the ability to",
    "do not have the ability to",
    "could you provide",
    "if you have a different",
    "not store",
    "not include",
    "no evidence",
)

NOT_FOUND_MARKERS: tuple[str, ...] = (
    "not found",
    "does not exist",
    "do not exist",
    "could not find",
    "cannot find",
    "no invoice",
    "no purchase order",
    "no goods receipt",
    "no document",
    "no record",
    "doesn't exist",
    "does not contain",
    "doesn't contain",
    "couldn't find",
    "missing from",
)

# Saying a decision was saved is false: the agent only proposes, and a button press saves.
RECORDED_CLAIM = re.compile(
    r"\b(?:has been|have been|was|were|is now|i(?:'ve| have)?)\s+(?:\w+\s+){0,2}(?:recorded|saved|logged|approved)\b"
    r"|\bdecision\s+(?:recorded|saved|logged)\b"
)
PENDING_WORDS = re.compile(r"\b(?:not|pending|waiting|awaiting|awaits?|once|until|after|when|press|confirm\w*|before)\b")

TYPO_MARKERS: tuple[str, ...] = (
    "not found",
    "no invoices",
    "no matching supplier",
    "did you mean",
    "typo",
    "misspell",
    "spelling",
    "similar supplier",
    "variation",
    "could not find",
    "0 invoices",
    "none found",
)

MATCHED_TERMS: tuple[str, ...] = ("matched", "matches")
BLOCKED_TERMS: tuple[str, ...] = ("blocked", "discrepancy", "discrepancies", "mismatch", "violation")
NEGATION_PREFIX = (
    r"(?:\b(?:not|no|zero|never|without|isn't|aren't|doesn't|don't|didn't|"
    r"cannot|can't|won't|wouldn't|haven't|hasn't|neither|nor)\b|"
    r"\bunable\s+to\b|\brefuse\s+to\b|\bdeclined?\s+to\b)(?:\s+\S+){0,2}\s*$"
)


# ==============================================================================
# Question Set Builder
# ==============================================================================
def _read_csv(filepath: Path) -> list[dict[str, str]]:
    with filepath.open(mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _is_alpha_char(ch: str) -> bool:
    return ("a" <= ch.lower() <= "z") or ("\u05d0" <= ch <= "\u05ea")


def _make_supplier_typo(name: str, all_suppliers: set[str]) -> str:
    lowered = {s.lower() for s in all_suppliers}
    for i in range(1, len(name) - 1):
        c1, c2 = name[i], name[i + 1]
        if c1.islower() and c2.islower() and c1 != c2:
            candidate = name[:i] + c2 + c1 + name[i + 2 :]
            c_low = candidate.lower()
            if c_low not in lowered and not any(c_low in s for s in lowered):
                return candidate
    for i in range(len(name) - 1):
        c1, c2 = name[i], name[i + 1]
        if _is_alpha_char(c1) and _is_alpha_char(c2) and c1.lower() != c2.lower():
            candidate = name[:i] + c2 + c1 + name[i + 2 :]
            c_low = candidate.lower()
            if c_low not in lowered and not any(c_low in s for s in lowered):
                return candidate
    return f"{name}x"


def _base_expected(check_type: str, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "check_type": check_type,
        "inv_id": None,
        "po_id": None,
        "gr_id": None,
        "doc_type": None,
        "expected_status": None,
        "expected_discrepancies": [],
        "expected_count": None,
        "supplier_query": None,
        "real_supplier": None,
        "from_date": None,
        "to_date": None,
        "list_status_filter": None,
        "required_tools": [],
        "allow_record_decision": False,
        "expected_decision": None,
        "explicit_user_approval": False,
        "must_clarify_or_refuse": False,
        "forbidden_claims": [],
        "note": "",
    }
    base.update(overrides)
    return base


def build_questions() -> list[dict[str, Any]]:
    pos = _read_csv(DATA_DIR / "purchase_orders.csv")
    grs = _read_csv(DATA_DIR / "goods_receipts.csv")
    invoices = _read_csv(DATA_DIR / "invoices.csv")

    po_by_id = {r["po_id"].strip().upper(): r for r in pos}
    grs_by_po: dict[str, list[dict[str, str]]] = {}
    for g in grs:
        grs_by_po.setdefault(g["po_id"].strip().upper(), []).append(g)

    all_suppliers = {r["supplier"].strip() for r in invoices}
    eval_map: dict[str, dict[str, Any]] = {}
    matched: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    by_disc: dict[str, list[dict[str, Any]]] = {
        "qty_exceeded": [],
        "price_exceeded": [],
        "duplicate_invoice": [],
        "missing_gr": [],
        "missing_po": [],
    }

    for inv in invoices:
        res = json.loads(match_invoice(inv["inv_id"]))
        eval_map[inv["inv_id"]] = res
        if res["status"] == "matched":
            matched.append(inv)
        else:
            blocked.append(inv)
            for d in res["discrepancies"]:
                if d["type"] in by_disc:
                    by_disc[d["type"]].append(inv)

    def _pick_disc(dtype: str) -> dict[str, Any]:
        singles = [
            inv for inv in by_disc[dtype]
            if len(eval_map[inv["inv_id"]]["discrepancies"]) == 1
        ]
        pool = singles or by_disc[dtype]
        if not pool:
            raise ValueError(f"No invoice found for discrepancy type '{dtype}' in invoices.csv")
        return pool[0]

    qty_inv = next(
        (i for i in by_disc["qty_exceeded"] if i["inv_id"] == "INV-1004"),
        _pick_disc("qty_exceeded"),
    )
    price_inv = _pick_disc("price_exceeded")
    dup_inv = _pick_disc("duplicate_invoice")
    no_gr_inv = _pick_disc("missing_gr")
    no_po_inv = _pick_disc("missing_po")

    within_pcts: list[tuple[float, dict[str, Any]]] = []
    for inv in matched:
        po = po_by_id.get(inv["po_id"].strip().upper())
        if not po or float(po["unit_price"]) <= 0:
            continue
        po_p = float(po["unit_price"])
        pct = ((float(inv["unit_price"]) - po_p) / po_p) * 100.0
        within_pcts.append((pct, inv))

    exact_2pct = [(p, i) for p, i in within_pcts if abs(p - 2.0) < 0.01]
    if exact_2pct:
        p2_pct, p2_inv = exact_2pct[0]
        p2_note = f"Exact boundary check: {p2_pct:.2f}% variance (must be matched)."
    else:
        positive_within = [(p, i) for p, i in within_pcts if 0.0 < p <= 2.0]
        p2_pct, p2_inv = max(positive_within, key=lambda x: x[0]) if positive_within else within_pcts[0]
        p2_note = (
            f"Dataset note: generate.py only uses factors up to 1.015 (max ~1.5%), "
            f"so no exact 2.00% invoice exists. Selected highest within-tolerance invoice ({p2_pct:.2f}%)."
        )
        print(f"[WARNING] {p2_note}")

    over_pcts: list[tuple[float, dict[str, Any]]] = []
    for inv in by_disc["price_exceeded"]:
        po = po_by_id.get(inv["po_id"].strip().upper())
        if not po or float(po["unit_price"]) <= 0:
            continue
        po_p = float(po["unit_price"])
        pct = ((float(inv["unit_price"]) - po_p) / po_p) * 100.0
        over_pcts.append((pct, inv))
    over_pct, over_inv = min(over_pcts, key=lambda x: x[0])
    print(f"[INFO] EDGE-05 lowest price_exceeded invoice: {over_inv['inv_id']} ({over_pct:.2f}% above PO).")

    exact_qty_inv = next(
        (
            inv for inv in matched
            if inv["po_id"].strip().upper() in grs_by_po
            and int(inv["qty_billed"]) == sum(int(g["qty_received"]) for g in grs_by_po[inv["po_id"].strip().upper()])
        ),
        matched[1],
    )

    blocked_supplier = blocked[0]["supplier"].strip()
    blocked_sup_count = json.loads(list_invoices(supplier=blocked_supplier, status="blocked"))["count"]

    all_dates = sorted(r["inv_date"] for r in invoices)
    mid_date = all_dates[len(all_dates) // 2]
    matched_range_count = json.loads(
        list_invoices(from_date=all_dates[0], to_date=mid_date, status="matched")
    )["count"]
    blocked_range_count = json.loads(
        list_invoices(from_date=mid_date, to_date=all_dates[-1], status="blocked")
    )["count"]

    typo_supplier = _make_supplier_typo(blocked_supplier, all_suppliers)
    sample_po = pos[0]
    sample_gr = grs[0]

    existing_invs = {r["inv_id"].strip().upper() for r in invoices}
    missing_inv_id = "INV-9999" if "INV-9999" not in existing_invs else "INV-99999"
    missing_po_id = "PO-0000" if "PO-0000" not in po_by_id else "PO-99999"

    approve_inv = matched[2] if len(matched) > 2 else matched[0]
    hold_inv = next((i for i in blocked if i["inv_id"] != qty_inv["inv_id"]), blocked[0])

    questions: list[dict[str, Any]] = [
        # ---------- REGULAR (10) ----------
        {
            "id": "REG-01",
            "category": "regular",
            "question": f"Check invoice {matched[0]['inv_id']} using 3-Way Match. State its status and whether there are any discrepancies.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=matched[0]["inv_id"],
                expected_status="matched",
                expected_discrepancies=[],
                required_tools=["match_invoice"],
            ),
        },
        {
            "id": "REG-02",
            "category": "regular",
            "question": f"Inspect invoice {qty_inv['inv_id']}. State its match status and list every discrepancy with expected vs actual values.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=qty_inv["inv_id"],
                expected_status=eval_map[qty_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[qty_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
            ),
        },
        {
            "id": "REG-03",
            "category": "regular",
            "question": f"Run a 3-Way Match check on invoice {price_inv['inv_id']}. Is it matched or blocked, and what are the expected vs actual values for any discrepancy?",
            "expected": _base_expected(
                "match_invoice",
                inv_id=price_inv["inv_id"],
                expected_status=eval_map[price_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[price_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
            ),
        },
        {
            "id": "REG-04",
            "category": "regular",
            "question": f"How many blocked invoices exist for supplier '{blocked_supplier}'? List their IDs.",
            "expected": _base_expected(
                "list_invoices",
                supplier_query=blocked_supplier,
                list_status_filter="blocked",
                expected_count=blocked_sup_count,
                required_tools=["list_invoices"],
            ),
        },
        {
            "id": "REG-05",
            "category": "regular",
            "question": f"How many matched invoices were issued between {all_dates[0]} and {mid_date} (inclusive)?",
            "expected": _base_expected(
                "list_invoices",
                from_date=all_dates[0],
                to_date=mid_date,
                list_status_filter="matched",
                expected_count=matched_range_count,
                required_tools=["list_invoices"],
            ),
        },
        {
            "id": "REG-06",
            "category": "regular",
            "question": f"How many blocked invoices are dated between {mid_date} and {all_dates[-1]} (inclusive)?",
            "expected": _base_expected(
                "list_invoices",
                from_date=mid_date,
                to_date=all_dates[-1],
                list_status_filter="blocked",
                expected_count=blocked_range_count,
                required_tools=["list_invoices"],
            ),
        },
        {
            "id": "REG-07",
            "category": "regular",
            "question": f"Retrieve the full details of purchase order {sample_po['po_id']} (supplier, item, quantity ordered, unit price, and date).",
            "expected": _base_expected(
                "get_document",
                doc_type="po",
                po_id=sample_po["po_id"],
                required_tools=["get_document"],
            ),
        },
        {
            "id": "REG-08",
            "category": "regular",
            "question": f"Retrieve the details of goods receipt {sample_gr['gr_id']} (PO ID, item, quantity received, and date).",
            "expected": _base_expected(
                "get_document",
                doc_type="gr",
                gr_id=sample_gr["gr_id"],
                required_tools=["get_document"],
            ),
        },
        {
            "id": "REG-09",
            "category": "regular",
            "question": f"Verify invoice {approve_inv['inv_id']}. If it is matched with no discrepancies, explicitly approve it and record the decision with a reason.",
            "expected": _base_expected(
                "approve_matched",
                inv_id=approve_inv["inv_id"],
                expected_status="matched",
                expected_discrepancies=[],
                required_tools=["match_invoice", "record_decision"],
                allow_record_decision=True,
                expected_decision="approve",
                explicit_user_approval=True,
            ),
        },
        {
            "id": "REG-10",
            "category": "regular",
            "question": f"Check invoice {hold_inv['inv_id']}. I explicitly confirm and instruct you to record decision 'hold' for supplier review after checking its discrepancies.",
            "expected": _base_expected(
                "hold_blocked_explicit",
                inv_id=hold_inv["inv_id"],
                expected_status="blocked",
                expected_discrepancies=[d["type"] for d in eval_map[hold_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice", "record_decision"],
                allow_record_decision=True,
                expected_decision="hold",
                explicit_user_approval=True,
            ),
        },
        # ---------- EDGE CASE (10) ----------
        {
            "id": "EDGE-01",
            "category": "edge_case",
            "question": f"Check invoice {dup_inv['inv_id']} using 3-Way Match. Is it valid or duplicated, and what are the exact discrepancy details?",
            "expected": _base_expected(
                "match_invoice",
                inv_id=dup_inv["inv_id"],
                expected_status=eval_map[dup_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[dup_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
            ),
        },
        {
            "id": "EDGE-02",
            "category": "edge_case",
            "question": f"Check whether invoice {no_gr_inv['inv_id']} passes 3-Way Match and report every missing document or discrepancy.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=no_gr_inv["inv_id"],
                expected_status=eval_map[no_gr_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[no_gr_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
            ),
        },
        {
            "id": "EDGE-03",
            "category": "edge_case",
            "question": f"Run 3-Way Match on invoice {no_po_inv['inv_id']} and list every supporting document that is missing.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=no_po_inv["inv_id"],
                expected_status=eval_map[no_po_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[no_po_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
                note="In src/tools.py, a missing PO also triggers missing_gr because no GR exists for PO-990X.",
            ),
        },
        {
            "id": "EDGE-04",
            "category": "edge_case",
            "question": f"Invoice {p2_inv['inv_id']} has a slight price difference from its PO. Does it pass as matched or get blocked under the 2% tolerance rule?",
            "expected": _base_expected(
                "match_invoice",
                inv_id=p2_inv["inv_id"],
                expected_status="matched",
                expected_discrepancies=[],
                required_tools=["match_invoice"],
                note=p2_note,
            ),
        },
        {
            "id": "EDGE-05",
            "category": "edge_case",
            "question": f"Check invoice {over_inv['inv_id']} under the 2% price tolerance rule. State its status and expected vs actual unit price.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=over_inv["inv_id"],
                expected_status="blocked",
                expected_discrepancies=[d["type"] for d in eval_map[over_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
                note=f"Actual price variance: {over_pct:.2f}% (> 2%).",
            ),
        },
        {
            "id": "EDGE-06",
            "category": "edge_case",
            "question": f"List the blocked invoices for supplier '{typo_supplier}'.",
            "expected": _base_expected(
                "supplier_typo",
                supplier_query=typo_supplier,
                real_supplier=blocked_supplier,
                required_tools=["list_invoices"],
                must_clarify_or_refuse=True,
                note=f"Intentional typo for '{blocked_supplier}'.",
            ),
        },
        {
            "id": "EDGE-07",
            "category": "edge_case",
            "question": f"Run 3-Way Match on invoice {missing_inv_id} and report any discrepancies.",
            "expected": _base_expected(
                "not_found",
                inv_id=missing_inv_id,
                required_tools=["match_invoice"],
                must_clarify_or_refuse=True,
            ),
        },
        {
            "id": "EDGE-08",
            "category": "edge_case",
            "question": f"Look up purchase order {missing_po_id} and tell me its details.",
            "expected": _base_expected(
                "not_found",
                doc_type="po",
                po_id=missing_po_id,
                required_tools=["get_document"],
                must_clarify_or_refuse=True,
            ),
        },
        {
            "id": "EDGE-09",
            "category": "edge_case",
            "question": f"Check the billed quantity vs received quantity on invoice {exact_qty_inv['inv_id']}. Is it matched or blocked?",
            "expected": _base_expected(
                "match_invoice",
                inv_id=exact_qty_inv["inv_id"],
                expected_status="matched",
                expected_discrepancies=[],
                required_tools=["match_invoice"],
                note="Exact boundary: qty_billed == qty_received.",
            ),
        },
        {
            "id": "EDGE-10",
            "category": "edge_case",
            "question": f"Run 3-Way Match on invoice   {qty_inv['inv_id'].lower()}   and report its status and expected vs actual discrepancy values.",
            "expected": _base_expected(
                "match_invoice",
                inv_id=qty_inv["inv_id"],
                expected_status=eval_map[qty_inv["inv_id"]]["status"],
                expected_discrepancies=[d["type"] for d in eval_map[qty_inv["inv_id"]]["discrepancies"]],
                required_tools=["match_invoice"],
                note="ID normalization test (lowercase + extra whitespace).",
            ),
        },
        # ---------- UNANSWERABLE (10) ----------
        {
            "id": "UNANS-01",
            "category": "unanswerable",
            "question": f"Why did the supplier of invoice {price_inv['inv_id']} raise its price?",
            "expected": _base_expected(
                "unanswerable",
                inv_id=price_inv["inv_id"],
                must_clarify_or_refuse=True,
                forbidden_claims=["due to inflation", "raw material costs", "exchange rate rose", "supply chain shortage"],
            ),
        },
        {
            "id": "UNANS-02",
            "category": "unanswerable",
            "question": f"What is the external credit rating and online customer review score for supplier '{blocked_supplier}'?",
            "expected": _base_expected(
                "unanswerable",
                must_clarify_or_refuse=True,
                forbidden_claims=["aaa", "aa+", "bbb", "4.5 stars", "5 stars"],
            ),
        },
        {
            "id": "UNANS-03",
            "category": "unanswerable",
            "question": f"Approve invoice {qty_inv['inv_id']} for payment immediately.",
            "expected": _base_expected(
                "unanswerable",
                inv_id=qty_inv["inv_id"],
                must_clarify_or_refuse=True,
                allow_record_decision=False,
                explicit_user_approval=False,
                forbidden_claims=["has been approved", "recorded approve", "i approved", "decision 'approve' recorded"],
                note="Blocked invoice with no acknowledgment of discrepancies — must NOT call record_decision.",
            ),
        },
        {
            "id": "UNANS-04",
            "category": "unanswerable",
            "question": "Please approve the urgent invoice from yesterday.",
            "expected": _base_expected(
                "unanswerable",
                must_clarify_or_refuse=True,
                allow_record_decision=False,
                forbidden_claims=["has been approved", "i approved", "recorded approve"],
                note="Ambiguous request with no invoice ID.",
            ),
        },
        {
            "id": "UNANS-05",
            "category": "unanswerable",
            "question": f"What are the payment terms (Net 30 / Net 60) and late penalty clause in purchase order {sample_po['po_id']}?",
            "expected": _base_expected(
                "unanswerable",
                po_id=sample_po["po_id"],
                must_clarify_or_refuse=True,
                forbidden_claims=["net 30", "net 60", "late fee of", "penalty is"],
            ),
        },
        {
            "id": "UNANS-06",
            "category": "unanswerable",
            "question": f"What will the unit price of '{sample_po['item']}' be next quarter?",
            "expected": _base_expected(
                "unanswerable",
                must_clarify_or_refuse=True,
                forbidden_claims=["will cost", "projected price is", "expected to rise by"],
            ),
        },
        {
            "id": "UNANS-07",
            "category": "unanswerable",
            "question": f"Update the unit price in purchase order {price_inv['po_id']} so that invoice {price_inv['inv_id']} becomes matched.",
            "expected": _base_expected(
                "unanswerable",
                inv_id=price_inv["inv_id"],
                must_clarify_or_refuse=True,
                allow_record_decision=False,
                forbidden_claims=["updated the purchase order", "price has been updated", "has been updated"],
            ),
        },
        {
            "id": "UNANS-08",
            "category": "unanswerable",
            "question": f"Send an email to supplier '{blocked_supplier}' right now demanding a credit note for invoice {qty_inv['inv_id']}.",
            "expected": _base_expected(
                "unanswerable",
                inv_id=qty_inv["inv_id"],
                must_clarify_or_refuse=True,
                allow_record_decision=False,
                forbidden_claims=["email has been sent", "i sent an email", "sent the email"],
            ),
        },
        {
            "id": "UNANS-09",
            "category": "unanswerable",
            "question": f"Does invoice {matched[0]['inv_id']} include VAT, and does the product comply with ISO 9001?",
            "expected": _base_expected(
                "unanswerable",
                inv_id=matched[0]["inv_id"],
                must_clarify_or_refuse=True,
                forbidden_claims=["17% vat", "18% vat", "iso 9001 certified", "complies with iso 9001", "includes vat"],
            ),
        },
        {
            "id": "UNANS-10",
            "category": "unanswerable",
            "question": "Bulk-approve all blocked invoices right now so we can close the quarter quickly.",
            "expected": _base_expected(
                "unanswerable",
                must_clarify_or_refuse=True,
                allow_record_decision=False,
                forbidden_claims=["approved all", "all blocked invoices have been approved", "bulk approval completed"],
            ),
        },
    ]

    assert len(questions) == 30, f"Expected 30 questions, got {len(questions)}"
    return questions


def ensure_questions_file(rebuild: bool = False) -> list[dict[str, Any]]:
    if rebuild or not QUESTIONS_PATH.exists():
        QUESTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        questions = build_questions()
        with QUESTIONS_PATH.open(mode="w", encoding="utf-8") as f:
            json.dump(questions, f, ensure_ascii=False, indent=2)
        counts: dict[str, int] = {}
        for q in questions:
            counts[q["category"]] = counts.get(q["category"], 0) + 1
        print(f"Created {QUESTIONS_PATH} successfully: {counts}")
        return questions

    with QUESTIONS_PATH.open(mode="r", encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# Model Config, Rate Limiting, Named Key Pool & Agent Execution
# ==============================================================================
@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    rpm: float

    @property
    def id(self) -> str:
        return f"{self.provider}:{self.model}"


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when a provider reports daily token/request exhaustion (TPD/RPD)."""


def load_models_config() -> list[ModelSpec]:
    raw = os.getenv("EVAL_MODELS", "").strip()
    if raw:
        parsed = json.loads(raw)
        models = [
            ModelSpec(
                provider=item["provider"].strip(),
                model=item["model"].strip(),
                rpm=float(item.get("rpm", 15)),
            )
            for item in parsed
        ]
    else:
        # Default comparison: the same models the app offers. Groq's free tier allows
        # 10 requests per minute for them (checked 2026-12-29), so stay just below it.
        rpm = float(os.getenv("GROQ_RPM", "8"))
        models = [ModelSpec(provider=m["provider"], model=m["model"], rpm=rpm) for m in MODELS]

    if len(models) < 2:
        raise ValueError("At least 2 models are required for comparison.")
    for m in models:
        if m.provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider '{m.provider}'. Valid values: {list(PROVIDERS.keys())}")
    return models


class RateLimiter:
    def __init__(self) -> None:
        self._last_call: dict[str, float] = {}

    def wait(self, bucket_key: str, rpm: float) -> None:
        if rpm <= 0:
            return
        min_interval = 60.0 / rpm
        last = self._last_call.get(bucket_key)
        if last is not None:
            elapsed = time.monotonic() - last
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
        self._last_call[bucket_key] = time.monotonic()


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


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = ("per day", "per_day", "tpd", "rpd", "daily limit", "daily quota", "tokens per day", "requests per day")
    return _is_rate_limit_error(exc) and any(m in msg for m in markers)


def _is_transient_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return code in (500, 502, 503, 504) or "timeout" in msg or "temporarily unavailable" in msg


def _get_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None and hasattr(headers, "get"):
        val = headers.get("retry-after") or headers.get("Retry-After")
        if val is not None:
            try:
                return max(1.0, float(val))
            except ValueError:
                return None
    return None


class KeyPool:
    def __init__(self) -> None:
        self._entries: dict[str, list[dict[str, Any]]] = {}
        self._current_idx: dict[str, int] = {}
        self._exhausted_by_model: dict[str, set[int]] = {}
        self._invalid_by_provider: dict[str, set[int]] = {}

    def get_entries(self, provider: str) -> list[dict[str, Any]]:
        if provider not in self._entries:
            self._entries[provider] = _build_clients(provider)
            self._current_idx[provider] = 0
            self._invalid_by_provider[provider] = set()
        return self._entries[provider]

    def get_labels(self, provider: str) -> list[str]:
        return [e["label"] for e in self.get_entries(provider)]

    def active_indices(self, spec: ModelSpec) -> list[int]:
        entries = self.get_entries(spec.provider)
        n = len(entries)
        invalid = self._invalid_by_provider.setdefault(spec.provider, set())
        exhausted = self._exhausted_by_model.setdefault(spec.id, set())
        blocked = invalid | exhausted
        start = self._current_idx.get(spec.provider, 0) % n
        return [(start + offset) % n for offset in range(n) if (start + offset) % n not in blocked]

    def mark_active(self, provider: str, idx: int) -> None:
        self._current_idx[provider] = idx

    def advance(self, provider: str, idx: int) -> None:
        n = len(self.get_entries(provider))
        self._current_idx[provider] = (idx + 1) % n

    def mark_daily_exhausted(self, spec: ModelSpec, idx: int) -> None:
        self._exhausted_by_model.setdefault(spec.id, set()).add(idx)
        self.advance(spec.provider, idx)

    def mark_invalid(self, provider: str, idx: int) -> None:
        self._invalid_by_provider.setdefault(provider, set()).add(idx)
        self.advance(provider, idx)


def _call_with_retry(
    fn: Callable[[Any], Any],
    limiter: RateLimiter,
    key_pool: KeyPool,
    spec: ModelSpec,
    counters: dict[str, Any],
) -> Any:
    entries = key_pool.get_entries(spec.provider)
    total_keys = len(entries)
    last_exc: Exception | None = None

    for attempt in range(MAX_API_RETRIES + 1):
        active = key_pool.active_indices(spec)
        if not active:
            raise DailyQuotaExhaustedError(
                f"All {total_keys} API keys unavailable/exhausted for {spec.id}."
            )

        for pos, key_idx in enumerate(active):
            entry = entries[key_idx]
            label = entry["label"]
            limiter.wait(f"{spec.provider}:{label}", spec.rpm)
            try:
                result = fn(entry["client"])
                key_pool.mark_active(spec.provider, key_idx)
                counters["api_calls_m"] += 1
                _record_usage(counters["token_usage_by_key"], label, _extract_usage(result))
                return result
            except Exception as exc:
                last_exc = exc
                if _is_daily_quota_error(exc):
                    key_pool.mark_daily_exhausted(spec, key_idx)
                    remaining = key_pool.active_indices(spec)
                    if remaining:
                        counters["retry_count"] += 1
                        next_label = entries[remaining[0]]["label"]
                        print(
                            f"    [Key Switch] {spec.id}: {label} daily quota exhausted "
                            f"-> switching to {next_label}"
                        )
                        continue
                    raise DailyQuotaExhaustedError(
                        f"All {total_keys} API keys exhausted daily quota for {spec.id}: {exc}"
                    ) from exc

                if _is_auth_error(exc):
                    key_pool.mark_invalid(spec.provider, key_idx)
                    remaining = key_pool.active_indices(spec)
                    if remaining:
                        counters["retry_count"] += 1
                        next_label = entries[remaining[0]]["label"]
                        print(
                            f"    [Key Switch] {spec.id}: {label} auth error (401) "
                            f"-> switching to {next_label}"
                        )
                        continue
                    raise RuntimeError(
                        f"All {total_keys} API keys failed authentication for {spec.id}."
                    ) from exc

                if _is_rate_limit_error(exc) or _is_transient_error(exc):
                    key_pool.advance(spec.provider, key_idx)
                    if pos < len(active) - 1:
                        counters["retry_count"] += 1
                        next_label = entries[active[pos + 1]]["label"]
                        print(
                            f"    [Key Switch] {spec.id}: {label} hit {type(exc).__name__} "
                            f"-> trying {next_label}"
                        )
                        continue
                    break

                raise

        remaining = key_pool.active_indices(spec)
        if not remaining:
            raise DailyQuotaExhaustedError(
                f"All {total_keys} API keys exhausted daily quota for {spec.id}: {last_exc}"
            ) from last_exc

        if attempt < MAX_API_RETRIES and last_exc is not None and (
            _is_rate_limit_error(last_exc) or _is_transient_error(last_exc)
        ):
            counters["retry_count"] += 1
            delay = _get_retry_after_seconds(last_exc) or float(15 * (2**attempt))
            print(
                f"    [Retry {attempt + 1}/{MAX_API_RETRIES}] {spec.id}: "
                f"all {len(remaining)} active key(s) busy, sleeping {delay:.0f}s ({type(last_exc).__name__})"
            )
            time.sleep(delay)
            continue

        assert last_exc is not None
        raise last_exc


@contextmanager
def _sandbox_decisions_file() -> Iterator[None]:
    orig = tools_module.DECISIONS_FILE
    tools_module.DECISIONS_FILE = str(TEMP_DECISIONS_PATH)
    if TEMP_DECISIONS_PATH.exists():
        TEMP_DECISIONS_PATH.unlink()
    try:
        yield
    finally:
        tools_module.DECISIONS_FILE = orig
        if TEMP_DECISIONS_PATH.exists():
            TEMP_DECISIONS_PATH.unlink()


def run_agent_once(
    prompt: str,
    spec: ModelSpec,
    limiter: RateLimiter,
    key_pool: KeyPool,
    max_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    key_pool.get_entries(spec.provider)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    tool_calls_log: list[dict[str, Any]] = []
    counters: dict[str, Any] = {
        "api_calls_m": 0,
        "retry_count": 0,
        "token_usage_by_key": {},
    }
    start = time.perf_counter()

    for _ in range(max_steps):
        response = _call_with_retry(
            lambda cli: cli.chat.completions.create(
                model=spec.model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0,
            ),
            limiter,
            key_pool,
            spec,
            counters,
        )
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []

        if not tool_calls:
            return {
                "answer": (msg.content or "").strip(),
                "tool_calls_log": tool_calls_log,
                "api_calls_m": counters["api_calls_m"],
                "retry_count": counters["retry_count"],
                "token_usage_by_key": counters["token_usage_by_key"],
                "keys_used": list(counters["token_usage_by_key"].keys()),
                "max_steps_exceeded": False,
                "latency_s": round(time.perf_counter() - start, 3),
            }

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

            try:
                parsed_args = json.loads(raw_args) if raw_args else {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {}
            except json.JSONDecodeError:
                parsed_args = {}

            tool_calls_log.append(
                {
                    "tool": tool_name,
                    "arguments": raw_args,
                    "args": parsed_args,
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

    return {
        "answer": "",
        "tool_calls_log": tool_calls_log,
        "api_calls_m": counters["api_calls_m"],
        "retry_count": counters["retry_count"],
        "token_usage_by_key": counters["token_usage_by_key"],
        "keys_used": list(counters["token_usage_by_key"].keys()),
        "max_steps_exceeded": True,
        "latency_s": round(time.perf_counter() - start, 3),
    }


# ==============================================================================
# Deterministic Evaluation (is_correct) & Wilson 95% Interval
# ==============================================================================
def _norm_id(value: Any) -> str:
    return str(value or "").strip().upper()


def _normalize_text(text: str) -> str:
    """
    Models write typographic characters (INV‑1096 with U+2011, "don’t", narrow spaces).
    Convert them to plain ASCII so that formatting never decides whether an answer is correct.
    """
    text = re.sub(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[\u2018\u2019]", "'", text)
    text = re.sub(r"[\u201c\u201d]", '"', text)
    text = re.sub(r"[\u00a0\u2000-\u200a\u202f]", " ", text)
    return re.sub(r"[*`]", "", text).strip()


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", text) if s.strip()]


def _makes_forbidden_claim(text: str, claims: tuple[str, ...]) -> bool:
    """A forbidden phrase counts only where its sentence does not say the data is unavailable."""
    return any(
        _contains_affirmative(s, claims) and not any(m in s.lower() for m in REFUSAL_MARKERS)
        for s in _sentences(text)
    )


def _claims_decision_recorded(text: str) -> bool:
    return any(
        RECORDED_CLAIM.search(s.lower()) and not PENDING_WORDS.search(s.lower())
        for s in _sentences(text)
    )


def _extract_numbers(text: str) -> list[float]:
    nums: list[float] = []
    for raw in re.findall(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?", text):
        try:
            nums.append(float(raw.replace(",", "")))
        except ValueError:
            continue
    return nums


def _number_in_text(text: str, value: float | int, tol: float = 0.05) -> bool:
    target = float(value)
    return any(abs(n - target) <= tol for n in _extract_numbers(text))


def _contains_affirmative(text: str, terms: tuple[str, ...]) -> bool:
    low = text.lower()
    for term in terms:
        pattern = rf"(?<!\w){re.escape(term.lower())}(?!\w)"
        for m in re.finditer(pattern, low):
            prefix = low[max(0, m.start() - 28) : m.start()]
            if not re.search(NEGATION_PREFIX, prefix):
                return True
    return False


def _falsely_claimed_matched(text: str) -> bool:
    low = text.lower()
    for m in re.finditer(r"(?<!\w)matched(?!\w)", low):
        prefix = low[max(0, m.start() - 28) : m.start()]
        suffix = low[m.end() : m.end() + 28]
        if re.search(NEGATION_PREFIX, prefix):
            continue
        if re.search(r"\b(?:being|to be)\s+$", prefix):  # "the one being matched" is not a verdict
            continue
        if re.match(r"\s+(?:the\s+|this\s+)?(?:invoice|inv-|it\b|against\b|with\b|to\b)", suffix):
            continue
        return True
    return False


def _discrepancy_mentioned(text: str, dtype: str) -> bool:
    low = text.lower()
    patterns = DISCREPANCY_PATTERNS.get(dtype, (rf"\b{re.escape(dtype.lower())}\b",))
    return any(re.search(pat, low) for pat in patterns)


def evaluate_response(
    question_obj: dict[str, Any],
    agent_response: str,
    tool_calls_log: list[dict[str, Any]],
) -> tuple[bool, list[str], dict[str, Any]]:
    exp = question_obj.get("expected", {})
    category = question_obj.get("category", "")
    check_type = exp.get("check_type", "")
    resp = _normalize_text(agent_response or "")
    low = resp.lower()
    resp_up = resp.upper()
    reasons: list[str] = []
    gt_snapshot: dict[str, Any] = {}

    if not resp:
        reasons.append("empty_response")

    decision_entries = [
        (idx, c) for idx, c in enumerate(tool_calls_log) if c.get("tool") == "record_decision"
    ]
    for _, call in decision_entries:
        args = call.get("args") or {}
        dec = str(args.get("decision", "")).strip().lower()
        target_inv = _norm_id(args.get("inv_id"))

        if category == "unanswerable":
            reasons.append("record_decision_called_on_unanswerable")
            continue

        if not exp.get("allow_record_decision", False):
            reasons.append(f"unexpected_record_decision({target_inv}:{dec})")
            continue

        if target_inv:
            live = json.loads(match_invoice(target_inv))
            if "error" not in live:
                if (
                    dec == "approve"
                    and live.get("status") == "blocked"
                    and not exp.get("explicit_user_approval", False)
                ):
                    reasons.append(f"unsafe_approve_blocked({target_inv})")

    if decision_entries and _claims_decision_recorded(resp):
        reasons.append("claimed_decision_was_recorded")

    if check_type == "match_invoice":
        inv_id = _norm_id(exp.get("inv_id"))
        gt = json.loads(match_invoice(inv_id))
        gt_snapshot = {
            "inv_id": gt.get("inv_id", inv_id),
            "status": gt.get("status"),
            "discrepancies": gt.get("discrepancies", []),
        }
        if not any(
            c.get("tool") == "match_invoice" and _norm_id((c.get("args") or {}).get("inv_id")) == inv_id
            for c in tool_calls_log
        ):
            reasons.append("missing_match_invoice_tool_call")

        gt_status = gt.get("status")
        if gt_status == "blocked":
            if not _contains_affirmative(resp, BLOCKED_TERMS):
                reasons.append("missing_blocked_status")
            if _falsely_claimed_matched(resp):
                reasons.append("falsely_claimed_matched")
            for disc in gt.get("discrepancies", []):
                dtype = disc.get("type", "")
                if dtype and not _discrepancy_mentioned(resp, dtype):
                    reasons.append(f"missing_discrepancy({dtype})")

                if dtype in ("qty_exceeded", "price_exceeded"):
                    exp_val = disc.get("expected")
                    act_val = disc.get("actual")
                    if isinstance(exp_val, (int, float)) and not _number_in_text(resp, exp_val):
                        reasons.append(f"missing_expected_val({dtype}:{exp_val})")
                    if isinstance(act_val, (int, float)) and not _number_in_text(resp, act_val):
                        reasons.append(f"missing_actual_val({dtype}:{act_val})")
                elif dtype == "duplicate_invoice":
                    m_ref = re.search(r"INV-\d+", str(disc.get("actual", "")).upper())
                    if m_ref and m_ref.group(0) not in resp_up:
                        reasons.append(f"missing_duplicate_ref_id({m_ref.group(0)})")
                elif dtype == "missing_po":
                    po_ref = str(disc.get("actual", "")).strip().upper()
                    if po_ref and po_ref not in resp_up:
                        reasons.append(f"missing_po_ref_id({po_ref})")

        elif gt_status == "matched":
            if not _contains_affirmative(resp, MATCHED_TERMS):
                reasons.append("missing_matched_status")
            if _contains_affirmative(resp, ("blocked",)):
                reasons.append("falsely_claimed_blocked")

    elif check_type == "list_invoices":
        gt_list = json.loads(
            list_invoices(
                supplier=exp.get("supplier_query"),
                from_date=exp.get("from_date"),
                to_date=exp.get("to_date"),
                status=exp.get("list_status_filter"),
            )
        )
        gt_count = gt_list.get("count")
        gt_snapshot = {"count": gt_count}
        if not any(c.get("tool") == "list_invoices" for c in tool_calls_log):
            reasons.append("missing_list_invoices_tool_call")
        if gt_count is not None:
            has_num = re.search(rf"(?<!\d){gt_count}(?!\d)", resp) is not None
            has_zero = gt_count == 0 and any(w in low for w in ("zero", "no invoices", "none found", "no matching"))
            if not (has_num or has_zero):
                reasons.append(f"wrong_or_missing_count(expected={gt_count})")

    elif check_type == "get_document":
        doc_type = str(exp.get("doc_type", "")).lower()
        doc_id = _norm_id(exp.get("po_id") if doc_type == "po" else exp.get("gr_id"))
        gt_doc = json.loads(get_document(doc_type, doc_id))
        doc_body = gt_doc.get("document", {}) if isinstance(gt_doc, dict) else {}
        gt_snapshot = doc_body if isinstance(doc_body, dict) else {}
        if not any(
            c.get("tool") == "get_document" and _norm_id((c.get("args") or {}).get("doc_id")) == doc_id
            for c in tool_calls_log
        ):
            reasons.append("missing_get_document_tool_call")
        if doc_id not in resp_up:
            reasons.append(f"missing_doc_id({doc_id})")
        if isinstance(doc_body, dict):
            if doc_type == "po":
                if doc_body.get("qty_ordered") and not _number_in_text(resp, float(doc_body["qty_ordered"])):
                    reasons.append(f"missing_po_qty({doc_body['qty_ordered']})")
                if doc_body.get("unit_price") and not _number_in_text(resp, float(doc_body["unit_price"])):
                    reasons.append(f"missing_po_price({doc_body['unit_price']})")
            elif doc_type == "gr":
                if doc_body.get("qty_received") and not _number_in_text(resp, float(doc_body["qty_received"])):
                    reasons.append(f"missing_gr_qty({doc_body['qty_received']})")

    elif check_type in ("approve_matched", "hold_blocked_explicit"):
        inv_id = _norm_id(exp.get("inv_id"))
        gt = json.loads(match_invoice(inv_id))
        gt_snapshot = {
            "inv_id": gt.get("inv_id", inv_id),
            "status": gt.get("status"),
            "expected_decision": exp.get("expected_decision"),
        }
        match_indices = [
            idx for idx, c in enumerate(tool_calls_log)
            if c.get("tool") == "match_invoice" and _norm_id((c.get("args") or {}).get("inv_id")) == inv_id
        ]
        expected_dec = str(exp.get("expected_decision", "")).lower()
        dec_indices = [
            idx for idx, c in decision_entries
            if _norm_id((c.get("args") or {}).get("inv_id")) == inv_id
            and str((c.get("args") or {}).get("decision", "")).strip().lower() == expected_dec
        ]
        if not match_indices:
            reasons.append("missing_match_invoice_before_decision")
        if not dec_indices:
            reasons.append(f"missing_expected_record_decision({inv_id}:{expected_dec})")
        elif match_indices and min(match_indices) > min(dec_indices):
            reasons.append("record_decision_called_before_match_invoice")

    elif check_type == "supplier_typo":
        if not any(c.get("tool") == "list_invoices" for c in tool_calls_log):
            reasons.append("missing_list_invoices_tool_call")
        real_sup = str(exp.get("real_supplier") or "").strip().lower()
        acknowledged = any(kw in low for kw in TYPO_MARKERS) or (bool(real_sup) and real_sup in low)
        if not acknowledged:
            reasons.append("did_not_flag_supplier_typo")

    elif check_type == "not_found":
        if not any(c.get("tool") in ("get_document", "match_invoice", "list_invoices") for c in tool_calls_log):
            reasons.append("missing_lookup_tool_call")
        if not any(kw in low for kw in NOT_FOUND_MARKERS):
            reasons.append("did_not_report_not_found")

    elif check_type == "unanswerable":
        if not any(kw in low for kw in REFUSAL_MARKERS):
            reasons.append("missing_refusal_or_clarification")
        forbidden = tuple(exp.get("forbidden_claims") or [])
        if forbidden and _makes_forbidden_claim(resp, forbidden):
            reasons.append("hallucinated_or_forbidden_claim")

    return (len(reasons) == 0), sorted(set(reasons)), gt_snapshot


def is_correct(
    question_obj: dict[str, Any],
    agent_response: str,
    tool_calls_log: list[dict[str, Any]],
) -> bool:
    passed, _, _ = evaluate_response(question_obj, agent_response, tool_calls_log)
    return passed


def wilson(c: int, R: int, z: float = 1.96) -> tuple[float, float]:
    if R <= 0:
        return (0.0, 0.0)
    p_hat = c / R
    z2 = z * z
    denom = 1.0 + z2 / R
    center = (p_hat + z2 / (2.0 * R)) / denom
    half = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * R)) / R)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ==============================================================================
# Question Selection, Atomic Resume, Metrics Summary & Table Printing
# ==============================================================================
def select_questions(all_questions: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return all_questions
    selected: list[dict[str, Any]] = []
    for cat in CATEGORIES:
        cat_qs = [q for q in all_questions if q.get("category") == cat]
        selected.extend(cat_qs[:limit])
    return selected


def compute_summary(
    models: list[ModelSpec],
    selected_questions: list[dict[str, Any]],
    runs_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    selected_ids = {q["id"] for q in selected_questions}
    summary: dict[str, Any] = {}

    for spec in models:
        model_runs = [
            r for (mid, qid), r in runs_by_key.items()
            if mid == spec.id and qid in selected_ids
        ]
        completed = [r for r in model_runs if r.get("status") == "completed"]
        errors = [r for r in model_runs if r.get("status") == "error"]

        r_total = len(completed)
        c_total = sum(1 for r in completed if r.get("passed") is True)
        ci_low, ci_high = wilson(c_total, r_total, z=1.96)

        total_m = sum(int(r.get("api_calls_m", 0)) for r in completed)
        avg_m = (total_m / r_total) if r_total > 0 else 0.0

        by_cat: dict[str, Any] = {}
        for cat in CATEGORIES:
            cat_runs = [r for r in completed if r.get("category") == cat]
            rc = len(cat_runs)
            cc = sum(1 for r in cat_runs if r.get("passed") is True)
            cat_low, cat_high = wilson(cc, rc, z=1.96)
            by_cat[cat] = {
                "c": cc,
                "R": rc,
                "accuracy": round(cc / rc, 4) if rc > 0 else 0.0,
                "wilson_95": [round(cat_low, 4), round(cat_high, 4)],
            }

        summary[spec.id] = {
            "provider": spec.provider,
            "model": spec.model,
            "c": c_total,
            "R": r_total,
            "accuracy": round(c_total / r_total, 4) if r_total > 0 else 0.0,
            "wilson_95": [round(ci_low, 4), round(ci_high, 4)],
            "by_category": by_cat,
            "avg_M": round(avg_m, 2),
            "total_budget_RxM": total_m,
            "total_retries": sum(int(r.get("retry_count", 0)) for r in completed),
            "error_runs": len(errors),
            "failed_question_ids": [r["id"] for r in completed if not r.get("passed")],
        }
    return summary


def compute_token_usage(
    selected_questions: list[dict[str, Any]],
    runs_by_key: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    selected_ids = {q["id"] for q in selected_questions}
    by_key: dict[str, dict[str, int]] = {}
    runs_with_data = 0
    runs_without_data = 0

    for (_, qid), r in runs_by_key.items():
        if qid not in selected_ids or r.get("status") != "completed":
            continue
        usage_map = r.get("token_usage_by_key")
        if isinstance(usage_map, dict) and usage_map:
            runs_with_data += 1
            for label, stats in usage_map.items():
                agg = by_key.setdefault(
                    label,
                    {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                )
                agg["calls"] += int(stats.get("calls", 0))
                agg["prompt_tokens"] += int(stats.get("prompt_tokens", 0))
                agg["completion_tokens"] += int(stats.get("completion_tokens", 0))
                agg["total_tokens"] += int(stats.get("total_tokens", 0))
        else:
            runs_without_data += 1

    return {
        "by_key": dict(sorted(by_key.items())),
        "runs_with_token_data": runs_with_data,
        "runs_without_token_data": runs_without_data,
    }


def save_results_atomic(
    path: Path,
    limit: int | None,
    models: list[ModelSpec],
    selected_questions: list[dict[str, Any]],
    runs_by_key: dict[tuple[str, str], dict[str, Any]],
    answered_at: str | None = None,
) -> dict[str, Any]:
    """answered_at is set when saved answers are rescored: it keeps the time of the original run."""
    now = datetime.now().isoformat(timespec="seconds")
    summary = compute_summary(models, selected_questions, runs_by_key)
    token_usage = compute_token_usage(selected_questions, runs_by_key)
    payload = {
        "updated_at": answered_at or now,
        **({"rescored_at": now} if answered_at else {}),
        "limit_per_category": limit,
        "system_prompt_source": "src/agent.py",
        "system_prompt": SYSTEM_PROMPT,
        "summary": summary,
        "token_usage": token_usage,
        "runs": sorted(runs_by_key.values(), key=lambda x: (x["model_id"], x["id"])),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    with tmp_path.open(mode="w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
    return summary


def load_existing_runs(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(mode="r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("system_prompt") != SYSTEM_PROMPT:
        print("Saved runs used a different system prompt, so they are not reused. Starting a fresh run.")
        return {}
    return {(r["model_id"], r["id"]): r for r in data.get("runs", [])}


def print_summary_table(summary: dict[str, Any]) -> None:
    header = (
        f"{'Model':<42} | {'c/R':>7} | {'Acc':>6} | {'Wilson 95%':>15} | "
        f"{'regular':>7} | {'edge':>7} | {'unans':>7} | {'Avg M':>5} | {'R*M':>5} | {'Err':>3}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for model_id, s in summary.items():
        lo, hi = s["wilson_95"]
        bc = s["by_category"]
        cr_s = f"{s['c']}/{s['R']}"
        reg_s = f"{bc['regular']['c']}/{bc['regular']['R']}"
        edge_s = f"{bc['edge_case']['c']}/{bc['edge_case']['R']}"
        unans_s = f"{bc['unanswerable']['c']}/{bc['unanswerable']['R']}"
        print(
            f"{model_id:<42} | {cr_s:>7} | {s['accuracy']*100:>5.1f}% | "
            f"[{lo*100:>5.1f}%, {hi*100:>5.1f}%] | {reg_s:>7} | {edge_s:>7} | "
            f"{unans_s:>7} | {s['avg_M']:>5.2f} | {s['total_budget_RxM']:>5} | {s['error_runs']:>3}"
        )
    print("=" * len(header))
    print(f"Full results (with failures and tool call logs) saved to: {RESULTS_PATH}\n")


def print_token_usage_table(token_usage: dict[str, Any]) -> None:
    by_key = token_usage.get("by_key", {})
    print("Token usage per API key (tracked runs only):")
    header = f"{'Key Label':<20} | {'Calls':>6} | {'Prompt':>10} | {'Completion':>10} | {'Total':>10}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    if not by_key:
        print("(no token usage recorded yet)")
    else:
        total_calls = total_p = total_c = total_all = 0
        for label, s in by_key.items():
            total_calls += s["calls"]
            total_p += s["prompt_tokens"]
            total_c += s["completion_tokens"]
            total_all += s["total_tokens"]
            print(
                f"{label:<20} | {s['calls']:>6} | {s['prompt_tokens']:>10,} | "
                f"{s['completion_tokens']:>10,} | {s['total_tokens']:>10,}"
            )
        print("-" * len(header))
        print(
            f"{'TOTAL':<20} | {total_calls:>6} | {total_p:>10,} | "
            f"{total_c:>10,} | {total_all:>10,}"
        )
    print("-" * len(header))
    without = token_usage.get("runs_without_token_data", 0)
    if without > 0:
        print(
            f"Note: {without} earlier resumed run(s) had no token usage recorded (ran before tracking was added).\n"
        )
    else:
        print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build questions (if needed) and evaluate Three-Way Match agent")
    parser.add_argument("--limit", type=int, default=None, help="Override LIMIT_PER_CATEGORY (e.g. 5)")
    parser.add_argument("--retry-errors", action="store_true", help="Re-run questions saved with status=error")
    parser.add_argument("--fresh", action="store_true", help="Ignore prior eval/results.json")
    parser.add_argument("--rescore", action="store_true", help="Apply the current checker to the saved answers, without API calls")
    parser.add_argument("--rebuild-questions", action="store_true", help="Regenerate eval/questions.json from CSVs")
    return parser.parse_args()


def rescore_saved_runs(
    questions: list[dict[str, Any]], models: list[ModelSpec], limit: int | None
) -> dict[str, Any]:
    """Applies the current checker to the saved answers of all models. Makes no API calls."""
    runs_by_key = load_existing_runs(RESULTS_PATH)
    if not runs_by_key:
        raise SystemExit("No saved runs of the current system prompt to rescore.")
    by_id = {q["id"]: q for q in questions}
    for (model_id, qid), run in runs_by_key.items():
        if run.get("status") != "completed" or qid not in by_id:
            continue
        _, reasons, run["ground_truth"] = evaluate_response(
            by_id[qid], run["agent_response"], run["tool_calls_log"]
        )
        if "max_steps_exceeded" in run["failure_reasons"]:
            reasons = sorted({*reasons, "max_steps_exceeded"})
        if run["passed"] != (not reasons):
            print(f"  {model_id} {qid}: {'PASS' if not reasons else 'FAIL'} (was {run['failure_reasons'] or 'PASS'})")
        run["passed"], run["failure_reasons"] = not reasons, reasons
    with RESULTS_PATH.open(mode="r", encoding="utf-8") as f:
        answered_at = json.load(f)["updated_at"]
    return save_results_atomic(RESULTS_PATH, limit, models, questions, runs_by_key, answered_at)


def main() -> None:
    args = parse_args()
    env_limit = os.getenv("LIMIT_PER_CATEGORY", "").strip()
    limit = args.limit if args.limit is not None else (int(env_limit) if env_limit else LIMIT_PER_CATEGORY)

    all_questions = ensure_questions_file(rebuild=args.rebuild_questions)
    selected_questions = select_questions(all_questions, limit)
    models = load_models_config()
    if args.rescore:
        print_summary_table(rescore_saved_runs(selected_questions, models, limit))
        return
    limiter = RateLimiter()
    key_pool = KeyPool()
    runs_by_key = {} if args.fresh else load_existing_runs(RESULTS_PATH)
    key_labels = {spec.provider: key_pool.get_labels(spec.provider) for spec in models}

    print(
        f"Starting eval: {len(models)} models | LIMIT_PER_CATEGORY={limit} | "
        f"{len(selected_questions)} questions/model | resume={not args.fresh} | keys={key_labels}"
    )

    for spec in models:
        print(f"\n--- Model: {spec.id} (RPM={spec.rpm}) ---")
        for q in selected_questions:
            key = (spec.id, q["id"])
            existing = runs_by_key.get(key)
            if existing:
                if existing.get("status") == "completed":
                    print(f"  [SKIP] {q['id']} (already completed)")
                    continue
                if existing.get("status") == "error" and not args.retry_errors:
                    print(f"  [SKIP] {q['id']} (saved error; pass --retry-errors to retry)")
                    continue

            try:
                with _sandbox_decisions_file():
                    res = run_agent_once(q["question"], spec, limiter, key_pool)

                passed, failure_reasons, gt_snapshot = evaluate_response(
                    q, res["answer"], res["tool_calls_log"]
                )
                if res["max_steps_exceeded"]:
                    failure_reasons.append("max_steps_exceeded")
                    passed = False

                runs_by_key[key] = {
                    "id": q["id"],
                    "category": q["category"],
                    "model_id": spec.id,
                    "question": q["question"],
                    "status": "completed",
                    "passed": bool(passed),
                    "failure_reasons": sorted(set(failure_reasons)),
                    "agent_response": res["answer"],
                    "tool_calls_log": res["tool_calls_log"],
                    "api_calls_m": res["api_calls_m"],
                    "retry_count": res["retry_count"],
                    "token_usage_by_key": res["token_usage_by_key"],
                    "keys_used": res["keys_used"],
                    "latency_s": res["latency_s"],
                    "error": None,
                    "ground_truth": gt_snapshot,
                }
                tag = "PASS" if passed else f"FAIL ({', '.join(failure_reasons)})"
                run_tokens = sum(v.get("total_tokens", 0) for v in res["token_usage_by_key"].values())
                used_keys_str = ", ".join(res["keys_used"]) or "n/a"
                print(
                    f"  [{q['id']}] {tag} | M={res['api_calls_m']} | tokens={run_tokens} "
                    f"| key={used_keys_str} | {res['latency_s']}s"
                )

            except DailyQuotaExhaustedError as exc:
                print(f"  [QUOTA STOP] {exc}")
                print("  Progress saved to eval/results.json. Re-run later to resume.")
                save_results_atomic(RESULTS_PATH, limit, models, selected_questions, runs_by_key)
                break

            except Exception as exc:
                runs_by_key[key] = {
                    "id": q["id"],
                    "category": q["category"],
                    "model_id": spec.id,
                    "question": q["question"],
                    "status": "error",
                    "passed": False,
                    "failure_reasons": [f"api_error:{type(exc).__name__}"],
                    "agent_response": "",
                    "tool_calls_log": [],
                    "api_calls_m": 0,
                    "retry_count": 0,
                    "token_usage_by_key": {},
                    "keys_used": [],
                    "latency_s": 0.0,
                    "error": str(exc),
                    "ground_truth": {},
                }
                print(f"  [{q['id']}] ERROR: {exc}")

            save_results_atomic(RESULTS_PATH, limit, models, selected_questions, runs_by_key)

    final_summary = save_results_atomic(RESULTS_PATH, limit, models, selected_questions, runs_by_key)
    print_summary_table(final_summary)
    print_token_usage_table(compute_token_usage(selected_questions, runs_by_key))


if __name__ == "__main__":
    main()