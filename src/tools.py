import csv
import difflib
import json
import os
from datetime import datetime

DATA_DIR = "data"
PO_FILE = os.path.join(DATA_DIR, "purchase_orders.csv")
GR_FILE = os.path.join(DATA_DIR, "goods_receipts.csv")
INV_FILE = os.path.join(DATA_DIR, "invoices.csv")
DECISIONS_FILE = os.path.join(DATA_DIR, "decisions.csv")
DECISIONS = ("approve", "hold", "reject")
AGENT_LIST_LIMIT = 30


def _read_csv(filepath: str) -> list[dict]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    with open(filepath, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_json(data: dict) -> str:
    # Compact output: every character a tool returns is paid for in model tokens.
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _evaluate_invoice_internal(
    inv_id: str,
    invoices: list[dict],
    pos: list[dict],
    grs: list[dict],
) -> dict:
    inv_clean = inv_id.strip().upper()
    inv = next((row for row in invoices if row["inv_id"].strip().upper() == inv_clean), None)
    if not inv:
        raise ValueError(f"Invoice '{inv_id}' was not found in the system")

    po_id = inv["po_id"].strip().upper()
    po = next((row for row in pos if row["po_id"].strip().upper() == po_id), None)
    matching_grs = [row for row in grs if row["po_id"].strip().upper() == po_id]

    discrepancies = []

    # 1. Check Purchase Order existence
    if not po:
        discrepancies.append({
            "type": "missing_po",
            "description": "Purchase Order (PO) does not exist in the system",
            "expected": "Valid Purchase Order",
            "actual": inv["po_id"],
        })

    # 2. Check Goods Receipt existence
    if not matching_grs:
        discrepancies.append({
            "type": "missing_gr",
            "description": "No Goods Receipt (GR) was recorded for this order",
            "expected": "Goods Receipt document",
            "actual": "Missing GR",
        })

    # 3. Check duplicate invoice (same supplier, PO, and total amount)
    inv_total = round(int(inv["qty_billed"]) * float(inv["unit_price"]), 2)
    same_signature = [
        row for row in invoices
        if row["supplier"].strip() == inv["supplier"].strip()
        and row["po_id"].strip().upper() == po_id
        and round(int(row["qty_billed"]) * float(row["unit_price"]), 2) == inv_total
    ]
    if len(same_signature) > 1:
        sorted_dups = sorted(same_signature, key=lambda r: (r["inv_date"], r["inv_id"]))
        if inv["inv_id"] != sorted_dups[0]["inv_id"]:
            discrepancies.append({
                "type": "duplicate_invoice",
                "description": (
                    f"Duplicate of existing invoice {sorted_dups[0]['inv_id']} "
                    f"with the same supplier, PO, and total amount"
                ),
                "expected": "Single invoice per PO and amount",
                "actual": f"Duplicate of {sorted_dups[0]['inv_id']} (amount: {inv_total})",
            })

    # 4. Check billed quantity vs received quantity (qty_billed <= qty_received)
    if matching_grs:
        qty_billed = int(inv["qty_billed"])
        qty_received = sum(int(g["qty_received"]) for g in matching_grs)
        if qty_billed > qty_received:
            discrepancies.append({
                "type": "qty_exceeded",
                "description": "Billed quantity exceeds received quantity",
                "expected": qty_received,
                "actual": qty_billed,
            })

    # 5. Check price variance against PO (up to 2% allowed)
    if po:
        po_price = float(po["unit_price"])
        inv_price = float(inv["unit_price"])
        if inv_price > po_price * 1.02 + 1e-6:
            pct_diff = round(((inv_price - po_price) / po_price) * 100, 2)
            discrepancies.append({
                "type": "price_exceeded",
                "description": f"Unit price exceeds PO price by {pct_diff}% (max allowed is 2%)",
                "expected": po_price,
                "actual": inv_price,
            })

    status = "blocked" if discrepancies else "matched"

    return {
        "inv_id": inv["inv_id"],
        "po_id": inv["po_id"],
        "supplier": inv["supplier"],
        "item": inv["item"],
        "total_amount": inv_total,
        "status": status,
        "discrepancies": discrepancies,
        "documents": {
            "purchase_order": po,
            "goods_receipt": matching_grs[0] if matching_grs else None,
            "invoice": inv,
        },
    }


def _supplier_hint(query: str, suppliers: set[str]) -> dict | None:
    """Explains an unknown supplier name and suggests the closest existing names."""
    needle = query.strip().lower()
    if any(needle in name.lower() for name in suppliers):
        return None
    by_lower = {name.lower(): name for name in suppliers}
    close = difflib.get_close_matches(needle, list(by_lower), n=3, cutoff=0.6)
    return {
        "query": query.strip(),
        "message": "No supplier with this name exists in the system.",
        "did_you_mean": [by_lower[name] for name in close],
    }


def list_invoices(
    supplier: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    status: str | None = None,
) -> str:
    """Returns a filtered list of invoices including 3-Way Match status (matched / blocked)."""
    try:
        invoices = _read_csv(INV_FILE)
        pos = _read_csv(PO_FILE)
        grs = _read_csv(GR_FILE)

        status_filter = None
        if status:
            s = status.strip().lower()
            if s in ("matched", "תואמת", "תואמות"):
                status_filter = "matched"
            elif s in ("blocked", "חסומה", "חסומות"):
                status_filter = "blocked"
            else:
                return _to_json({"error": f"Invalid status: '{status}'. Use 'matched' or 'blocked'."})

        results = []
        for inv in invoices:
            if supplier and supplier.strip().lower() not in inv["supplier"].lower():
                continue
            if from_date and inv["inv_date"] < from_date.strip():
                continue
            if to_date and inv["inv_date"] > to_date.strip():
                continue

            eval_res = _evaluate_invoice_internal(inv["inv_id"], invoices, pos, grs)
            if status_filter and eval_res["status"] != status_filter:
                continue

            results.append({
                "inv_id": inv["inv_id"],
                "po_id": inv["po_id"],
                "supplier": inv["supplier"],
                "item": inv["item"],
                "qty_billed": int(inv["qty_billed"]),
                "unit_price": float(inv["unit_price"]),
                "total_amount": eval_res["total_amount"],
                "inv_date": inv["inv_date"],
                "status": eval_res["status"],
                "discrepancies_count": len(eval_res["discrepancies"]),
                "discrepancies": [d["type"] for d in eval_res["discrepancies"]],
            })

        payload = {"count": len(results), "invoices": results}
        if supplier:
            hint = _supplier_hint(supplier, {inv["supplier"].strip() for inv in invoices})
            if hint:
                payload["supplier_not_found"] = hint
        return _to_json(payload)
    except Exception as e:
        return _to_json({"error": str(e)})


def list_invoices_for_agent(**filters) -> str:
    """
    Agent-facing list_invoices: same filters and full count, but short rows and at most
    AGENT_LIST_LIMIT of them, so one call stays under the free tier's tokens-per-minute limit.
    """
    data = json.loads(list_invoices(**filters))
    if "error" in data:
        return _to_json(data)
    fields = ("inv_id", "supplier", "item", "total_amount", "inv_date", "status", "discrepancies")
    rows = [{k: inv[k] for k in fields} for inv in data["invoices"][:AGENT_LIST_LIMIT]]
    if data["count"] > len(rows):
        data["note"] = (
            f"Showing {len(rows)} of {data['count']}. count is the full total. "
            "Filter by supplier, date or status to see the rest."
        )
    data["invoices"] = rows
    return _to_json(data)


def get_document(doc_type: str, doc_id: str) -> str:
    """Retrieves a full document (po / gr / invoice) by its ID."""
    try:
        if not doc_type or not doc_id:
            return _to_json({"error": "Both doc_type and doc_id are required."})

        dtype = doc_type.strip().lower()
        did = doc_id.strip().upper()

        mapping = {
            "po": (PO_FILE, "po_id"),
            "gr": (GR_FILE, "gr_id"),
            "invoice": (INV_FILE, "inv_id"),
            "inv": (INV_FILE, "inv_id"),
        }

        if dtype not in mapping:
            return _to_json({"error": f"Unknown doc_type: '{doc_type}'. Allowed values: po, gr, invoice."})

        filepath, id_col = mapping[dtype]
        rows = _read_csv(filepath)
        doc = next((r for r in rows if r[id_col].strip().upper() == did), None)

        if not doc:
            return _to_json({"error": f"Document of type '{dtype}' with ID '{doc_id}' was not found."})

        return _to_json({"doc_type": dtype, "document": doc})
    except Exception as e:
        return _to_json({"error": str(e)})


def match_invoice(inv_id: str) -> str:
    """Runs a full 3-Way Match check for an invoice against its PO and GR."""
    try:
        if not inv_id:
            return _to_json({"error": "inv_id is required."})
        invoices = _read_csv(INV_FILE)
        pos = _read_csv(PO_FILE)
        grs = _read_csv(GR_FILE)
        result = _evaluate_invoice_internal(inv_id, invoices, pos, grs)
        return _to_json(result)
    except Exception as e:
        return _to_json({"error": str(e)})


def propose_decision(inv_id: str, decision: str, reason: str = "") -> str:
    """
    Agent-facing side of record_decision. Validates the decision and returns it as a
    proposal WITHOUT writing anything. Only a button press in the app calls record_decision.
    """
    try:
        ids = list(dict.fromkeys(p.strip().upper() for p in (inv_id or "").split(",") if p.strip()))
        if not ids or not decision:
            return _to_json({"error": "Both inv_id and decision are required."})

        dec_clean = decision.strip().lower()
        if dec_clean not in DECISIONS:
            return _to_json({"error": f"Invalid decision: '{decision}'. Allowed values: approve, hold, reject."})

        invoices = _read_csv(INV_FILE)
        pos = _read_csv(PO_FILE)
        grs = _read_csv(GR_FILE)

        proposals, skipped = [], []
        for one_id in ids:
            try:
                res = _evaluate_invoice_internal(one_id, invoices, pos, grs)
            except ValueError as e:
                skipped.append({"inv_id": one_id, "why": str(e)})
                continue
            # A blocked invoice can only be approved one at a time, never inside a bulk request.
            if dec_clean == "approve" and res["status"] == "blocked" and len(ids) > 1:
                skipped.append({"inv_id": res["inv_id"], "why": "Blocked invoice: review it individually."})
                continue
            proposals.append({
                "inv_id": res["inv_id"],
                "supplier": res["supplier"],
                "total_amount": res["total_amount"],
                "invoice_status": res["status"],
                "discrepancies": [d["type"] for d in res["discrepancies"]],
                "decision": dec_clean,
                "reason": (reason or "").strip(),
            })

        if not proposals:
            return _to_json({"error": "No decision was proposed.", "skipped": skipped})
        return _to_json({
            "status": "pending_confirmation",
            "recorded": False,
            "message": "Nothing was saved. The user must press a decision button in the app to record it.",
            "proposals": proposals,
            "skipped": skipped,
        })
    except Exception as e:
        return _to_json({"error": str(e)})


def record_decision(inv_id: str, decision: str, reason: str) -> str:
    """Writes a decision to data/decisions.csv. Called only by the decision buttons in app.py."""
    try:
        if not inv_id or not decision:
            return _to_json({"error": "Both inv_id and decision are required."})

        dec_clean = decision.strip().lower()
        if dec_clean not in DECISIONS:
            return _to_json({"error": f"Invalid decision: '{decision}'. Allowed values: approve, hold, reject."})

        invoices = _read_csv(INV_FILE)
        pos = _read_csv(PO_FILE)
        grs = _read_csv(GR_FILE)
        eval_res = _evaluate_invoice_internal(inv_id, invoices, pos, grs)

        file_exists = os.path.exists(DECISIONS_FILE)
        fieldnames = [
            "timestamp",
            "inv_id",
            "po_id",
            "supplier",
            "total_amount",
            "invoice_status",
            "decision",
            "reason",
        ]

        row = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "inv_id": eval_res["inv_id"],
            "po_id": eval_res["po_id"],
            "supplier": eval_res["supplier"],
            "total_amount": eval_res["total_amount"],
            "invoice_status": eval_res["status"],
            "decision": dec_clean,
            "reason": (reason or "").strip(),
        }

        with open(DECISIONS_FILE, mode="a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

        return _to_json({
            "success": True,
            "message": f"Decision '{dec_clean}' for invoice {eval_res['inv_id']} was saved successfully.",
            "recorded": row,
        })
    except Exception as e:
        return _to_json({"error": str(e)})


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_invoices",
            "description": "List and filter invoices by supplier name (partial match), date range, or match status (matched / blocked). Each invoice includes its discrepancy types. If the supplier name is unknown, returns the closest existing names.",
            "parameters": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string", "description": "Supplier name or substring"},
                    "from_date": {"type": "string", "description": "Start date in YYYY-MM-DD format"},
                    "to_date": {"type": "string", "description": "End date in YYYY-MM-DD format"},
                    "status": {"type": "string", "enum": ["matched", "blocked"], "description": "Filter by 3-Way Match status"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "Retrieve full details of a single document by doc_type (po, gr, invoice) and doc_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_type": {"type": "string", "enum": ["po", "gr", "invoice"], "description": "Document type"},
                    "doc_id": {"type": "string", "description": "Document ID, e.g., PO-1001, GR-1001, or INV-1001"},
                },
                "required": ["doc_type", "doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_invoice",
            "description": "Perform a deterministic 3-Way Match check for an invoice against its PO and GR, returning status and discrepancies.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inv_id": {"type": "string", "description": "Invoice ID, e.g., INV-1001"},
                },
                "required": ["inv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_decision",
            "description": "Prepare a decision (approve, hold, reject) with a reason for the user to confirm. Saves nothing: the decision is recorded only after the user presses a button in the app.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inv_id": {"type": "string", "description": "Invoice ID, or several IDs separated by commas when the same decision applies to all of them"},
                    "decision": {"type": "string", "enum": ["approve", "hold", "reject"], "description": "Decision to propose"},
                    "reason": {"type": "string", "description": "Justification for the decision"},
                },
                "required": ["inv_id", "decision", "reason"],
            },
        },
    },
]