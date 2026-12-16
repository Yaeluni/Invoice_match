import csv
import json
import os
from datetime import datetime

DATA_DIR = "data"
PO_FILE = os.path.join(DATA_DIR, "purchase_orders.csv")
GR_FILE = os.path.join(DATA_DIR, "goods_receipts.csv")
INV_FILE = os.path.join(DATA_DIR, "invoices.csv")
DECISIONS_FILE = os.path.join(DATA_DIR, "decisions.csv")


def _read_csv(filepath: str) -> list[dict]:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"הקובץ {filepath} לא נמצא")
    with open(filepath, mode="r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _to_json(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _evaluate_invoice_internal(
    inv_id: str,
    invoices: list[dict],
    pos: list[dict],
    grs: list[dict],
) -> dict:
    inv_clean = inv_id.strip().upper()
    inv = next((row for row in invoices if row["inv_id"].strip().upper() == inv_clean), None)
    if not inv:
        raise ValueError(f"חשבונית '{inv_id}' לא נמצאה במערכת")

    po_id = inv["po_id"].strip().upper()
    po = next((row for row in pos if row["po_id"].strip().upper() == po_id), None)
    matching_grs = [row for row in grs if row["po_id"].strip().upper() == po_id]

    discrepancies = []

    # 1. בדיקת קיום הזמנת רכש (PO)
    if not po:
        discrepancies.append({
            "type": "missing_po",
            "description": "הזמנת רכש (PO) אינה קיימת במערכת",
            "expected": "הזמנת רכש תקפה",
            "actual": inv["po_id"],
        })

    # 2. בדיקת קיום קבלת טובין (GR)
    if not matching_grs:
        discrepancies.append({
            "type": "missing_gr",
            "description": "לא נרשמה קבלת טובין (GR) עבור הזמנה זו",
            "expected": "תעודת קבלת טובין",
            "actual": "חסר GR",
        })

    # 3. בדיקת חשבונית כפולה (אותו ספק, אותו PO ואותו סכום כולל)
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
                "description": f"חשבונית כפולה לחשבונית קיימת ({sorted_dups[0]['inv_id']}) עם אותו ספק, PO וסכום",
                "expected": "חשבונית יחידה להזמנה וסכום זה",
                "actual": f"כפילות של {sorted_dups[0]['inv_id']} (סכום: {inv_total})",
            })

    # 4. בדיקת כמות שחויבה מול כמות שהתקבלה (qty_billed <= qty_received)
    if matching_grs:
        qty_billed = int(inv["qty_billed"])
        qty_received = sum(int(g["qty_received"]) for g in matching_grs)
        if qty_billed > qty_received:
            discrepancies.append({
                "type": "qty_exceeded",
                "description": "הכמות שחויבה בחשבונית גדולה מהכמות שהתקבלה בפועל",
                "expected": qty_received,
                "actual": qty_billed,
            })

    # 5. בדיקת סטיית מחיר מהזמנת הרכש (עד 2% מותר)
    if po:
        po_price = float(po["unit_price"])
        inv_price = float(inv["unit_price"])
        if inv_price > po_price * 1.02 + 1e-6:
            pct_diff = round(((inv_price - po_price) / po_price) * 100, 2)
            discrepancies.append({
                "type": "price_exceeded",
                "description": f"מחיר היחידה חורג ב-{pct_diff}% ממחיר ההזמנה (המותר עד 2%)",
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


def list_invoices(
    supplier: str | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    status: str | None = None,
) -> str:
    """מחזיר רשימת חשבוניות מסוננת כולל סטטוס ההתאמה (matched / blocked)."""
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
                return _to_json({"error": f"סטטוס לא חוקי: '{status}'. יש להשתמש ב-matched או blocked."})

        results = []
        for inv in invoices:
            if supplier and supplier.strip() not in inv["supplier"]:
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
            })

        return _to_json({"count": len(results), "invoices": results})
    except Exception as e:
        return _to_json({"error": str(e)})


def get_document(doc_type: str, doc_id: str) -> str:
    """מקבל סוג מסמך (po / gr / invoice) ומזהה מסמך, ומחזיר את המסמך המלא."""
    try:
        if not doc_type or not doc_id:
            return _to_json({"error": "חובה לספק סוג מסמך (doc_type) ומזהה מסמך (doc_id)."})

        dtype = doc_type.strip().lower()
        did = doc_id.strip().upper()

        mapping = {
            "po": (PO_FILE, "po_id"),
            "gr": (GR_FILE, "gr_id"),
            "invoice": (INV_FILE, "inv_id"),
            "inv": (INV_FILE, "inv_id"),
        }

        if dtype not in mapping:
            return _to_json({"error": f"סוג מסמך לא מוכר: '{doc_type}'. ערכים מותרים: po, gr, invoice."})

        filepath, id_col = mapping[dtype]
        rows = _read_csv(filepath)
        doc = next((r for r in rows if r[id_col].strip().upper() == did), None)

        if not doc:
            return _to_json({"error": f"מסמך מסוג {dtype} עם מזהה '{doc_id}' לא נמצא."})

        return _to_json({"doc_type": dtype, "document": doc})
    except Exception as e:
        return _to_json({"error": str(e)})


def match_invoice(inv_id: str) -> str:
    """בודק התאמה מלאה של חשבונית מול PO ו-GR ומחזיר status (matched/blocked) ורשימת פערים."""
    try:
        if not inv_id:
            return _to_json({"error": "חובה לציין מזהה חשבונית (inv_id)."})
        invoices = _read_csv(INV_FILE)
        pos = _read_csv(PO_FILE)
        grs = _read_csv(GR_FILE)
        result = _evaluate_invoice_internal(inv_id, invoices, pos, grs)
        return _to_json(result)
    except Exception as e:
        return _to_json({"error": str(e)})


def record_decision(inv_id: str, decision: str, reason: str) -> str:
    """רושם החלטת משתמש/סוכן (approve / hold / reject) לקובץ data/decisions.csv."""
    try:
        if not inv_id or not decision:
            return _to_json({"error": "חובה לציין מזהה חשבונית (inv_id) והחלטה (decision)."})

        dec_clean = decision.strip().lower()
        if dec_clean not in ("approve", "hold", "reject"):
            return _to_json({"error": f"החלטה לא חוקית: '{decision}'. ערכים מותרים: approve, hold, reject."})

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
            "message": f"ההחלטה '{dec_clean}' עבור חשבונית {eval_res['inv_id']} נשמרה בהצלחה.",
            "recorded": row,
        })
    except Exception as e:
        return _to_json({"error": str(e)})


# סכמות מוכנות לחיבור למודל השפה (Tool Calling) בשלב הבא
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_invoices",
            "description": "שליפת רשימת חשבוניות עם אפשרות סינון לפי ספק, טווח תאריכים או סטטוס התאמה (matched / blocked).",
            "parameters": {
                "type": "object",
                "properties": {
                    "supplier": {"type": "string", "description": "שם ספק או חלק ממנו"},
                    "from_date": {"type": "string", "description": "תאריך התחלה בפורמט YYYY-MM-DD"},
                    "to_date": {"type": "string", "description": "תאריך סיום בפורמט YYYY-MM-DD"},
                    "status": {"type": "string", "enum": ["matched", "blocked"], "description": "סינון לפי סטטוס התאמה"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_document",
            "description": "שליפת פרטי מסמך מלאים לפי סוג המסמך (po, gr, invoice) ומזהה המסמך.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_type": {"type": "string", "enum": ["po", "gr", "invoice"], "description": "סוג המסמך"},
                    "doc_id": {"type": "string", "description": "מזהה המסמך, למשל PO-1001, GR-1001 או INV-1001"},
                },
                "required": ["doc_type", "doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "match_invoice",
            "description": "ביצוע התאמה תלת-כיוונית (3-Way Match) של חשבונית מול הזמנת הרכש וקבלת הטובין, כולל פירוט פערים.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inv_id": {"type": "string", "description": "מזהה החשבונית, למשל INV-1001"},
                },
                "required": ["inv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_decision",
            "description": "תיעוד החלטה (approve, hold, reject) ונימוק עבור חשבונית לקובץ ההחלטות.",
            "parameters": {
                "type": "object",
                "properties": {
                    "inv_id": {"type": "string", "description": "מזהה החשבונית"},
                    "decision": {"type": "string", "enum": ["approve", "hold", "reject"], "description": "ההחלטה שהתקבלה"},
                    "reason": {"type": "string", "description": "נימוק ההחלטה"},
                },
                "required": ["inv_id", "decision", "reason"],
            },
        },
    },
]