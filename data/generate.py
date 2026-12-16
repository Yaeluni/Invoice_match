import csv
import os
import random
from datetime import date, timedelta

SEED = 42
random.seed(SEED)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUPPLIERS = [
    "אלפא ציוד משרדי בע\"מ",
    "טכנו-ספליי פתרונות",
    "גלובל לוגיסטיקה ורכש",
    "מגה-טק חומרה",
    "אופיס-ליין שיווק",
    "פרימיום תעשיות",
    "דלתא אספקה טכנית",
    "נץ מערכות מידע",
]

ITEMS = [
    ("מחשב נייד עסקי", 4200.0),
    ("מסך מחשב 27 אינץ'", 1150.0),
    ("תחנת עגינה USB-C", 680.0),
    ("מקלדת ועכבר אלחוטיים", 240.0),
    ("כיסא ארגונומי", 1350.0),
    ("מדפסת לייזר משרדית", 1890.0),
    ("חבילת נייר צילום A4", 110.0),
    ("אוזניות מבטלות רעשים", 520.0),
    ("כונן SSD חיצוני 1TB", 430.0),
    ("נתב אלחוטי ארגוני", 950.0),
]


def random_date(start: date, days_range: int) -> date:
    return start + timedelta(days=random.randint(0, days_range))


def generate_dataset():
    base_date = date(2026, 9, 1)

    # 1. יצירת 150 הזמנות רכש (Purchase Orders)
    purchase_orders = []
    for i in range(1, 151):
        po_id = f"PO-{1000 + i}"
        supplier = random.choice(SUPPLIERS)
        item_name, base_price = random.choice(ITEMS)
        qty_ordered = random.randint(2, 40)
        unit_price = round(base_price * random.uniform(0.95, 1.05), 2)
        po_date = random_date(base_date, 60)

        purchase_orders.append({
            "po_id": po_id,
            "supplier": supplier,
            "item": item_name,
            "qty_ordered": qty_ordered,
            "unit_price": unit_price,
            "po_date": po_date.isoformat(),
        })

    # בחירת 114 הזמנות לשימוש בחשבוניות (6 מתוכן יהיו כפולות = 120 חשבוניות סה"כ)
    selected_pos = random.sample(purchase_orders, 114)

    # חלוקת 114 ההזמנות לקבוצות:
    # 90 תקינות + 6 חריגת מחיר + 6 חריגת כמות + 6 ללא GR + 6 עם PO לא קיים = 114
    normal_pos = selected_pos[:90]
    price_err_pos = selected_pos[90:96]
    qty_err_pos = selected_pos[96:102]
    no_gr_pos = selected_pos[102:108]
    # 6 המקומות הנותרים ישמשו לחשבוניות עם PO שלא קיים

    # 2. יצירת קבלות טובין (Goods Receipts) לכל ההזמנות שיש להן GR
    goods_receipts = []
    gr_by_po = {}
    gr_counter = 1

    for po in purchase_orders:
        if po in no_gr_pos:
            continue  # בכוונה לא מייצרים GR עבור קבוצה זו
        gr_id = f"GR-{1000 + gr_counter}"
        gr_counter += 1
        # ברוב המקרים התקבלה הכמות המלאה, ולעיתים משלוח חלקי
        qty_received = po["qty_ordered"] if random.random() > 0.15 else max(1, po["qty_ordered"] - random.randint(1, 3))
        gr_date = (date.fromisoformat(po["po_date"]) + timedelta(days=random.randint(2, 10))).isoformat()

        gr_record = {
            "gr_id": gr_id,
            "po_id": po["po_id"],
            "item": po["item"],
            "qty_received": qty_received,
            "gr_date": gr_date,
        }
        goods_receipts.append(gr_record)
        gr_by_po[po["po_id"]] = gr_record

    # 3. יצירת 120 חשבוניות (90 תואמות + 30 חריגות = בדיוק 25%)
    raw_invoices = []

    # א. 90 חשבוניות תואמות (כולל סטיות מחיר מותרות של עד 1.5% לבדיקת כלל ה-2%)
    for po in normal_pos:
        gr = gr_by_po[po["po_id"]]
        qty_billed = gr["qty_received"]
        # בחלק קטן מהתקינות נכניס סטייה מותרת (עד 1.5%)
        factor = random.choice([1.0, 1.0, 1.0, 1.01, 1.015])
        unit_price = round(po["unit_price"] * factor, 2)
        inv_date = (date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": qty_billed,
            "unit_price": unit_price,
            "inv_date": inv_date,
            "_tag": "matched",
        })

    # ב. פער 1: 6 חשבוניות עם מחיר גבוה ביותר מ-2% מההזמנה
    for po in price_err_pos:
        gr = gr_by_po[po["po_id"]]
        unit_price = round(po["unit_price"] * random.uniform(1.06, 1.25), 2)
        inv_date = (date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": gr["qty_received"],
            "unit_price": unit_price,
            "inv_date": inv_date,
            "_tag": "price_exceeded",
        })

    # ג. פער 2: 6 חשבוניות עם כמות שחויבה גדולה מהכמות שהתקבלה ב-GR
    for po in qty_err_pos:
        gr = gr_by_po[po["po_id"]]
        qty_billed = gr["qty_received"] + random.randint(2, 8)
        inv_date = (date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": qty_billed,
            "unit_price": po["unit_price"],
            "inv_date": inv_date,
            "_tag": "qty_exceeded",
        })

    # ד. פער 3: 6 חשבוניות ללא קבלת טובין (GR)
    for po in no_gr_pos:
        inv_date = (date.fromisoformat(po["po_date"]) + timedelta(days=random.randint(5, 14))).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": po["qty_ordered"],
            "unit_price": po["unit_price"],
            "inv_date": inv_date,
            "_tag": "missing_gr",
        })

    # ה. פער 4: 6 חשבוניות כפולות (אותו ספק, אותו PO ואותו סכום)
    for base_inv in raw_invoices[:6]:
        dup_date = (date.fromisoformat(base_inv["inv_date"]) + timedelta(days=random.randint(1, 5))).isoformat()
        raw_invoices.append({
            "po_id": base_inv["po_id"],
            "supplier": base_inv["supplier"],
            "item": base_inv["item"],
            "qty_billed": base_inv["qty_billed"],
            "unit_price": base_inv["unit_price"],
            "inv_date": dup_date,
            "_tag": "duplicate_invoice",
        })

    # ו. פער 5: 6 חשבוניות עם PO שלא קיים
    for idx in range(1, 7):
        item_name, base_price = random.choice(ITEMS)
        raw_invoices.append({
            "po_id": f"PO-990{idx}",
            "supplier": random.choice(SUPPLIERS),
            "item": item_name,
            "qty_billed": random.randint(2, 15),
            "unit_price": base_price,
            "inv_date": random_date(base_date + timedelta(days=15), 45).isoformat(),
            "_tag": "missing_po",
        })

    # ערבוב החשבוניות עם ה-seed הקבוע והקצאת מזהי INV-1001..INV-1120
    random.shuffle(raw_invoices)
    invoices = []
    tag_counts = {}

    for idx, inv in enumerate(raw_invoices, start=1):
        tag = inv.pop("_tag")
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
        invoices.append({
            "inv_id": f"INV-{1000 + idx}",
            **inv,
        })

    # כתיבת שלושת קובצי ה-CSV (UTF-8-SIG כדי שייפתחו בעברית תקינה גם באקסל)
    def write_csv(filename: str, fieldnames: list[str], rows: list[dict]):
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, mode="w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(
        "purchase_orders.csv",
        ["po_id", "supplier", "item", "qty_ordered", "unit_price", "po_date"],
        purchase_orders,
    )
    write_csv(
        "goods_receipts.csv",
        ["gr_id", "po_id", "item", "qty_received", "gr_date"],
        goods_receipts,
    )
    write_csv(
        "invoices.csv",
        ["inv_id", "po_id", "supplier", "item", "qty_billed", "unit_price", "inv_date"],
        invoices,
    )

    print(f"✅ הנתונים נוצרו בהצלחה בתיקיית '{OUTPUT_DIR}/' (SEED={SEED}):")
    print(f"   - purchase_orders.csv: {len(purchase_orders)} שורות")
    print(f"   - goods_receipts.csv:  {len(goods_receipts)} שורות")
    print(f"   - invoices.csv:        {len(invoices)} שורות")
    print("\nהתפלגות סטטוסים בחשבוניות:")
    for k, v in tag_counts.items():
        print(f"   * {k}: {v}")


if __name__ == "__main__":
    generate_dataset()