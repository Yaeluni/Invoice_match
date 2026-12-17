import csv
import os
import random
from datetime import date, timedelta

SEED = 42
random.seed(SEED)

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUPPLIERS = [
    "Alpha Office Supplies Ltd.",
    "Techno-Supply Solutions",
    "Global Logistics & Procurement",
    "Mega-Tech Hardware",
    "Office-Line Marketing",
    "Premium Industries",
    "Delta Technical Supply",
    "Hawk Information Systems",
]

ITEMS = [
    ("Business Laptop", 4200.0),
    ("27-inch Computer Monitor", 1150.0),
    ("USB-C Docking Station", 680.0),
    ("Wireless Keyboard & Mouse", 240.0),
    ("Ergonomic Chair", 1350.0),
    ("Office Laser Printer", 1890.0),
    ("A4 Copy Paper Pack", 110.0),
    ("Noise-Canceling Headphones", 520.0),
    ("External SSD 1TB", 430.0),
    ("Enterprise Wireless Router", 950.0),
]


def random_date(start: date, days_range: int) -> date:
    return start + timedelta(days=random.randint(0, days_range))


def generate_dataset():
    base_date = date(2026, 9, 1)

    # 1. Create 150 Purchase Orders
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

    # Select 114 POs for invoices (6 duplicated -> 120 invoices total)
    selected_pos = random.sample(purchase_orders, 114)
    normal_pos = selected_pos[:90]
    price_err_pos = selected_pos[90:96]
    qty_err_pos = selected_pos[96:102]
    no_gr_pos = selected_pos[102:108]

    # 2. Create Goods Receipts (skipping the 6 no_gr_pos orders)
    goods_receipts = []
    gr_by_po = {}
    gr_counter = 1

    for po in purchase_orders:
        if po in no_gr_pos:
            continue
        gr_id = f"GR-{1000 + gr_counter}"
        gr_counter += 1
        qty_received = (
            po["qty_ordered"]
            if random.random() > 0.15
            else max(1, po["qty_ordered"] - random.randint(1, 3))
        )
        gr_date = (
            date.fromisoformat(po["po_date"]) + timedelta(days=random.randint(2, 10))
        ).isoformat()

        gr_record = {
            "gr_id": gr_id,
            "po_id": po["po_id"],
            "item": po["item"],
            "qty_received": qty_received,
            "gr_date": gr_date,
        }
        goods_receipts.append(gr_record)
        gr_by_po[po["po_id"]] = gr_record

    # 3. Create 120 Invoices (90 matched + 30 blocked = 25%)
    raw_invoices = []

    # a. 90 matched invoices (allowed price variance up to 1.5%)
    for po in normal_pos:
        gr = gr_by_po[po["po_id"]]
        qty_billed = gr["qty_received"]
        factor = random.choice([1.0, 1.0, 1.0, 1.01, 1.015])
        unit_price = round(po["unit_price"] * factor, 2)
        inv_date = (
            date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))
        ).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": qty_billed,
            "unit_price": unit_price,
            "inv_date": inv_date,
            "_tag": "matched",
        })

    # b. Discrepancy 1: 6 invoices with unit_price > 2% above PO
    for po in price_err_pos:
        gr = gr_by_po[po["po_id"]]
        unit_price = round(po["unit_price"] * random.uniform(1.06, 1.25), 2)
        inv_date = (
            date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))
        ).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": gr["qty_received"],
            "unit_price": unit_price,
            "inv_date": inv_date,
            "_tag": "price_exceeded",
        })

    # c. Discrepancy 2: 6 invoices with qty_billed > qty_received
    for po in qty_err_pos:
        gr = gr_by_po[po["po_id"]]
        qty_billed = gr["qty_received"] + random.randint(2, 8)
        inv_date = (
            date.fromisoformat(gr["gr_date"]) + timedelta(days=random.randint(1, 7))
        ).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": qty_billed,
            "unit_price": po["unit_price"],
            "inv_date": inv_date,
            "_tag": "qty_exceeded",
        })

    # d. Discrepancy 3: 6 invoices missing GR
    for po in no_gr_pos:
        inv_date = (
            date.fromisoformat(po["po_date"]) + timedelta(days=random.randint(5, 14))
        ).isoformat()

        raw_invoices.append({
            "po_id": po["po_id"],
            "supplier": po["supplier"],
            "item": po["item"],
            "qty_billed": po["qty_ordered"],
            "unit_price": po["unit_price"],
            "inv_date": inv_date,
            "_tag": "missing_gr",
        })

    # e. Discrepancy 4: 6 duplicate invoices
    for base_inv in raw_invoices[:6]:
        dup_date = (
            date.fromisoformat(base_inv["inv_date"]) + timedelta(days=random.randint(1, 5))
        ).isoformat()
        raw_invoices.append({
            "po_id": base_inv["po_id"],
            "supplier": base_inv["supplier"],
            "item": base_inv["item"],
            "qty_billed": base_inv["qty_billed"],
            "unit_price": base_inv["unit_price"],
            "inv_date": dup_date,
            "_tag": "duplicate_invoice",
        })

    # f. Discrepancy 5: 6 invoices referencing non-existent POs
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

    random.shuffle(raw_invoices)
    invoices = []
    tag_counts = {}

    for idx, inv in enumerate(raw_invoices, start=1):
        tag = inv.pop("_tag")
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
        invoices.append({"inv_id": f"INV-{1000 + idx}", **inv})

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

    print(f"Dataset generated successfully in '{OUTPUT_DIR}/' (SEED={SEED}):")
    print(f"  - purchase_orders.csv: {len(purchase_orders)} rows")
    print(f"  - goods_receipts.csv:  {len(goods_receipts)} rows")
    print(f"  - invoices.csv:        {len(invoices)} rows")
    print("\nInvoice distribution:")
    for k, v in tag_counts.items():
        print(f"  * {k}: {v}")


if __name__ == "__main__":
    generate_dataset()