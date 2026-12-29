"""Fill the generated parts of docs/index.html from the project's own data.

Two blocks of the landing page are never edited by hand:
  * CASES   - the three-document comparison, taken from src.tools.match_invoice
  * RESULTS - the model comparison, taken from eval/results.json

Run from the repository root after the evaluation or the dataset changes:
    python scripts/build_landing_page.py
"""

import html
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tools import list_invoices, match_invoice  # noqa: E402

PAGE = ROOT / "docs" / "index.html"
RESULTS = ROOT / "eval" / "results.json"

# One example for each kind of result in the dataset: (invoice, tab label).
CASES = [
    ("INV-1004", "Quantity"),
    ("INV-1022", "Price"),
    ("INV-1026", "Duplicate"),
    ("INV-1034", "No receipt"),
    ("INV-1020", "No order"),
    ("INV-1001", "Matched"),
]

# Weights of the model selection table in the project report.
WEIGHTS = {"regular": 0.25, "edge_case": 0.25, "unanswerable": 0.35, "calls": 0.15}

CATEGORY_NAMES = {
    "regular": "Regular",
    "edge_case": "Edge cases",
    "unanswerable": "No answer",
}


def esc(value) -> str:
    return html.escape(str(value))


def money(value) -> str:
    return f"₪{float(value):,.2f}"


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


# ── Three-document comparison ─────────────────────────────────
def cell(label: str, value: str | None, flagged: bool = False) -> str:
    if value is None:
        return f'<div class="cell is-empty"><span class="k">{label}</span><span class="v">not listed</span></div>'
    cls = "cell is-flagged" if flagged else "cell"
    return f'<div class="{cls}"><span class="k">{label}</span><span class="v">{esc(value)}</span></div>'


def wire(state: str) -> str:
    return f'<div class="wire is-{state}" aria-hidden="true"></div>'


def missing_doc(name: str, note: str) -> str:
    return f'<div class="doc is-missing"><h4>{name}</h4><p>{note}</p></div>'


def explain(res: dict) -> str:
    """One plain sentence per discrepancy, using only values the tool returned."""
    docs = res["documents"]
    if not res["discrepancies"]:
        po_price = float(docs["purchase_order"]["unit_price"])
        diff = (float(docs["invoice"]["unit_price"]) - po_price) / po_price * 100
        return (
            f"Quantity billed equals quantity received. The price is {diff:.1f}% above the order, "
            "inside the 2% tolerance."
        )
    parts = []
    for d in res["discrepancies"]:
        kind = d["type"]
        if kind == "qty_exceeded":
            parts.append(f"Billed for more units than arrived: expected {d['expected']}, actual {d['actual']}.")
        elif kind == "price_exceeded":
            pct = (d["actual"] - d["expected"]) / d["expected"] * 100
            parts.append(
                f"Unit price is {pct:.1f}% above the order: expected {money(d['expected'])}, "
                f"actual {money(d['actual'])}."
            )
        elif kind == "duplicate_invoice":
            other = re.search(r"INV-\d+", d["actual"]).group()
            parts.append(f"Same supplier, order and total as {other}, which came first.")
        elif kind == "missing_gr":
            parts.append("No goods receipt was recorded for this order.")
        elif kind == "missing_po":
            parts.append(f"Purchase order {d['actual']} does not exist.")
    return " ".join(parts)


def render_case(inv_id: str, index: int) -> str:
    res = json.loads(match_invoice(inv_id))
    if "error" in res:
        raise SystemExit(f"{inv_id}: {res['error']}")
    po, gr, inv = (res["documents"][k] for k in ("purchase_order", "goods_receipt", "invoice"))
    kinds = {d["type"] for d in res["discrepancies"]}
    qty_bad, price_bad, dup = (k in kinds for k in ("qty_exceeded", "price_exceeded", "duplicate_invoice"))

    po_html = (
        f'<div class="doc"><h4>Purchase order</h4><p class="id">{esc(po["po_id"])}</p>'
        + cell("Ordered", po["qty_ordered"])
        + cell("Unit price", money(po["unit_price"]), price_bad)
        + cell("Date", po["po_date"])
        + "</div>"
        if po
        else missing_doc("Purchase order", f"{esc(inv['po_id'])} is not in the system")
    )
    gr_html = (
        f'<div class="doc"><h4>Goods receipt</h4><p class="id">{esc(gr["gr_id"])}</p>'
        + cell("Received", gr["qty_received"], qty_bad)
        + cell("Unit price", None)
        + cell("Date", gr["gr_date"])
        + "</div>"
        if gr
        else missing_doc("Goods receipt", "Nothing recorded for this order")
    )
    inv_html = (
        f'<div class="doc"><h4>Invoice</h4><p class="id{" is-flagged" if dup else ""}">{esc(inv["inv_id"])}</p>'
        + cell("Billed", inv["qty_billed"], qty_bad)
        + cell("Unit price", money(inv["unit_price"]), price_bad)
        + cell("Date", inv["inv_date"])
        + "</div>"
    )

    def wires(left_ok: bool, qty: str, price: str) -> str:
        if not left_ok:
            return f'<div class="wires">{wire("cut")}</div>'
        return f'<div class="wires">{wire(qty)}{wire(price)}</div>'

    price_state = "bad" if price_bad else "ok"
    left = wires(bool(po and gr), "ok", price_state)
    right = wires(bool(gr), "bad" if qty_bad else "ok", price_state)
    blocked = res["status"] == "blocked"
    return f"""
<div class="case" id="case-{esc(inv_id)}" role="tabpanel" aria-labelledby="tab-{esc(inv_id)}"{"" if index == 0 else " hidden"}>
  <p class="case-item"><strong>{esc(inv["item"])}</strong> from {esc(inv["supplier"])}</p>
  <div class="docs">{po_html}{left}{gr_html}{right}{inv_html}</div>
  <div class="verdict is-{"bad" if blocked else "ok"}">
    <span class="verdict-tag">{"Blocked" if blocked else "Matched"}</span>
    <span class="verdict-text">{esc(explain(res))}</span>
    <span class="verdict-sum">{money(res["total_amount"])}</span>
  </div>
</div>"""


def render_cases() -> str:
    tabs = "".join(
        f'<button type="button" role="tab" id="tab-{i}" aria-controls="case-{i}" '
        f'aria-selected="{"true" if n == 0 else "false"}"{"" if n == 0 else " tabindex=-1"}>{label}</button>'
        for n, (i, label) in enumerate(CASES)
    )
    panels = "".join(render_case(i, n) for n, (i, _) in enumerate(CASES))
    return f'<div class="case-tabs" role="tablist" aria-label="Example invoices">{tabs}</div>{panels}'


def check_dataset() -> None:
    """Print the counts quoted in the page text, so they can be compared with it."""
    invoices = json.loads(list_invoices())["invoices"]
    status = Counter(i["status"] for i in invoices)
    kinds = Counter()
    for i in invoices:
        found = {d["type"] for d in json.loads(match_invoice(i["inv_id"]))["discrepancies"]}
        kinds["missing_po" if "missing_po" in found else next(iter(found), "matched")] += 1
    print(f"Dataset: {len(invoices)} invoices, {dict(status)}, by kind {dict(kinds)}")


# ── Model comparison ──────────────────────────────────────────
def render_results() -> str:
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    models = [s for s in data["summary"].values() if s["R"]]
    fewest_calls = min(s["avg_M"] for s in models)
    for s in models:
        s["short"] = s["model"].split("/")[-1]
        s["score"] = (
            sum(WEIGHTS[c] * s["by_category"][c]["accuracy"] for c in CATEGORY_NAMES)
            + WEIGHTS["calls"] * fewest_calls / s["avg_M"]
        )
    chosen = max(models, key=lambda s: s["score"])
    models.sort(key=lambda s: s is not chosen)

    rows = []
    for s in models:
        lo, hi = s["wilson_95"]
        tag = '<span class="picked">Selected</span>' if s is chosen else ""
        rows.append(
            f'<div class="ci-name">{esc(s["short"])}{tag}</div>'
            f'<div class="ci-plot"><div class="ci-bar" style="left:{lo * 100:.2f}%;width:{(hi - lo) * 100:.2f}%"></div>'
            f'<div class="ci-dot" style="left:{s["accuracy"] * 100:.2f}%"></div>'
            f'<span class="ci-end is-lo" style="left:{lo * 100:.2f}%">{percent(lo)}</span>'
            f'<span class="ci-end is-hi" style="left:{hi * 100:.2f}%">{percent(hi)}</span></div>'
            f'<div class="ci-value"><strong>{s["c"]}/{s["R"]}</strong> {percent(s["accuracy"])}</div>'
        )
    summary = "; ".join(
        f'{s["short"]}: {s["c"]} of {s["R"]}, 95% interval {percent(s["wilson_95"][0])} to {percent(s["wilson_95"][1])}'
        for s in models
    )
    ticks = "".join(f'<span style="left:{t}%">{t}%</span>' for t in (0, 25, 50, 75, 100))
    chart = (
        f'<div class="ci" role="img" aria-label="{esc(summary)}">{"".join(rows)}'
        f'<div class="ci-axis">{ticks}</div></div>'
    )

    head = "".join(f"<th>{n}</th>" for n in CATEGORY_NAMES.values())
    body = "".join(
        f'<tr><th scope="row">{esc(s["short"])}</th><td>{s["c"]}/{s["R"]}</td>'
        f'<td>{percent(s["wilson_95"][0])} to {percent(s["wilson_95"][1])}</td>'
        + "".join(f'<td>{s["by_category"][c]["c"]}/{s["by_category"][c]["R"]}</td>' for c in CATEGORY_NAMES)
        + f'<td>{s["avg_M"]:.2f}</td><td>{s["score"]:.3f}</td></tr>'
        for s in models
    )
    table = (
        '<div class="table-scroll"><table class="data"><thead><tr><th>Model</th><th>Passed</th>'
        f"<th>Wilson 95%</th>{head}<th>Calls per question</th><th>Weighted score</th></tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )

    others = [s for s in models if s is not chosen]
    overlap = all(
        s["wilson_95"][0] <= chosen["wilson_95"][1] and chosen["wilson_95"][0] <= s["wilson_95"][1] for s in others
    )
    rest = " and ".join(f'{s["score"]:.3f} for {esc(s["short"])}' for s in others)
    if overlap:
        reason = (
            f"The intervals overlap, so {chosen['R']} questions are not enough to say which model is better. "
            "The choice rests on the weighted table in the report"
        )
    else:
        reason = "The intervals do not overlap, so the difference between the models is clear. The weighted table in the report agrees"
    verdict = (
        f"<p><strong>We selected {esc(chosen['short'])}.</strong> {reason}, "
        f"where it scored {chosen['score']:.3f} against {rest}. "
        f"Weights: regular questions {WEIGHTS['regular']}, edge cases {WEIGHTS['edge_case']}, "
        f"questions with no answer {WEIGHTS['unanswerable']}, calls per question {WEIGHTS['calls']}.</p>"
    )
    if chosen["c"] == chosen["R"]:
        verdict += (
            f"<p>A perfect run does not mean the agent never fails: {chosen['c']} out of {chosen['R']} "
            f"still fits a true pass rate as low as {percent(chosen['wilson_95'][0])}.</p>"
        )
    date = data["updated_at"][:10]
    note = f'<p class="note">Measured {date} on the Groq API, {chosen["R"]} questions per model, same prompt and tools.</p>'
    return chart + verdict + table + note


def replace_block(page: str, name: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- {name}:START[^>]*-->).*?(<!-- {name}:END -->)", re.S)
    page, count = pattern.subn(lambda m: f"{m.group(1)}\n{content.strip()}\n{m.group(2)}", page)
    if count != 1:
        raise SystemExit(f"Expected one {name} block in {PAGE}, found {count}")
    return page


def main() -> None:
    page = PAGE.read_text(encoding="utf-8")
    page = replace_block(page, "CASES", render_cases())
    page = replace_block(page, "RESULTS", render_results())
    PAGE.write_text(page, encoding="utf-8")
    check_dataset()
    print(f"Updated {PAGE.relative_to(ROOT)}")


if __name__ == "__main__":
    os.chdir(ROOT)  # src.tools reads data/ relative to the working directory
    main()
