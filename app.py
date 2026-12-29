import html as _html
import json
import os

import pandas as pd
import streamlit as st

from src.agent import MODELS, run_agent
from src.tools import (
    DECISIONS_FILE,
    list_invoices,
    match_invoice,
    record_decision,
)

st.set_page_config(
    page_title="Invoice Match | 3-Way Match Workbench",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  Design system (LTR English)
# ─────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --ink: #14171f;
    --ink-2: #4a5160;
    --ink-3: #7b8394;
    --paper: #f5f6f8;
    --card: #ffffff;
    --line: #e3e6ec;
    --ok: #0b7a55;      --ok-bg: #e6f4ee;     --ok-line: #b7dccb;
    --bad: #c2321f;     --bad-bg: #fbece9;    --bad-line: #efc0b8;
    --warn: #a8650a;    --warn-bg: #fbf1de;   --warn-line: #ecd29c;
    --accent: #2b44d6;  --accent-bg: #eaedfc;
    --radius: 10px;
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
    font-family: 'Inter', 'Segoe UI', Arial, sans-serif !important;
}
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stMainBlockContainer"] {
    direction: ltr;
    max-width: 1320px;
    padding: 3.75rem 2.2rem 3.5rem;
}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li { text-align: left; }
/* Opaque, so scrolled content passes under Streamlit's toolbar and not through it */
header[data-testid="stHeader"] { background: var(--paper); }
#MainMenu, footer { visibility: hidden; }

.num, .mono-val { font-variant-numeric: tabular-nums; }

/* ── Title bar ── */
.titlebar { display:grid; grid-template-columns:1fr auto 1fr; align-items:end; gap:16px; margin-bottom:1.2rem; }
.titlebar > div:first-child { grid-column:2; }
.titlebar h1 { text-align:center; font-size:2.6rem !important; line-height:1.15 !important; font-weight:700 !important; margin:0 !important; padding:0 !important; color:var(--ink) !important; letter-spacing:-0.01em; }
.titlebar h1 [data-testid="stHeaderActionElements"] { display:none; }  /* its hidden link icon moves the title off center */
.titlebar p { text-align:center; margin:0.4rem 0 0 0; color:var(--ink-2); font-size:1rem; }
.titlebar .stamp { justify-self:end; display:flex; align-items:center; gap:8px; font-size:0.82rem; color:var(--ink-2); background:var(--card); border:1px solid var(--line); border-radius:999px; padding:0.35rem 0.8rem; white-space:nowrap; }
.dot { width:8px; height:8px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 3px var(--ok-bg); }

/* ── Summary strip ── */
.strip { display:grid; grid-template-columns:1.1fr 1fr 1fr 1.2fr; background:var(--card); border:1px solid var(--line); border-radius:var(--radius); overflow:hidden; direction:ltr; }
.cell { padding:1.05rem 1.3rem; border-inline-start:1px solid var(--line); text-align:left; }
.cell:first-child { border-inline-start:none; }
.cell .lbl { font-size:0.84rem; color:var(--ink-2); font-weight:500; }
.cell .val { font-size:1.8rem; font-weight:700; line-height:1.15; margin-top:0.25rem; color:var(--ink); }
.cell .sub { font-size:0.8rem; color:var(--ink-3); margin-top:0.2rem; }
.cell.ok .val { color:var(--ok); }
.cell.bad .val { color:var(--bad); }
.ratio { height:8px; background:var(--bad-bg); border-radius:99px; overflow:hidden; margin-top:0.7rem; display:flex; direction:ltr; }
.ratio > span { display:block; height:100%; background:var(--ok); }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap:4px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height:44px; padding:0 1.1rem; color:var(--ink-2); font-weight:500; border-radius:8px 8px 0 0; }
.stTabs [aria-selected="true"] { color:var(--accent) !important; font-weight:600; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--accent) !important; height:3px; }
.stTabs [data-baseweb="tab-border"] { display:none; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--card);
    border-inline-end: 1px solid var(--line);
}
section[data-testid="stSidebar"] > div:first-child,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    direction: ltr;
    text-align: left;
}
section[data-testid="stSidebar"] h2 {
    font-size: 1.05rem !important;
    font-weight: 700;
    padding: 0;
}
/* One block in the middle of the sidebar's height. In a window too short for it, the auto margins become 0,
   so it starts at the top, below the collapse button, and scrolls */
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] { display: flex; flex-direction: column; scrollbar-gutter: auto; }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { position: absolute; top: 0; left: 1.25rem; right: 1.25rem; height: 3rem; margin: 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { flex: none; margin: auto 0; padding-top: 3rem; padding-bottom: 3rem; }
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
section[data-testid="stSidebar"] hr { margin: 0.25rem 0; }
.side-note {
    font-size: 0.82rem;
    color: var(--ink-3);
    margin: -0.3rem 0 0.8rem 0;
}
div[data-baseweb="input"] input, div[data-baseweb="select"] > div {
    border-radius: 8px !important;
}

/* ── Buttons ── */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    border-radius:8px; font-weight:600; border:1px solid var(--line); transition:border-color .15s, background .15s;
}
/* Example questions and decision buttons: small enough to show their whole name */
:is([class*="st-key-quick_"], [class*="st-key-msg"], [class*="st-key-doc_"]) button { padding: 0.25rem 0.4rem; }
:is([class*="st-key-quick_"], [class*="st-key-msg"], [class*="st-key-doc_"]) button p { font-size: 0.82rem; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--accent); color:var(--accent); }
.stFormSubmitButton > button[kind="primary"], .stButton > button[kind="primary"] { background:var(--accent); border-color:var(--accent); color:#fff; }
.stFormSubmitButton > button[kind="primary"]:hover { background:#2238b8; color:#fff; }
:focus-visible { outline:2px solid var(--accent) !important; outline-offset:2px; }

/* Shortcuts beside the chat: a light tint and a little depth, so they read as buttons */
[class*="st-key-quick_"] { --text:var(--accent); --tint:var(--accent-bg); --tint-2:#dde3fb; --edge:#c8d0f6; --edge-2:var(--accent); --glow:43,68,214; }
.st-key-ag_new_chat { --text:#6b5310; --tint:#fdf3cf; --tint-2:#fae9ae; --edge:#ebdb9f; --edge-2:#c9a83a; --glow:150,115,20; }
:is([class*="st-key-quick_"], .st-key-ag_new_chat) button {
    color:var(--text); background:linear-gradient(#ffffff, var(--tint)); border-color:var(--edge);
    box-shadow:0 1px 0 var(--edge), 0 2px 4px rgba(var(--glow),0.10); transition:all .15s ease;
}
:is([class*="st-key-quick_"], .st-key-ag_new_chat) button:hover {
    color:var(--text); background:linear-gradient(#ffffff, var(--tint-2)); border-color:var(--edge-2);
    box-shadow:0 1px 0 var(--edge), 0 4px 10px rgba(var(--glow),0.18); transform:translateY(-1px);
}
:is([class*="st-key-quick_"], .st-key-ag_new_chat) button:active {
    color:var(--text); background:var(--tint-2); box-shadow:inset 0 1px 3px rgba(var(--glow),0.25); transform:translateY(1px);
}

/* ── Verdict banner ── */
.verdict { display:flex; align-items:center; gap:16px; padding:1rem 1.3rem; border-radius:var(--radius); border:1px solid; margin:0.4rem 0 1.2rem 0; direction:ltr; }
.verdict.ok  { background:var(--ok-bg);  border-color:var(--ok-line); }
.verdict.bad { background:var(--bad-bg); border-color:var(--bad-line); }
.verdict .ico { width:44px; height:44px; flex:none; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.35rem; font-weight:700; color:#fff; }
.verdict.ok .ico { background:var(--ok); }
.verdict.bad .ico { background:var(--bad); }
.verdict .ttl { font-size:1.12rem; font-weight:700; text-align:left; }
.verdict.ok .ttl { color:var(--ok); }
.verdict.bad .ttl { color:var(--bad); }
.verdict .meta { font-size:0.9rem; color:var(--ink-2); margin-top:0.1rem; text-align:left; }
.verdict .amount { margin-inline-start:auto; text-align:right; font-size:1.5rem; font-weight:700; color:var(--ink); }

/* ── The trace: PO → GR → Invoice ── */
.trace { display:flex; align-items:center; direction:ltr; background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:1.3rem 1.6rem; margin-bottom:1.1rem; }
.node { display:flex; flex-direction:column; align-items:center; gap:0.45rem; min-width:128px; }
.node .disc { width:46px; height:46px; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.2rem; font-weight:700; border:2px solid; background:var(--card); }
.node .nm { font-weight:600; font-size:0.95rem; }
.node .st { font-size:0.8rem; font-weight:500; }
.node.ok .disc   { border-color:var(--ok);   color:var(--ok);   background:var(--ok-bg); }
.node.ok .st     { color:var(--ok); }
.node.bad .disc  { border-color:var(--bad);  color:var(--bad);  background:var(--bad-bg); }
.node.bad .st    { color:var(--bad); }
.node.warn .disc { border-color:var(--warn); color:var(--warn); background:var(--warn-bg); }
.node.warn .st   { color:var(--warn); }
.link { flex:1; height:0; border-top:2px solid var(--ok); margin:0 0.4rem 1.6rem 0.4rem; position:relative; }
.link.bad  { border-top:2px dashed var(--bad); }
.link.warn { border-top:2px dashed var(--warn); }

/* ── Discrepancies ── */
.sec-title { font-size:1.05rem; font-weight:700; margin:1.3rem 0 0.6rem 0; color:var(--ink); text-align:left; }
/* Both headings are as tall as the New Chat button, so they sit on one line, close above the table and the chat */
.st-key-table_head, .st-key-chat_head { margin:1rem 0 -0.5rem; }
.st-key-ag_new_chat button { height:2rem; min-height:2rem; }
.st-key-ag_new_chat button p { font-size:0.85rem; }
.sec-title.first { margin:0; line-height:2rem; }
[data-testid="stMarkdownContainer"]:has(> .sec-title.first) { margin-bottom:0; }
.disc-card { display:flex; gap:14px; align-items:flex-start; direction:ltr; background:var(--card); border:1px solid var(--line); border-inline-start:4px solid var(--bad); border-radius:var(--radius); padding:0.85rem 1.1rem; margin-bottom:0.6rem; text-align:left; }
.disc-card .di { font-size:1.2rem; line-height:1.4; }
.disc-card .dt { font-weight:700; font-size:0.98rem; }
.disc-card .dd { color:var(--ink-2); font-size:0.9rem; margin-top:0.15rem; }
.cmp { display:flex; gap:10px; margin-top:0.55rem; flex-wrap:wrap; }
.chip { display:inline-flex; gap:6px; align-items:center; padding:0.18rem 0.6rem; border-radius:6px; font-size:0.84rem; font-weight:600; }
.chip.exp { background:var(--ok-bg); color:var(--ok); }
.chip.act { background:var(--bad-bg); color:var(--bad); }
.chip small { font-weight:500; opacity:.8; }

/* ── Document panels ── */
.doc { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:0.2rem 1.15rem 0.7rem 1.15rem; height:100%; direction:ltr; }
.doc-h { display:flex; justify-content:space-between; align-items:center; padding:0.9rem 0 0.7rem 0; border-bottom:1px solid var(--line); margin-bottom:0.3rem; font-weight:700; font-size:1.02rem; }
.pill { display:inline-block; padding:0.14rem 0.65rem; border-radius:999px; font-size:0.78rem; font-weight:600; border:1px solid; }
.pill.ok   { background:var(--ok-bg);   color:var(--ok);   border-color:var(--ok-line); }
.pill.bad  { background:var(--bad-bg);  color:var(--bad);  border-color:var(--bad-line); }
.pill.warn { background:var(--warn-bg); color:var(--warn); border-color:var(--warn-line); }
.kv { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:0.45rem 0.5rem; margin:0 -0.5rem; border-radius:6px; font-size:0.91rem; }
.kv + .kv { border-top:1px solid #f0f2f5; }
.kv .k { color:var(--ink-3); text-align:left; }
.kv .v { color:var(--ink); font-weight:600; text-align:right; }
.kv.flag { background:var(--bad-bg); border-top-color:transparent; }
.kv.flag .v { color:var(--bad); }
.kv.flag .k { color:var(--bad); }
.empty { text-align:center; color:var(--bad); font-weight:600; padding:2.2rem 0.5rem; }
.empty span { display:block; font-size:1.8rem; margin-bottom:0.4rem; opacity:.7; }

/* ── Decision log ── */
.tally { display:flex; gap:10px; margin-bottom:0.9rem; flex-wrap:wrap; direction:ltr; }
.tally .pill { font-size:0.86rem; padding:0.25rem 0.8rem; }

/* ── Agent box ── */
.agent-meta { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:0.6rem; direction:ltr; }
.agent-chip { background:var(--accent-bg); color:var(--accent); font-size:0.78rem; font-weight:600; padding:0.18rem 0.65rem; border-radius:999px; }

/* One thin line, the same as around the chat, so the two blocks look level */
div[data-testid="stDataFrame"] { border:1px solid rgba(47,45,43,0.2); border-radius:var(--radius); overflow:hidden; }
[data-testid="stDataFrameResizable"] { border:none !important; }
div[data-testid="stForm"] { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); }

@media (max-width: 1220px) {
    .titlebar { grid-template-columns:1fr; }
    .titlebar > div:first-child { grid-column:1; }
    .titlebar .stamp { justify-self:center; }
}
@media (max-width: 900px) {
    .strip { grid-template-columns:1fr 1fr; }
    .cell { border-inline-start:none; border-top:1px solid var(--line); }
    .trace { padding:1rem; }
    .node { min-width:84px; }
    .titlebar h1 { font-size:2rem !important; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  Labels
# ─────────────────────────────────────────────────────────────
FIELD_LABELS = {
    "inv_id": "Invoice ID",
    "po_id": "Purchase Order ID (PO)",
    "gr_id": "Goods Receipt ID (GR)",
    "supplier": "Supplier",
    "item": "Item",
    "qty_billed": "Quantity Billed",
    "qty_ordered": "Quantity Ordered",
    "qty_received": "Quantity Received",
    "unit_price": "Unit Price",
    "inv_date": "Invoice Date",
    "po_date": "PO Date",
    "gr_date": "GR Date",
}

DISCREPANCY_LABELS = {
    "missing_po": "Missing Purchase Order (PO)",
    "missing_gr": "Missing Goods Receipt (GR)",
    "duplicate_invoice": "Duplicate Invoice",
    "qty_exceeded": "Quantity Exceeds GR",
    "price_exceeded": "Price Exceeds PO (>2%)",
}

DISCREPANCY_ICONS = {
    "missing_po": "📄",
    "missing_gr": "📦",
    "duplicate_invoice": "🧾",
    "qty_exceeded": "⚖️",
    "price_exceeded": "💱",
}

FLAGGED_FIELDS = {
    "qty_exceeded": {"invoice": {"qty_billed"}, "goods_receipt": {"qty_received"}},
    "price_exceeded": {"invoice": {"unit_price"}, "purchase_order": {"unit_price"}},
    "duplicate_invoice": {"invoice": {"inv_id"}},
}

DECISION_VIEW = {
    "approve": ("Approved", "ok"),
    "hold": ("On Hold", "warn"),
    "reject": ("Rejected", "bad"),
}

PRICE_FIELDS = {"unit_price"}

SHORT_REASONS = {
    "missing_po": "No PO",
    "missing_gr": "No goods receipt",
    "duplicate_invoice": "Duplicate",
    "qty_exceeded": "Quantity",
    "price_exceeded": "Price",
}

STATUS_STYLE = {
    "Matched": "background-color:#e6f4ee; color:#0b7a55; font-weight:600",
    "Blocked": "background-color:#fbece9; color:#c2321f; font-weight:600",
}

RESULT_COLUMNS = {
    "inv_id": "Invoice",
    "supplier": "Supplier",
    "total_amount": st.column_config.NumberColumn("Total", format="₪%.2f"),
    "inv_date": "Date",
    "status": "Status",
    "invoice_status": "Status",
    "discrepancies": "Reason",
    "decision": "Decision",
}

QUICK_PROMPTS = [
    ("Check a blocked invoice", "Check INV-1004 and recommend a decision."),
    ("Blocked invoices from Delta", "Which invoices from supplier Delta are blocked, and why?"),
    ("Approve a matched invoice", "Check INV-1001. If it is matched, prepare its approval."),
    ("A question without an answer", "Why did the supplier of INV-1022 raise its price?"),
]


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────
def esc(v) -> str:
    return _html.escape(str(v))


def render(markup: str) -> None:
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def short_reasons(types: list[str]) -> str:
    return ", ".join(SHORT_REASONS.get(t, t) for t in types)


def fmt_value(key: str, v) -> str:
    if key in PRICE_FIELDS:
        try:
            return f"₪{float(v):,.2f}"
        except (TypeError, ValueError):
            return esc(v)
    return esc(v)


def render_title() -> None:
    render(
        """
        <div class="titlebar">
            <div>
                <h1>Invoice Match · 3-Way Match</h1>
                <p>An AI agent that checks supplier invoices against orders and receipts.</p>
            </div>
            <div class="stamp"><span class="dot"></span>Verification Active</div>
        </div>
        """
    )


def render_summary(total, matched, blocked, total_val, blocked_val, rate) -> None:
    ok_w = rate if total else 0
    render(
        f"""
        <div class="strip">
            <div class="cell">
                <div class="lbl">Invoices in View</div>
                <div class="val num">{total:,}</div>
                <div class="ratio"><span style="width:{ok_w:.1f}%"></span></div>
                <div class="sub">{rate:.1f}% matched</div>
            </div>
            <div class="cell ok">
                <div class="lbl">Matched</div>
                <div class="val num">{matched:,}</div>
                <div class="sub">Ready for payment</div>
            </div>
            <div class="cell bad">
                <div class="lbl">Blocked</div>
                <div class="val num">{blocked:,}</div>
                <div class="sub">Needs review: <span class="num">₪{blocked_val:,.0f}</span></div>
            </div>
            <div class="cell">
                <div class="lbl">Total Invoice Value</div>
                <div class="val num">₪{total_val:,.2f}</div>
                <div class="sub">Total billed in view</div>
            </div>
        </div>
        """
    )


def render_verdict(res: dict) -> None:
    amount = f"₪{float(res['total_amount']):,.2f}"
    if res["status"] == "matched":
        render(
            f"""
            <div class="verdict ok">
                <div class="ico">✓</div>
                <div>
                    <div class="ttl">Invoice passed all 3-Way Match checks</div>
                    <div class="meta"><span class="num">{esc(res['inv_id'])}</span> · {esc(res['supplier'])}</div>
                </div>
                <div class="amount num">{amount}</div>
            </div>
            """
        )
    else:
        n = len(res["discrepancies"])
        render(
            f"""
            <div class="verdict bad">
                <div class="ico">!</div>
                <div>
                    <div class="ttl">Invoice is blocked for payment ({n} discrepanc{"y" if n == 1 else "ies"} found)</div>
                    <div class="meta"><span class="num">{esc(res['inv_id'])}</span> · {esc(res['supplier'])}</div>
                </div>
                <div class="amount num">{amount}</div>
            </div>
            """
        )


def render_trace(docs: dict, discrepancies: list) -> None:
    types = {d["type"] for d in discrepancies}
    po_state = "bad" if docs["purchase_order"] is None else ("warn" if "price_exceeded" in types else "ok")
    gr_state = "bad" if docs["goods_receipt"] is None else ("warn" if "qty_exceeded" in types else "ok")
    inv_state = "warn" if "duplicate_invoice" in types else "ok"

    icon = {"ok": "✓", "bad": "✕", "warn": "!"}
    text = {
        "po": {"ok": "Valid", "bad": "Missing", "warn": "Price Variance"},
        "gr": {"ok": "Valid", "bad": "Missing", "warn": "Qty Variance"},
        "inv": {"ok": "Valid", "bad": "Not Found", "warn": "Duplicate"},
    }
    rank = {"ok": 0, "warn": 1, "bad": 2}

    def link(a: str, b: str) -> str:
        worst = max((a, b), key=lambda s: rank[s])
        return f'<div class="link {"" if worst == "ok" else worst}"></div>'

    def node(kind: str, name: str, state: str) -> str:
        return (
            f'<div class="node {state}"><div class="disc">{icon[state]}</div>'
            f'<div class="nm">{name}</div><div class="st">{text[kind][state]}</div></div>'
        )

    render(
        f"""
        <div class="trace">
            {node("po", "Purchase Order", po_state)}
            {link(po_state, gr_state)}
            {node("gr", "Goods Receipt", gr_state)}
            {link(gr_state, inv_state)}
            {node("inv", "Invoice", inv_state)}
        </div>
        """
    )


def render_discrepancy(d: dict) -> None:
    title = DISCREPANCY_LABELS.get(d["type"], d["type"])
    icon = DISCREPANCY_ICONS.get(d["type"], "⚠️")
    render(
        f"""
        <div class="disc-card">
            <div class="di">{icon}</div>
            <div style="flex:1">
                <div class="dt">{esc(title)}</div>
                <div class="dd">{esc(d['description'])}</div>
                <div class="cmp">
                    <span class="chip exp"><small>Expected</small><span class="mono-val">{esc(d['expected'])}</span></span>
                    <span class="chip act"><small>Actual</small><span class="mono-val">{esc(d['actual'])}</span></span>
                </div>
            </div>
        </div>
        """
    )


def render_doc_panel(title: str, doc: dict | None, doc_key: str, state: str,
                     badge_text: str, empty_text: str, flagged: set) -> None:
    head = f'<div class="doc-h"><span>{title}</span><span class="pill {state}">{badge_text}</span></div>'
    if not doc:
        render(f'<div class="doc">{head}<div class="empty"><span>∅</span>{esc(empty_text)}</div></div>')
        return

    rows = []
    for k, v in doc.items():
        cls = "kv flag" if k in flagged else "kv"
        rows.append(
            f'<div class="{cls}"><span class="k">{esc(FIELD_LABELS.get(k, k))}</span>'
            f'<span class="v">{fmt_value(k, v)}</span></div>'
        )
    render(f'<div class="doc">{head}{"".join(rows)}</div>')


def flagged_for(doc_key: str, discrepancies: list) -> set:
    out: set = set()
    for d in discrepancies:
        out |= FLAGGED_FIELDS.get(d["type"], {}).get(doc_key, set())
    return out


def reset_filters() -> None:
    st.session_state["f_status"] = "all"
    st.session_state["f_search"] = ""
    st.session_state["f_from"] = ""
    st.session_state["f_to"] = ""


def load_invoices(search: str, **filters) -> dict:
    """Filters the table. A search with a digit looks for an invoice number, any other text for a supplier."""
    if not any(c.isdigit() for c in search):
        return json.loads(list_invoices(supplier=search.strip() or None, **filters))
    data = json.loads(list_invoices(**filters))
    if "error" not in data:
        wanted = _id_key(search)
        data["invoices"] = [x for x in data["invoices"] if wanted in _id_key(x["inv_id"])]
    return data


def _id_key(text: str) -> str:
    """INV-1001, inv 1001 and INV1001 are the same number."""
    return "".join(c for c in text.lower() if c.isalnum())


def load_decisions() -> pd.DataFrame | None:
    return pd.read_csv(DECISIONS_FILE) if os.path.exists(DECISIONS_FILE) else None


def new_chat() -> None:
    st.session_state["agent_messages"] = []
    st.session_state["ag_input"] = ""


def on_row_select() -> None:
    """Selecting a table row fills the question and shows that invoice's documents."""
    rows = st.session_state["inv_table"]["selection"]["rows"]
    ids = st.session_state.get("table_ids", [])
    if rows and rows[0] < len(ids):
        st.session_state["focus_inv"] = ids[rows[0]]
        st.session_state["ag_input"] = f"Check {ids[rows[0]]} and recommend a decision."


# ─────────────────────────────────────────────────────────────
#  Decisions: the only place in the app that writes
# ─────────────────────────────────────────────────────────────
def save_decisions(items: list[dict], reason_key: str | None = None) -> None:
    """Button callback. Records each decision and leaves a note in the chat."""
    saved = []
    for item in items:
        reason = st.session_state.get(reason_key, "") if reason_key else item.get("reason", "")
        if item["decision"] == "approve" and item["invoice_status"] == "blocked" and not reason.strip():
            st.session_state["flash"] = ("Write a reason before approving a blocked invoice.", "⚠️")
            return
        out = json.loads(record_decision(item["inv_id"], item["decision"], reason))
        if not out.get("success"):
            st.session_state["flash"] = (out.get("error", "The decision was not saved."), "⚠️")
            return
        saved.append(f"{item['inv_id']}: {DECISION_VIEW[item['decision']][0]}")

    note = "Decision recorded by the user. " + ", ".join(saved)
    st.session_state["flash"] = (note, "✅")
    if st.session_state.get("agent_messages"):
        st.session_state["agent_messages"].append({"role": "assistant", "content": note, "is_note": True})


def decision_buttons(inv_id: str, status: str, key: str, suggested: str | None = None,
                     reason: str = "") -> None:
    """Approve / Hold / Reject for one invoice. Pressing a button calls record_decision."""
    main = suggested or ("approve" if status == "matched" else "hold")
    reason_key = f"{key}_reason"
    st.text_input("Reason", value=reason, key=reason_key, placeholder="Why this decision?")
    labels = {
        "approve": "✅ Approve" if status == "matched" else "✅ Approve anyway",
        "hold": "⏸️ Hold",
        "reject": "❌ Reject",
    }
    for col, (decision, label) in zip(st.columns([1.6, 1, 1]), labels.items()):
        col.button(
            label,
            key=f"{key}_{decision}",
            type="primary" if decision == main else "secondary",
            width="stretch",
            on_click=save_decisions,
            args=([{"inv_id": inv_id, "decision": decision, "invoice_status": status}], reason_key),
        )


def render_chat_decision(msg: dict, key: str) -> None:
    """Shows the decision buttons under the agent's recommendation."""
    proposals = {}
    for step in msg.get("tool_steps", []):
        if step["tool"] == "record_decision":
            for p in json.loads(step["output"]).get("proposals", []):
                proposals[p["inv_id"]] = p

    if len(proposals) > 1:
        items = list(proposals.values())
        st.markdown(f"**{len(items)} decisions are waiting for your confirmation**")
        st.dataframe(
            pd.DataFrame(items)[["inv_id", "decision", "invoice_status", "total_amount", "supplier"]],
            hide_index=True, width="stretch", column_config=RESULT_COLUMNS, key=f"{key}_bulk",
        )
        ok, cancel = st.columns(2)
        ok.button(f"✅ Confirm all {len(items)}", key=f"{key}_all", type="primary", width="stretch",
                  on_click=save_decisions, args=(items,))
        cancel.button("Dismiss", key=f"{key}_none", width="stretch",
                      on_click=msg.update, kwargs={"dismissed": True})
        return

    if proposals:
        p = next(iter(proposals.values()))
        st.markdown(f"**Waiting for your confirmation: {p['decision']} {p['inv_id']}**")
        decision_buttons(p["inv_id"], p["invoice_status"], key, p["decision"], p["reason"])
        return

    checked = checked_invoices(msg.get("tool_steps", []))
    if len(checked) == 1:
        inv_id, status = next(iter(checked.items()))
        st.markdown(f"**Your decision on {inv_id}**")
        decision_buttons(inv_id, status, key)


def checked_invoices(steps: list[dict]) -> dict[str, str]:
    """Invoices the agent ran match_invoice on, with their status."""
    out = {}
    for step in steps:
        if step["tool"] == "match_invoice":
            res = json.loads(step["output"])
            if "error" not in res:
                out[res["inv_id"]] = res["status"]
    return out


# ─────────────────────────────────────────────────────────────
#  Chat
# ─────────────────────────────────────────────────────────────
def ask_agent(prompt_text: str, model: dict) -> None:
    prompt_text = prompt_text.strip()
    if not prompt_text:
        return
    messages = st.session_state["agent_messages"]
    history = [{"role": m["role"], "content": m["content"]} for m in messages if not m.get("is_error")]
    messages.append({"role": "user", "content": prompt_text})

    with st.chat_message("user"):
        st.markdown(prompt_text)
    with st.spinner("The agent is checking the documents..."):
        try:
            result = run_agent(
                prompt=prompt_text,
                provider_name=model["provider"],
                model_id=model["model"],
                chat_history=history[-8:],
            )
        except Exception as e:
            messages.append({"role": "assistant", "content": f"⚠️ {e}", "is_error": True})
            return

    messages.append({
        "role": "assistant",
        "content": result["answer"],
        "model_label": model["label"],
        "tool_steps": result["tool_steps"],
    })
    checked = checked_invoices(result["tool_steps"])
    if len(checked) == 1:
        st.session_state["focus_inv"] = next(iter(checked))


def render_answer_table(steps: list[dict], key: str) -> None:
    """When the agent listed invoices, show the full result as a table and not only as text."""
    calls = [s for s in steps if s["tool"] == "list_invoices"]
    if not calls:
        return
    try:
        data = json.loads(list_invoices(**json.loads(calls[-1]["arguments"] or "{}")))
    except (TypeError, ValueError):
        return
    if data.get("invoices"):
        df = pd.DataFrame(data["invoices"])
        df["discrepancies"] = df["discrepancies"].map(short_reasons)
        st.dataframe(
            df[["inv_id", "status", "discrepancies", "total_amount", "supplier", "inv_date"]],
            hide_index=True, width="stretch", height=min(38 + 35 * len(df), 248),
            column_config=RESULT_COLUMNS, key=f"{key}_table",
        )


def render_message(msg: dict, idx: int, is_last: bool) -> None:
    with st.chat_message(msg["role"]):
        steps = msg.get("tool_steps") or []
        if msg.get("model_label"):
            tools_used = ", ".join(dict.fromkeys(s["tool"] for s in steps)) or "none"
            render(
                f"""
                <div class="agent-meta">
                    <span class="agent-chip">Model: {esc(msg['model_label'])}</span>
                    <span class="agent-chip">Tools: {esc(tools_used)}</span>
                </div>
                """
            )
        st.markdown(msg["content"].replace("$", r"\$"))  # keep "$" from starting a formula
        render_answer_table(steps, f"msg{idx}")
        if steps:
            with st.expander(f"Agent steps ({len(steps)})"):
                for n, s in enumerate(steps, 1):
                    st.markdown(f"**{n}. `{s['tool']}`** called with")
                    st.code(s.get("arguments") or "{}", language="json")
                    st.markdown("returned")
                    st.code(json.dumps(json.loads(s["output"]), ensure_ascii=False, indent=2),
                            language="json", height=220)
        if is_last and not msg.get("dismissed"):
            render_chat_decision(msg, f"msg{idx}")


# ─────────────────────────────────────────────────────────────
#  Page
# ─────────────────────────────────────────────────────────────
st.session_state.setdefault("agent_messages", [])

if "flash" in st.session_state:
    flash_text, flash_icon = st.session_state.pop("flash")
    st.toast(flash_text, icon=flash_icon)

render_title()

with st.sidebar:
    st.markdown("## Agent Model")
    model = st.selectbox(
        "Model", options=MODELS, format_func=lambda m: f"{m['label']} · {m['provider']}",
        key="ag_model", label_visibility="collapsed",
        help="Both models were compared on the same 30 questions. See eval/results.json.",
    )
    st.divider()
    st.markdown("## Filters")
    search_q = st.text_input("Invoice or supplier", key="f_search", placeholder="e.g., INV-1001 or Delta")
    status_choice = st.selectbox(
        "Match Status",
        options=["all", "matched", "blocked"],
        key="f_status",
        format_func=lambda s: {
            "all": "All invoices",
            "matched": "Matched only",
            "blocked": "Blocked only",
        }[s],
    )
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        from_d = st.text_input("From Date", key="f_from", placeholder="YYYY-MM-DD")
    with col_d2:
        to_d = st.text_input("To Date", key="f_to", placeholder="YYYY-MM-DD")
    st.button("Reset Filters", width="stretch", on_click=reset_filters)

list_data = load_invoices(
    search_q,
    from_date=from_d.strip() or None,
    to_date=to_d.strip() or None,
    status=None if status_choice == "all" else status_choice,
)
if "error" in list_data:
    st.error(f"Error loading invoices: {list_data['error']}")
    st.stop()

invoices = list_data["invoices"]
decisions = load_decisions()
last_decision = {} if decisions is None else dict(zip(decisions["inv_id"], decisions["decision"]))

total_inv = len(invoices)
matched_inv = sum(1 for x in invoices if x["status"] == "matched")
total_val = sum(float(x["total_amount"]) for x in invoices)
blocked_val = sum(float(x["total_amount"]) for x in invoices if x["status"] == "blocked")
render_summary(total_inv, matched_inv, total_inv - matched_inv, total_val, blocked_val,
               (matched_inv / total_inv * 100) if total_inv else 0.0)
st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

tab_work, tab_audit = st.tabs(["Invoices & Agent", "Recorded Decisions"])

with tab_work:
    col_table, col_chat = st.columns([1.08, 1], gap="medium")

    # ── Invoice table ──
    with col_table:
        with st.container(key="table_head"):
            st.markdown('<div class="sec-title first">Invoices</div>', unsafe_allow_html=True)
        if not invoices:
            hint = list_data.get("supplier_not_found", {}).get("did_you_mean")
            st.info(f"Did you mean {', '.join(hint)}?" if hint else
                    "No invoices match these filters. Check the search text or reset the filters.")
        else:
            st.session_state["table_ids"] = [x["inv_id"] for x in invoices]
            df = pd.DataFrame({
                "Invoice": [x["inv_id"] for x in invoices],
                "Status": [x["status"].capitalize() for x in invoices],
                "Supplier": [x["supplier"] for x in invoices],
                "Total": [x["total_amount"] for x in invoices],
                "Reason": [short_reasons(x["discrepancies"]) for x in invoices],
                "Decision": [DECISION_VIEW[last_decision[x["inv_id"]]][0] if x["inv_id"] in last_decision
                             else "Waiting" for x in invoices],
                "Date": [x["inv_date"] for x in invoices],
            })
            st.dataframe(
                df.style.map(lambda v: STATUS_STYLE[v], subset=["Status"]),
                width="stretch", hide_index=True, height=min(52 + 35 * len(df), 558), key="inv_table",
                on_select=on_row_select, selection_mode="single-row",
                column_config={
                    "Invoice": st.column_config.TextColumn(width=78),
                    "Status": st.column_config.TextColumn(width=72),
                    "Supplier": st.column_config.TextColumn(width=128),
                    "Total": st.column_config.NumberColumn(format="₪%.2f", width=88),
                    "Reason": st.column_config.TextColumn(width=112),
                },
            )
            st.caption("Select a row to fill the question and see its documents below.")

    # ── Agent chat ──
    with col_chat:
        with st.container(key="chat_head"):
            head, reset = st.columns([2.4, 1], vertical_alignment="center")
        head.markdown('<div class="sec-title first">Ask the agent</div>', unsafe_allow_html=True)
        reset.button("New Chat", width="stretch", key="ag_new_chat", on_click=new_chat)

        chat_box = st.container(height=486, border=True)
        typed = st.chat_input("Ask about invoices, orders or discrepancies...", key="ag_input")

        clicked = None
        for row_start in (0, 2):
            for col, (label, text) in zip(st.columns(2), QUICK_PROMPTS[row_start:row_start + 2]):
                if col.button(label, width="stretch", key=f"quick_{label}"):
                    clicked = text

        with chat_box:
            history = st.session_state["agent_messages"]
            if not history and not (clicked or typed):
                st.info("Ask a question, pick an example, or select an invoice in the table. "
                        "The agent recommends; a decision is saved only when you press a button.")
            asking = bool(clicked or typed)
            for i, m in enumerate(history):
                render_message(m, i, is_last=(i == len(history) - 1) and not asking)
            if asking:
                ask_agent(clicked or typed, model)
                st.rerun()

    # ── Documents of the invoice in focus ──
    focus = st.session_state.get("focus_inv") or next(
        (x["inv_id"] for x in invoices if x["status"] == "blocked"), None)
    if focus:
        res = json.loads(match_invoice(focus))
        docs, found = res["documents"], res["discrepancies"]
        st.markdown(f'<div class="sec-title">Documents for {esc(focus)}</div>', unsafe_allow_html=True)
        render_verdict(res)
        render_trace(docs, found)
        for d in found:
            render_discrepancy(d)

        panels = [
            ("📄 Purchase Order", "purchase_order", "No purchase order exists for this invoice."),
            ("📦 Goods Receipt", "goods_receipt", "No goods receipt was recorded for this order."),
            ("🧾 Invoice", "invoice", "Invoice not found."),
        ]
        for col, (title, doc_key, empty_text) in zip(st.columns(3), panels):
            with col:
                exists = docs[doc_key] is not None
                render_doc_panel(title, docs[doc_key], doc_key, "ok" if exists else "bad",
                                 "Found" if exists else "Missing", empty_text, flagged_for(doc_key, found))

        st.markdown(f'<div class="sec-title">Record a decision on {esc(focus)}</div>', unsafe_allow_html=True)
        decision_buttons(focus, res["status"], f"doc_{focus}")

# ── Recorded decisions ──
with tab_audit:
    if decisions is None:
        st.info("No decisions were recorded yet. Press Approve, Hold or Reject on an invoice to record one.")
    else:
        counts = decisions["decision"].value_counts()
        pills = "".join(
            f'<span class="pill {cls}">{label}: <span class="num">{int(counts.get(key, 0))}</span></span>'
            for key, (label, cls) in DECISION_VIEW.items()
        )
        render(f'<div class="tally">{pills}</div>')
        st.dataframe(decisions.iloc[::-1], width="stretch", hide_index=True, height=400)
        st.download_button(
            label="⬇️ Download Decision Log (CSV)",
            data=decisions.to_csv(index=False).encode("utf-8-sig"),
            file_name="decisions_export.csv",
            mime="text/csv",
        )
