import html as _html
import json
import os

import pandas as pd
import streamlit as st

from src.agent import PROVIDERS, list_candidate_models, run_agent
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
#  Design system
#  ink #14171f · paper #f5f6f8 · line #e3e6ec
#  ok #0b7a55 · bad #c2321f · warn #a8650a · accent #2b44d6
# ─────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Hebrew:wght@400;500;600;700&display=swap');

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
    font-family: 'IBM Plex Sans Hebrew', 'Segoe UI', Arial, sans-serif !important;
}
.stApp { background: var(--paper); color: var(--ink); }
.main .block-container {
    direction: rtl;
    max-width: 1320px;
    padding-top: 1.6rem;
    padding-bottom: 3.5rem;
}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li { text-align: right; }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }

/* numbers and ids stay left-to-right and aligned */
.num, .mono-val { direction: ltr; unicode-bidi: isolate; font-variant-numeric: tabular-nums; }

/* ── Title bar ── */
.titlebar { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; margin-bottom:1.1rem; }
.titlebar h1 { font-size:1.7rem !important; font-weight:700 !important; margin:0 !important; padding:0 !important; color:var(--ink) !important; letter-spacing:-0.01em; }
.titlebar p { margin:0.3rem 0 0 0; color:var(--ink-2); font-size:0.95rem; max-width:62ch; }
.titlebar .stamp { display:flex; align-items:center; gap:8px; font-size:0.82rem; color:var(--ink-2); background:var(--card); border:1px solid var(--line); border-radius:999px; padding:0.35rem 0.8rem; white-space:nowrap; }
.dot { width:8px; height:8px; border-radius:50%; background:var(--ok); box-shadow:0 0 0 3px var(--ok-bg); }

/* ── Summary strip: one panel, four cells ── */
.strip { display:grid; grid-template-columns:1.1fr 1fr 1fr 1.2fr; background:var(--card); border:1px solid var(--line); border-radius:var(--radius); overflow:hidden; direction:rtl; }
.cell { padding:1.05rem 1.3rem; border-inline-start:1px solid var(--line); text-align:right; }
.cell:first-child { border-inline-start:none; }
.cell .lbl { font-size:0.84rem; color:var(--ink-2); font-weight:500; }
.cell .val { font-size:1.8rem; font-weight:700; line-height:1.15; margin-top:0.25rem; color:var(--ink); }
.cell .sub { font-size:0.8rem; color:var(--ink-3); margin-top:0.2rem; }
.cell.ok .val { color:var(--ok); }
.cell.bad .val { color:var(--bad); }
.ratio { height:8px; background:var(--bad-bg); border-radius:99px; overflow:hidden; margin-top:0.7rem; display:flex; direction:rtl; }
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
    direction: rtl;
    text-align: right;
}
section[data-testid="stSidebar"] h2 {
    font-size: 1.05rem !important;
    font-weight: 700;
}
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
.stButton > button:hover, .stDownloadButton > button:hover { border-color:var(--accent); color:var(--accent); }
.stFormSubmitButton > button[kind="primary"], .stButton > button[kind="primary"] { background:var(--accent); border-color:var(--accent); color:#fff; }
.stFormSubmitButton > button[kind="primary"]:hover { background:#2238b8; color:#fff; }
:focus-visible { outline:2px solid var(--accent) !important; outline-offset:2px; }

/* ── Verdict banner ── */
.verdict { display:flex; align-items:center; gap:16px; padding:1rem 1.3rem; border-radius:var(--radius); border:1px solid; margin:0.4rem 0 1.2rem 0; direction:rtl; }
.verdict.ok  { background:var(--ok-bg);  border-color:var(--ok-line); }
.verdict.bad { background:var(--bad-bg); border-color:var(--bad-line); }
.verdict .ico { width:44px; height:44px; flex:none; border-radius:50%; display:flex; align-items:center; justify-content:center; font-size:1.35rem; font-weight:700; color:#fff; }
.verdict.ok .ico { background:var(--ok); }
.verdict.bad .ico { background:var(--bad); }
.verdict .ttl { font-size:1.12rem; font-weight:700; text-align:right; }
.verdict.ok .ttl { color:var(--ok); }
.verdict.bad .ttl { color:var(--bad); }
.verdict .meta { font-size:0.9rem; color:var(--ink-2); margin-top:0.1rem; text-align:right; }
.verdict .amount { margin-inline-start:auto; text-align:left; font-size:1.5rem; font-weight:700; color:var(--ink); }

/* ── The trace: PO → GR → Invoice ── */
.trace { display:flex; align-items:center; direction:rtl; background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:1.3rem 1.6rem; margin-bottom:1.1rem; }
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
.sec-title { font-size:1.05rem; font-weight:700; margin:1.3rem 0 0.6rem 0; color:var(--ink); text-align:right; }
.disc-card { display:flex; gap:14px; align-items:flex-start; direction:rtl; background:var(--card); border:1px solid var(--line); border-inline-start:4px solid var(--bad); border-radius:var(--radius); padding:0.85rem 1.1rem; margin-bottom:0.6rem; text-align:right; }
.disc-card .di { font-size:1.2rem; line-height:1.4; }
.disc-card .dt { font-weight:700; font-size:0.98rem; }
.disc-card .dd { color:var(--ink-2); font-size:0.9rem; margin-top:0.15rem; }
.cmp { display:flex; gap:10px; margin-top:0.55rem; flex-wrap:wrap; }
.chip { display:inline-flex; gap:6px; align-items:center; padding:0.18rem 0.6rem; border-radius:6px; font-size:0.84rem; font-weight:600; }
.chip.exp { background:var(--ok-bg); color:var(--ok); }
.chip.act { background:var(--bad-bg); color:var(--bad); }
.chip small { font-weight:500; opacity:.8; }

/* ── Document panels ── */
.doc { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); padding:0.2rem 1.15rem 0.7rem 1.15rem; height:100%; direction:rtl; }
.doc-h { display:flex; justify-content:space-between; align-items:center; padding:0.9rem 0 0.7rem 0; border-bottom:1px solid var(--line); margin-bottom:0.3rem; font-weight:700; font-size:1.02rem; }
.pill { display:inline-block; padding:0.14rem 0.65rem; border-radius:999px; font-size:0.78rem; font-weight:600; border:1px solid; }
.pill.ok   { background:var(--ok-bg);   color:var(--ok);   border-color:var(--ok-line); }
.pill.bad  { background:var(--bad-bg);  color:var(--bad);  border-color:var(--bad-line); }
.pill.warn { background:var(--warn-bg); color:var(--warn); border-color:var(--warn-line); }
.kv { display:flex; justify-content:space-between; align-items:center; gap:12px; padding:0.45rem 0.5rem; margin:0 -0.5rem; border-radius:6px; font-size:0.91rem; }
.kv + .kv { border-top:1px solid #f0f2f5; }
.kv .k { color:var(--ink-3); text-align:right; }
.kv .v { color:var(--ink); font-weight:600; direction:ltr; unicode-bidi:isolate; text-align:left; }
.kv.flag { background:var(--bad-bg); border-top-color:transparent; }
.kv.flag .v { color:var(--bad); }
.kv.flag .k { color:var(--bad); }
.empty { text-align:center; color:var(--bad); font-weight:600; padding:2.2rem 0.5rem; }
.empty span { display:block; font-size:1.8rem; margin-bottom:0.4rem; opacity:.7; }

/* ── Decision log ── */
.tally { display:flex; gap:10px; margin-bottom:0.9rem; flex-wrap:wrap; direction:rtl; }
.tally .pill { font-size:0.86rem; padding:0.25rem 0.8rem; }

/* ── Agent box ── */
.agent-meta { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:0.6rem; direction:rtl; }
.agent-chip { background:var(--accent-bg); color:var(--accent); font-size:0.78rem; font-weight:600; padding:0.18rem 0.65rem; border-radius:999px; }

/* dataframe frame */
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:var(--radius); overflow:hidden; }
div[data-testid="stForm"] { background:var(--card); border:1px solid var(--line); border-radius:var(--radius); }

@media (max-width: 900px) {
    .strip { grid-template-columns:1fr 1fr; }
    .cell { border-inline-start:none; border-top:1px solid var(--line); }
    .trace { padding:1rem; }
    .node { min-width:84px; }
    .titlebar { flex-direction:column; align-items:flex-start; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
#  Labels
# ─────────────────────────────────────────────────────────────
FIELD_LABELS = {
    "inv_id": "מזהה חשבונית",
    "po_id": "מזהה הזמנת רכש (PO)",
    "gr_id": "מזהה קבלת טובין (GR)",
    "supplier": "ספק",
    "item": "פריט",
    "qty_billed": "כמות מחויבת",
    "qty_ordered": "כמות מוזמנת",
    "qty_received": "כמות שהתקבלה",
    "unit_price": "מחיר יחידה",
    "inv_date": "תאריך חשבונית",
    "po_date": "תאריך הזמנה",
    "gr_date": "תאריך קבלה",
}

DISCREPANCY_LABELS = {
    "missing_po": "חסרה הזמנת רכש (PO)",
    "missing_gr": "חסרה קבלת טובין (GR)",
    "duplicate_invoice": "חשבונית כפולה",
    "qty_exceeded": "חריגת כמות מול GR",
    "price_exceeded": "חריגת מחיר מול PO (>2%)",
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
    "approve": ("אישור", "ok"),
    "hold": ("הקפאה", "warn"),
    "reject": ("דחייה", "bad"),
}

PRICE_FIELDS = {"unit_price"}


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────
def esc(v) -> str:
    return _html.escape(str(v))


def render(markup: str) -> None:
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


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
                <h1>התאמת חשבוניות · 3-Way Match</h1>
                <p>בקרה דטרמיניסטית על חשבוניות ספקים מול הזמנות רכש וקבלות טובין, עם איתור חריגות וסוכן AI מבוסס כלים.</p>
            </div>
            <div class="stamp"><span class="dot"></span>הבקרה פעילה</div>
        </div>
        """
    )


def render_summary(total, matched, blocked, total_val, blocked_val, rate) -> None:
    ok_w = rate if total else 0
    render(
        f"""
        <div class="strip">
            <div class="cell">
                <div class="lbl">חשבוניות בתצוגה</div>
                <div class="val num">{total:,}</div>
                <div class="ratio"><span style="width:{ok_w:.1f}%"></span></div>
                <div class="sub">{rate:.1f}% עברו התאמה</div>
            </div>
            <div class="cell ok">
                <div class="lbl">תואמות</div>
                <div class="val num">{matched:,}</div>
                <div class="sub">מוכנות לתשלום</div>
            </div>
            <div class="cell bad">
                <div class="lbl">חסומות</div>
                <div class="val num">{blocked:,}</div>
                <div class="sub">נדרשת בדיקה: <span class="num">₪{blocked_val:,.0f}</span></div>
            </div>
            <div class="cell">
                <div class="lbl">סכום חשבוניות כולל</div>
                <div class="val num">₪{total_val:,.2f}</div>
                <div class="sub">סה"כ חיוב מוצג</div>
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
                    <div class="ttl">החשבונית עברה את כל בדיקות ההתאמה</div>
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
                    <div class="ttl">החשבונית חסומה לתשלום, זוהו {n} חריגות</div>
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
        "po": {"ok": "תקין", "bad": "חסרה", "warn": "חריגת מחיר"},
        "gr": {"ok": "תקין", "bad": "חסרה", "warn": "חריגת כמות"},
        "inv": {"ok": "תקין", "bad": "לא נמצאה", "warn": "כפולה"},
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
            {node("po", "הזמנת רכש", po_state)}
            {link(po_state, gr_state)}
            {node("gr", "קבלת טובין", gr_state)}
            {link(gr_state, inv_state)}
            {node("inv", "חשבונית", inv_state)}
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
                    <span class="chip exp"><small>צפי</small><span class="mono-val">{esc(d['expected'])}</span></span>
                    <span class="chip act"><small>בפועל</small><span class="mono-val">{esc(d['actual'])}</span></span>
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
    st.session_state["f_supplier"] = ""
    st.session_state["f_from"] = ""
    st.session_state["f_to"] = ""


def _default_provider() -> str:
    if os.getenv("GROQ_API_KEY"):
        return "Groq"
    for p_name, cfg in PROVIDERS.items():
        if os.getenv(cfg["env_key"]):
            return p_name
    return "Groq"


def _handle_agent_prompt(prompt_text: str, provider_name: str, selected_model: str | None) -> None:
    cleaned = (prompt_text or "").strip()
    if not cleaned:
        return

    st.session_state.setdefault("agent_messages", [])
    history_for_model = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state["agent_messages"]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]

    st.session_state["agent_messages"].append({"role": "user", "content": cleaned})

    with st.spinner("הסוכן בודק את הנתונים ומפעיל כלים..."):
        try:
            result = run_agent(
                prompt=cleaned,
                provider_name=provider_name,
                model_id=selected_model,
                chat_history=history_for_model,
            )
            st.session_state["agent_messages"].append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "model_used": result.get("model_used"),
                    "provider_used": result.get("provider_used"),
                    "tool_steps": result.get("tool_steps", []),
                }
            )
            if any(step.get("tool") == "record_decision" for step in result.get("tool_steps", [])):
                st.session_state["flash"] = "הסוכן תיעד החלטה ביומן ההחלטות."
        except Exception as e:
            st.session_state["agent_messages"].append(
                {
                    "role": "assistant",
                    "content": str(e),
                    "model_used": selected_model or "אוטומטי",
                    "provider_used": provider_name,
                    "tool_steps": [],
                }
            )


# ─────────────────────────────────────────────────────────────
#  Page
# ─────────────────────────────────────────────────────────────
if "flash" in st.session_state:
    st.toast(st.session_state.pop("flash"), icon="✅")

render_title()

with st.sidebar:
    st.markdown("## סינון וחיפוש")
    st.markdown('<div class="side-note">הסינון משפיע על כל הלשוניות</div>', unsafe_allow_html=True)
    status_choice = st.selectbox(
        "סטטוס התאמה",
        options=["all", "matched", "blocked"],
        key="f_status",
        format_func=lambda s: {
            "all": "כל החשבוניות",
            "matched": "תואמות בלבד",
            "blocked": "חסומות בלבד",
        }[s],
    )
    supplier_q = st.text_input("ספק", key="f_supplier", placeholder="למשל: ספק ציוד משרדי")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        from_d = st.text_input("מתאריך", key="f_from", placeholder="YYYY-MM-DD")
    with col_d2:
        to_d = st.text_input("עד תאריך", key="f_to", placeholder="YYYY-MM-DD")

    st.button("איפוס פילטרים", width="stretch", on_click=reset_filters)

    st.divider()
    st.markdown("## הגדרות סוכן AI")
    default_prov = _default_provider()
    provider_options = list(PROVIDERS.keys())
    prov_idx = provider_options.index(default_prov) if default_prov in provider_options else 0
    agent_provider = st.selectbox("ספק", options=provider_options, index=prov_idx, key="ag_provider")

    model_choice_mode = st.selectbox(
        "בחירת מודל",
        options=["auto", "custom"],
        format_func=lambda m: "אוטומטי (עם מעבר חלופי)" if m == "auto" else "בחירת מודל ידנית",
        key="ag_model_mode",
    )
    chosen_manual_model: str | None = None
    if model_choice_mode == "custom":
        try:
            avail_models = list_candidate_models(agent_provider, limit=12)
            if avail_models:
                chosen_manual_model = st.selectbox("מודל", options=avail_models, key="ag_manual_model")
        except Exception:
            st.caption("לא ניתן לטעון רשימת מודלים כעת.")

raw_list = list_invoices(
    supplier=supplier_q.strip() or None,
    from_date=from_d.strip() or None,
    to_date=to_d.strip() or None,
    status=None if status_choice == "all" else status_choice,
)
list_data = json.loads(raw_list)

if "error" in list_data:
    st.error(f"שגיאה בטעינת החשבוניות: {list_data['error']}")
    st.stop()

invoices = list_data["invoices"]

total_inv = len(invoices)
matched_inv = sum(1 for x in invoices if x["status"] == "matched")
blocked_inv = sum(1 for x in invoices if x["status"] == "blocked")
total_val = sum(float(x["total_amount"]) for x in invoices)
blocked_val = sum(float(x["total_amount"]) for x in invoices if x["status"] == "blocked")
match_rate = (matched_inv / total_inv * 100) if total_inv else 0.0

render_summary(total_inv, matched_inv, blocked_inv, total_val, blocked_val, match_rate)
st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)

tab_queue, tab_review, tab_agent, tab_audit = st.tabs([
    "תור חשבוניות",
    "בדיקת 3-Way Match והחלטה",
    "סוכן AI",
    "יומן החלטות",
])

# ── Queue ──
with tab_queue:
    if not invoices:
        st.info("אין חשבוניות התואמות את הסינון שבחרת. נסי להרחיב את טווח התאריכים או לאפס את הפילטרים.")
    else:
        df = pd.DataFrame(invoices)
        df["סטטוס תצוגה"] = df["status"].map({
            "matched": "✅ תואמת",
            "blocked": "⛔ חסומה",
        })
        display_cols = [
            "inv_id", "po_id", "supplier", "item", "qty_billed",
            "unit_price", "total_amount", "inv_date", "סטטוס תצוגה",
            "discrepancies_count",
        ]
        st.dataframe(
            df[display_cols],
            width="stretch",
            hide_index=True,
            height=440,
            column_config={
                "inv_id": "חשבונית",
                "po_id": "הזמנת רכש",
                "supplier": "ספק",
                "item": "פריט",
                "qty_billed": st.column_config.NumberColumn("כמות", format="%d"),
                "unit_price": st.column_config.NumberColumn("מחיר יחידה", format="₪%.2f"),
                "total_amount": st.column_config.NumberColumn("סכום כולל", format="₪%.2f"),
                "inv_date": "תאריך",
                "סטטוס תצוגה": "סטטוס",
                "discrepancies_count": st.column_config.ProgressColumn(
                    "חריגות", format="%d", min_value=0,
                    max_value=max(int(df["discrepancies_count"].max()), 1),
                ),
            },
        )

# ── Review ──
with tab_review:
    if not invoices:
        st.info("אין חשבוניות זמינות לבדיקה תחת הפילטרים הנוכחיים.")
    else:
        inv_options = [x["inv_id"] for x in invoices]
        default_idx = next((i for i, x in enumerate(invoices) if x["status"] == "blocked"), 0)
        by_id = {x["inv_id"]: x for x in invoices}

        selected_inv = st.selectbox(
            "בחרי חשבונית לבדיקה מפורטת",
            options=inv_options,
            index=default_idx,
            format_func=lambda i: (
                f"{i} — {by_id[i]['supplier']} | ₪{float(by_id[i]['total_amount']):,.2f} | "
                f"{'⛔ חסומה' if by_id[i]['status'] == 'blocked' else '✅ תואמת'}"
            ),
        )

        match_res = json.loads(match_invoice(selected_inv))
        if "error" in match_res:
            st.error(match_res["error"])
        else:
            docs = match_res["documents"]
            discrepancies = match_res.get("discrepancies", [])
            is_blocked = match_res.get("status") != "matched"

            render_verdict(match_res)
            render_trace(docs, discrepancies)

            if discrepancies:
                st.markdown('<div class="sec-title">חריגות שזוהו</div>', unsafe_allow_html=True)
                for d in discrepancies:
                    render_discrepancy(d)

            st.markdown('<div class="sec-title">השוואת מסמכים</div>', unsafe_allow_html=True)
            c_inv, c_gr, c_po = st.columns(3)

            with c_inv:
                render_doc_panel(
                    "🧾 חשבונית", docs["invoice"], "invoice", "ok",
                    "קיימת", "החשבונית לא נמצאה",
                    flagged_for("invoice", discrepancies),
                )
            with c_gr:
                has_gr = docs["goods_receipt"] is not None
                render_doc_panel(
                    "📦 קבלת טובין", docs["goods_receipt"], "goods_receipt",
                    "ok" if has_gr else "bad",
                    "קיימת" if has_gr else "חסרה",
                    "לא נרשמה קבלת טובין עבור הזמנת רכש זו.",
                    flagged_for("goods_receipt", discrepancies),
                )
            with c_po:
                has_po = docs["purchase_order"] is not None
                render_doc_panel(
                    "📄 הזמנת רכש", docs["purchase_order"], "purchase_order",
                    "ok" if has_po else "bad",
                    "קיימת" if has_po else "חסרה",
                    "הזמנת הרכש אינה קיימת במערכת.",
                    flagged_for("purchase_order", discrepancies),
                )

            st.markdown('<div class="sec-title">קבלת החלטה</div>', unsafe_allow_html=True)

            with st.form(key=f"form_{selected_inv}"):
                f1, f2, f3 = st.columns([1.3, 2.7, 1])
                with f1:
                    decision_val = st.selectbox(
                        "החלטה",
                        options=["approve", "hold", "reject"],
                        format_func=lambda x: {
                            "approve": "✅ אישור",
                            "hold": "⏸️ הקפאה לבדיקה",
                            "reject": "❌ דחייה",
                        }[x],
                    )
                with f2:
                    reason_val = st.text_input(
                        "נימוק",
                        placeholder="למשל: חריגת מחיר של 1.8% מאושרת לפי הסכם ספק",
                    )
                with f3:
                    st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
                    save_btn = st.form_submit_button("שמירת החלטה", width="stretch", type="primary")

                explicit_confirm = st.checkbox(
                    "אני מאשר/ת רישום החלטה זו ביומן ההחלטות (חובה במיוחד לאישור חשבונית חסומה / עם פערים)",
                    key=f"confirm_{selected_inv}",
                )

                if save_btn:
                    if is_blocked and decision_val == "approve" and not reason_val.strip():
                        st.warning("לאישור חשבונית חסומה חובה להזין נימוק ולסמן אישור מפורש.")
                    elif not explicit_confirm:
                        st.warning("יש לסמן את תיבת האישור המפורש לפני שמירת ההחלטה.")
                    else:
                        out = json.loads(record_decision(selected_inv, decision_val, reason_val))
                        if out.get("success"):
                            st.session_state["flash"] = out["message"]
                            st.rerun()
                        else:
                            st.error(out.get("error", "שגיאה בשמירת ההחלטה"))

# ── AI Agent ──
with tab_agent:
    st.markdown("### 🤖 סוכן AI לבדיקת והתאמת חשבוניות")
    st.caption("הסוכן מפעיל כלים דטרמיניסטיים לבדיקת 3-Way Match, מסביר פערים (צפוי מול בפועל) וממליץ על החלטה — ורושם החלטה רק לאחר בקשה/אישור מפורש.")

    top_ag_1, top_ag_2 = st.columns([4, 1])
    with top_ag_1:
        st.markdown("**שאלות לדוגמה לניסיון מהיר:**")
    with top_ag_2:
        if st.button("שיחה חדשה", width="stretch", key="ag_new_chat"):
            st.session_state["agent_messages"] = []
            st.rerun()

    q_col1, q_col2, q_col3, q_col4 = st.columns(4)
    quick_prompts = [
        ("בדוק חשבונית INV-1001", "בדקי את חשבונית INV-1001 מול PO ו-GR, הסבירי את התוצאה והמליצי על החלטה."),
        ("חשבוניות חסומות", "אילו חשבוניות חסומות יש במערכת, ומהם הפערים העיקריים בהן?"),
        ("חשבונית כפולה / חסר GR", "מצאי חשבוניות עם חוסר בקבלת טובין או חשבונית כפולה והסבירי ערך צפוי מול בפועל."),
        ("שאלה ללא מענה במסד", "למה הספק העלה מחירים בחודש הבא? (אם אין נתונים במערכת — צייני מה חסר)."),
    ]
    for btn_col, (btn_label, btn_prompt) in zip([q_col1, q_col2, q_col3, q_col4], quick_prompts):
        with btn_col:
            if st.button(btn_label, width="stretch"):
                _handle_agent_prompt(btn_prompt, agent_provider, chosen_manual_model)
                st.rerun()

    st.divider()
    st.session_state.setdefault("agent_messages", [])

    if not st.session_state["agent_messages"]:
        st.info("כתבי שאלה למטה בעברית — למשל: *\"האם אפשר לאשר חשבונית חסומה מסוימת, מה הערך הצפוי והערך בפועל?\"*.")

    for msg in st.session_state["agent_messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                steps = msg.get("tool_steps") or []
                tools_used = ", ".join(s["tool"] for s in steps) if steps else "ללא קריאת כלי"
                render(
                    f"""
                    <div class="agent-meta">
                        <span class="agent-chip">ספק: {esc(msg.get('provider_used', ''))}</span>
                        <span class="agent-chip">מודל: {esc(msg.get('model_used', ''))}</span>
                        <span class="agent-chip">כלים: {esc(tools_used)}</span>
                    </div>
                    """
                )
            st.markdown(msg["content"])

            if msg.get("tool_steps"):
                with st.expander(f"צעדי הסוכן והכלים שהופעלו ({len(msg['tool_steps'])})"):
                    for s in msg["tool_steps"]:
                        st.markdown(f"**כלי:** `{s['tool']}`")
                        st.markdown("**ארגומנטים:**")
                        st.code(s.get("arguments") or "{}", language="json")
                        st.markdown("**מה שהכלי החזיר:**")
                        st.code(s.get("output") or "", language="json")

    user_prompt = st.chat_input("שאלי את הסוכן על חשבוניות, הזמנות, פערים או בקשי לתעד החלטה...")
    if user_prompt:
        _handle_agent_prompt(user_prompt, agent_provider, chosen_manual_model)
        st.rerun()

# ── Audit log ──
with tab_audit:
    if os.path.exists(DECISIONS_FILE):
        dec_df = pd.read_csv(DECISIONS_FILE)

        dec_col = next((c for c in dec_df.columns if c.lower() in ("decision", "החלטה")), None)
        if dec_col is not None and len(dec_df):
            counts = dec_df[dec_col].astype(str).str.lower().value_counts()
            pills = "".join(
                f'<span class="pill {cls}">{label}: <span class="num">{int(counts.get(key, 0))}</span></span>'
                for key, (label, cls) in DECISION_VIEW.items()
            )
            render(f'<div class="tally">{pills}</div>')

        st.dataframe(dec_df, width="stretch", hide_index=True, height=400)
        st.download_button(
            label="⬇️ הורדת יומן החלטות (CSV)",
            data=dec_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="decisions_export.csv",
            mime="text/csv",
        )
    else:
        st.info("עדיין לא נרשמו החלטות. אפשר לתעד החלטה מתוך הלשונית **בדיקת 3-Way Match והחלטה** או לבקש מהסוכן לאחר אישור.")