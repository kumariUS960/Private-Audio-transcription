"""Call analytics dashboard: insights across customer care calls, never per agent.

Reads only data/analytics.sqlite (read-only); every number comes from call_analytics/aggregates.py,
so it matches `python -m call_analytics aggregates`. The home page is a static landing page; the charts are at ?page=dashboard, the Redaction page (?page=redaction) compares test transcripts. Recordings are uploaded on the Dashboard; ?page=result shows one call.

Loads nothing from the internet: system fonts, local images, and its own Streamlit config in
.streamlit/ next to this file (bundled theme font, localhost only, no usage statistics).

config/call_analytics.yaml, `dashboard:`: presentation_mode (default) is a clean page with one pinned
origin and the data details folded away at the bottom; false gives the working view with a sidebar,
origin selector and warning banner.

Run from the repo root (serves http://127.0.0.1:8502):
    .venv/bin/streamlit run app/dashboard/dashboard.py
"""
import base64
import html
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]          # app/: assets and brand.css shared with the demo
ASSETS = APP_DIR / "assets"
sys.path.insert(0, str(APP_DIR.parent))                 # repo root
from call_analytics import add_call  # noqa: E402
from call_analytics import dashboard_data as dd  # noqa: E402
from call_analytics import wording  # noqa: E402
from call_analytics.aggregates import DEFAULT_MIN_GROUP_SIZE  # noqa: E402
from call_analytics.config import load_config  # noqa: E402
from call_analytics.db import NoDatabase  # noqa: E402

# One palette for the whole page (checked with a colour-blindness validator).
BLUE = "#1F5BF0"                                       # single-series bars
NEGATIVE = "#dc3c3d"                                   # sentiment that got worse (blue means better)
SEVERITY_COLOURS = ("#0e3d7e", "#1b64be", "#338ced", "#84b9f3")   # rank 0 (Critical) darkest, one hue
INK, MUTED, GRID = "#2B2828", "#605C5C", "#E2E8F0"
PAGE_SIZE = 25
ALL = "All"

cfg = load_config(os.getenv("CALL_ANALYTICS_CONFIG") or None)     # default config/call_analytics.yaml
UI = dd.settings(cfg)
st.set_page_config(page_title="Call Analytics | GenAI Protos", page_icon=str(ASSETS / "favicon.png"),
                   layout="wide", initial_sidebar_state="collapsed" if UI.presentation_mode else "expanded")
st.markdown(f"<style>{dd.local_css((APP_DIR / 'brand.css').read_text(encoding='utf-8'))}</style>", unsafe_allow_html=True)
# The demo page has no sidebar; make room for it under the fixed top bar.
st.markdown("""<style>
:root { --gp-font: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
[data-testid="stSidebar"] { top: var(--gp-nav-h); height: calc(100% - var(--gp-nav-h));
  border-right: 1px solid var(--gp-slate-200); }
header[data-testid="stHeader"] { height: auto; top: var(--gp-nav-h); }
.gp-warn { background: #FEF3C7; border: 1px solid #F59E0B; border-left-width: 6px; color: #78350F;
  border-radius: 2px; padding: 14px 18px; margin: 0 0 20px; font: 600 16px var(--gp-font); }
.gp-warn small { display: block; font-weight: 400; font-size: 13px; margin-top: 4px; }
.gp-pills { display: flex; gap: 8px; align-items: center; }
.gp-navlink { color: var(--gp-navy); font: 600 14px var(--gp-font); text-decoration: none; padding: 6px 10px;
  border-bottom: 2px solid transparent; align-self: center; white-space: nowrap; }
.gp-pills .gp-pill { white-space: nowrap; }
/* on a narrow window the links move to a second row instead of being cut off */
@media (max-width: 1150px) {
  :root { --gp-nav-h: 104px; }
  .gp-nav { flex-direction: column; justify-content: center; gap: 8px; }
  .gp-nav .gp-pills { max-width: 100%; flex-wrap: wrap; justify-content: center; gap: 2px; }
  .gp-nav .gp-pill { display: none; }
}
.gp-navlink.on { border-bottom-color: var(--gp-blue); }
.gp-stat .s { color: var(--gp-muted-text); font: 400 13px var(--gp-font); margin-top: 2px; }
</style>""", unsafe_allow_html=True)

if UI.presentation_mode:
    st.markdown("""<style>
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"]
  { display: none; }
.gp-pills { display: flex; gap: 8px; }
/* style blocks and the fixed top bar take no room, so the title sits where the demo's does */
[data-testid="stElementContainer"]:has(style) { display: none; }
[data-testid="stElementContainer"]:has(.gp-nav) { position: absolute; }
</style>""", unsafe_allow_html=True)

logo = base64.b64encode((ASSETS / "genai_protos_logo.png").read_bytes()).decode()
INTRO = ("""<h1 class="gp-eyebrow">Call analytics</h1>
<p class="gp-lead">What customers call about, how severe it is and whether it gets resolved. Insights across
calls only: no agent is named or ranked.</p>""")


def nav(demo_tag: bool = False, active: str = "dashboard") -> None:
    demo = '<span class="gp-pill">Demo data</span>' if demo_tag else ""
    links = "".join(f'<a class="gp-navlink{" on" if active == key else ""}" href="{href}" target="_self">{name}</a>'
                    for key, href, name in (("overview", "?page=overview", "Home"),
                                            ("redaction", "?page=redaction", "Redaction"),
                                            ("dashboard", "?page=dashboard", "Dashboard"), ("chat", "?page=chat", "Chat"),
                                            ("knowledge", "?page=knowledge", "Knowledge"),
                                            ("assist", "?page=assist", "Agent assist"),
                                            ("evaluation", "?page=evaluation", "Evaluation")))
    st.markdown(f'<div class="gp-nav"><img src="data:image/png;base64,{logo}" alt="genai protos">'
                f'<span class="gp-pills">{links}{demo}<span class="gp-pill"><span class="dot"></span>Private by design'
                '</span></span></div>', unsafe_allow_html=True)


DB = cfg.path("analytics_db")
MIN_GROUP = int(cfg.get("aggregates.min_group_size", DEFAULT_MIN_GROUP_SIZE))


def empty(message: str, hint: str = "Build the database with: <b>python -m call_analytics load-db</b>") -> None:
    st.markdown(f"<div class='gp-empty'>{html.escape(message)}<br>{hint}</div>", unsafe_allow_html=True)
    st.stop()


def start_empty(message: str, *args) -> None:
    nav()
    st.markdown(INTRO, unsafe_allow_html=True)
    empty(message, *args)


# ---- Landing page: static text, so it also comes before the database checks ----
if st.query_params.get("page") in (None, "overview") and "call" not in st.query_params:   # the home page
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import overview_page  # noqa: E402
    nav(active="overview")
    overview_page.render()
    st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                unsafe_allow_html=True)
    st.stop()

# ---- Redaction page: reads the saved Spark test transcripts, no analytics database needed ----
if st.query_params.get("page") == "redaction":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import compare_page  # noqa: E402
    nav(active="redaction")
    compare_page.render()
    st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                unsafe_allow_html=True)
    st.stop()

# ---- Evaluation page: scores saved test transcripts, no analytics database needed ----
if st.query_params.get("page") == "evaluation":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evaluation_page  # noqa: E402
    nav(active="evaluation")
    evaluation_page.render()
    st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                unsafe_allow_html=True)
    st.stop()

# ---- the old Transcribe page: uploading is on the Dashboard now ----
if st.query_params.get("page") == "transcribe":
    st.query_params.from_dict({"page": "dashboard"})
    st.rerun()

# ---- Results page: one call added on the Dashboard ----
if st.query_params.get("page") == "result":
    sys.path.insert(0, str(APP_DIR))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import results_flow  # noqa: E402
    nav(active="dashboard")
    results_flow.render_result(cfg)
    st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                unsafe_allow_html=True)
    st.stop()

# the Dashboard of added calls needs no sample database; every other page below does
ADDED_ONLY = bool(cfg.get("dashboard.added_calls_only", False))
if (not ADDED_ONLY or st.query_params.get("page") in ("chat", "knowledge", "assist")
        or "call" in st.query_params):
    try:
        origins, default_origin = dd.origin_options(DB)
    except NoDatabase:
        start_empty("No analytics database yet.")
    if not origins:
        start_empty("The analytics database has no calls yet.")

# ---- Chat page and call view (query parameters, so there is no sidebar to add) ----
PAGE, CALL = st.query_params.get("page"), st.query_params.get("call")
if PAGE in ("chat", "knowledge", "assist") or CALL:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import chat_page  # noqa: E402
    if UI.presentation_mode:
        origin = UI.default_origin
        if origin not in origins:
            start_empty(f"There are no calls of the origin this dashboard shows ({dd.ORIGIN_LABELS[origin]}).",
                        "Change <b>dashboard.default_origin</b> in config/call_analytics.yaml.")
        nav(UI.show_demo_tag and bool(dd.warning_reasons(dd.load_view(DB, origin, None, MIN_GROUP))),
            PAGE or "")
    else:
        nav(active=PAGE or "")
        with st.sidebar:
            origin = st.radio("Origin", origins, index=origins.index(default_origin),
                              format_func=dd.ORIGIN_LABELS.get, key="origin",
                              help="One origin at a time; real and synthetic calls are never mixed.")
        reasons = dd.warning_reasons(dd.load_view(DB, origin, None, MIN_GROUP))
        if reasons:
            st.markdown(f"<div class='gp-warn' role='alert'>&#9888; {dd.WARNING}"
                        f"<small>{html.escape('; '.join(reasons))}</small></div>", unsafe_allow_html=True)
    if CALL:
        seg = st.query_params.get("seg")
        chat_page.render_call(DB, CALL, int(seg) if seg and seg.isdigit() else None,
                              origin if UI.presentation_mode else None)
    elif PAGE == "knowledge":
        import knowledge_page  # noqa: E402
        knowledge_page.render(cfg, DB, cfg.path("knowledge_db"), origin, MIN_GROUP)
    elif PAGE == "assist":
        import assist_page  # noqa: E402
        assist_page.render(cfg, DB, cfg.path("knowledge_db"), origin)
    else:
        chat_page.render_chat(cfg, DB, origin, MIN_GROUP, UI.presentation_mode)
    st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                unsafe_allow_html=True)
    st.stop()

# ---- the Dashboard counts the calls added in the app, not the sample data ----
mine = ADDED_ONLY
if mine:
    for folder in (APP_DIR, Path(__file__).resolve().parent):
        sys.path.insert(0, str(folder))
    import results_flow  # noqa: E402
    DB = add_call.db_path(cfg)
    try:
        origins, default_origin = dd.origin_options(DB)
    except NoDatabase:
        origins, default_origin = [], None
    if not origins:
        nav()
        st.markdown(INTRO, unsafe_allow_html=True)
        st.markdown("<div class='gp-h3'>No calls yet. Upload a recording to see its results.</div>",
                    unsafe_allow_html=True)
        results_flow.upload_box(cfg)
        st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
                    unsafe_allow_html=True)
        st.stop()

if UI.presentation_mode:
    # ---- pinned origin, scenario filter beside the title --------------------
    origin = add_call.ORIGIN if mine else UI.default_origin
    if origin not in origins:
        start_empty(f"There are no calls of the origin this dashboard shows ({dd.ORIGIN_LABELS[origin]}).",
                    "Change <b>dashboard.default_origin</b> in config/call_analytics.yaml.")
    base = dd.load_view(DB, origin, None, MIN_GROUP)
    nav(UI.show_demo_tag and bool(dd.warning_reasons(base)))
    title, pick = st.columns([4, 1], vertical_alignment="bottom")
    title.markdown(INTRO, unsafe_allow_html=True)
    if mine:
        with st.container(border=True):
            results_flow.upload_box(cfg)
    scenario = pick.selectbox("Scenario", [ALL] + base.scenarios, key=f"scenario_{origin}")
    view = base if scenario == ALL else dd.load_view(DB, origin, scenario, MIN_GROUP)
else:
    nav()
    st.markdown(INTRO, unsafe_allow_html=True)
    # ---- sidebar ------------------------------------------------------------
    with st.sidebar:
        origin = st.radio("Origin", origins, index=origins.index(default_origin),
                          format_func=dd.ORIGIN_LABELS.get, key="origin",
                          help="One origin at a time; real and synthetic calls are never mixed.")
        base = dd.load_view(DB, origin, None, MIN_GROUP)
        scenario = st.selectbox("Scenario", [ALL] + base.scenarios, key=f"scenario_{origin}")
        st.caption(f"Percentages and averages need at least {MIN_GROUP} calls. Smaller groups show counts.")

    view = base if scenario == ALL else dd.load_view(DB, origin, scenario, MIN_GROUP)

    # ---- banner -------------------------------------------------------------
    reasons = dd.warning_reasons(view)
    if reasons:
        st.markdown(f"<div class='gp-warn' role='alert'>&#9888; {dd.WARNING}"
                    f"<small>{html.escape('; '.join(reasons))}</small></div>", unsafe_allow_html=True)
    st.caption(f"Showing: {dd.ORIGIN_LABELS[origin]} · scenario: {scenario} · analysis backend: "
               f"{', '.join(view.agg['backends']) or 'none'} · transcription backend: "
               f"{', '.join(view.agg['asr_backends']) or 'none'}")
    if view.failed.get("total"):
        st.caption(f"Failed recordings: {dd.failed_text(view.failed)}")

# ---- cards ------------------------------------------------------------------
cards = dd.cards(view)
st.markdown("<div class='gp-stats'>" + "".join(
    f"<div class='gp-stat'><div class='n'>{html.escape(c['value'])}</div><div class='l'>{c['label']}</div>"
    f"<div class='s'>{html.escape(c['note'])}</div></div>" for c in cards) + "</div>", unsafe_allow_html=True)


def card_ids() -> None:
    with st.expander("Call ids behind the cards"):
        for c in cards:
            st.markdown(f"**{c['label']}** ({len(c['call_ids'])} calls)")
            st.text(", ".join(c["call_ids"]) or "none")


if not UI.presentation_mode:
    card_ids()


# ---- charts -----------------------------------------------------------------
def style(chart: alt.LayerChart | alt.Chart, rows: int, legend: bool = False):
    # Streamlit fits the axis and legend inside this height, so leave room for them.
    return (chart.properties(height=max(rows, 1) * 36 + 70 + (60 if legend else 0))
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=INK, titleColor=MUTED, gridColor=GRID, domainColor=GRID, tickColor=GRID,
                            labelFontSize=13, titleFontSize=12, labelLimit=260)
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="top", labelFontSize=13))


def y_axis(order: list[str]) -> alt.Y:
    return alt.Y("scenario:N", sort=order, title=None, scale=alt.Scale(domain=order, paddingInner=0.35))


def bar_chart(rows: list[dict], x_title: str, domain: list[float], fmt: str, signed: bool = False,
              ticks: list[float] | None = None):
    """Horizontal bars with a text label on every row; rows without a value get the label only."""
    order = [r["scenario"] for r in rows]
    df = pd.DataFrame([{k: r[k] for k in ("scenario", "value", "n", "label")} for r in rows])
    df["value"] = pd.to_numeric(df["value"])
    low, high = domain
    x = alt.X("value:Q", title=x_title, scale=alt.Scale(domain=domain), axis=alt.Axis(format=fmt, values=ticks or alt.Undefined))
    colour = (alt.condition(alt.datum.value < 0, alt.value(NEGATIVE), alt.value(BLUE)) if signed
              else alt.value(BLUE))
    tips = [alt.Tooltip("scenario:N"), alt.Tooltip("label:N", title="value"), alt.Tooltip("n:Q", title="calls (n)")]
    bars = alt.Chart(df.dropna(subset=["value"])).mark_bar(cornerRadiusEnd=4).encode(
        y=y_axis(order), x=x, color=colour, tooltip=tips)
    # labels sit just past the bar end (at zero for negative bars and rows with no value)
    df["at"] = df["value"].fillna(0).clip(lower=max(0.0, low), upper=high)
    text = alt.Chart(df).mark_text(align="left", dx=6, fontSize=13, color=INK).encode(
        y=y_axis(order), x=alt.X("at:Q", scale=alt.Scale(domain=domain), title=x_title), text="label:N",
        tooltip=tips)
    return style(alt.layer(bars, text), len(order))


def severity_chart(rows: list[dict], order: list[str], ranks: dict[str, int]):
    df = pd.DataFrame([{k: r[k] for k in ("scenario", "severity", "value", "n", "rank")} for r in rows])
    levels = sorted(ranks, key=ranks.get)
    colours = [SEVERITY_COLOURS[min(ranks[s], len(SEVERITY_COLOURS) - 1)] for s in levels]
    top = max(df["n"].max(), 1)
    x = alt.X("value:Q", title="calls", stack="zero", scale=alt.Scale(domain=[0, float(top) * 1.2]),
              axis=alt.Axis(format="d", tickMinStep=1))
    tips = [alt.Tooltip("scenario:N"), alt.Tooltip("severity:N", title="worst severity"),
            alt.Tooltip("value:Q", title="calls"), alt.Tooltip("n:Q", title="calls in scenario (n)")]
    bars = alt.Chart(df).mark_bar(stroke="#FFFFFF", strokeWidth=2).encode(
        y=y_axis(order), x=x, order=alt.Order("rank:Q"), tooltip=tips,
        color=alt.Color("severity:N", title="Worst severity", sort=levels,
                        scale=alt.Scale(domain=levels, range=colours)))
    # the count inside each segment, so severity is never told by colour alone
    df = df.sort_values(["scenario", "rank"])
    df["mid"] = df.groupby("scenario")["value"].cumsum() - df["value"] / 2
    df["inside"] = df.apply(lambda r: f"{r['severity'][0]} {r['value']}", axis=1)
    df["dark"] = df["rank"] <= 1
    inner = alt.Chart(df).mark_text(fontSize=12, fontWeight=600).encode(
        y=y_axis(order), x=alt.X("mid:Q"), text="inside:N", tooltip=tips,
        color=alt.condition(alt.datum.dark, alt.value("#FFFFFF"), alt.value("#0b0b0b")))
    ends = df.drop_duplicates("scenario")[["scenario", "n"]].assign(label=lambda d: "n=" + d["n"].astype(str))
    total = alt.Chart(ends).mark_text(align="left", dx=6, fontSize=13, color=INK).encode(
        y=y_axis(order), x=alt.X("n:Q"), text="label:N")
    return style(alt.layer(bars, inner, total).resolve_scale(color="independent"), len(order), legend=True)


def heading(title: str, caption: str) -> None:
    st.markdown(f"<div class='gp-h3'>{title}</div>", unsafe_allow_html=True)
    st.caption(caption)


def table(rows: list[dict]) -> None:
    """The numbers of a chart with the call ids behind each."""
    with st.expander("Numbers and call ids"):
        st.dataframe(pd.DataFrame([{
            "Scenario": r["scenario"], **({"Worst severity": r["severity"], "Calls": r["value"]}
                                          if "severity" in r else {"Shown": r["label"]}),
            "n": r["n"], "Call ids": ", ".join(r["call_ids"])} for r in rows]),
            hide_index=True, width="stretch")


def upper(rows: list[dict], fallback: float, room: float = 1.45) -> float:
    return max([r["value"] for r in rows if r["value"] is not None] + [fallback]) * room


if not view.agg["summary"]["calls_analysed"]["value"]:
    empty("No calls match these filters.")

left, right = st.columns(2, gap="large")
with left:
    rows = dd.calls_rows(view)
    heading("Calls by scenario", "What customers call about.")
    st.altair_chart(bar_chart(rows, "calls", [0, upper(rows, 1)], "d"), theme=None, width="stretch")
    table(rows)
with right:
    rows = dd.severity_rows(view)
    heading("Severity mix per scenario", "Each call is counted once, by its worst problem. "
                                         "Letters give the level (C, H, M, L), numbers the calls.")
    st.altair_chart(severity_chart(rows, [r["scenario"] for r in dd.calls_rows(view)], view.severity_ranks),
                    theme=None, width="stretch")
    table(rows)

left, right = st.columns(2, gap="large")
with left:
    rows = dd.resolution_rows(view)
    heading("Resolution rate per scenario", "Resolved on the call, of the calls with customer speech (n).")
    st.altair_chart(bar_chart(rows, "resolved on the call", [0, 1.45], ".0%", ticks=[0, .25, .5, .75, 1]),
                    theme=None, width="stretch")
    with st.expander("How the resolution rate is defined"):
        st.markdown(view.agg["resolution_definition"])
    table(rows)
with right:
    rows = dd.sentiment_rows(view)
    heading("Sentiment change per scenario", "Average end minus start, scale -2 to +2 per call. Blue is better, "
                                             "red is worse. n counts calls with sentiment.")
    st.altair_chart(bar_chart(rows, "change in sentiment", [-4, 6], "+d", signed=True,
                              ticks=[-4, -2, 0, 2, 4]), theme=None, width="stretch")
    table(rows)
    excluded = dd.excluded_from_sentiment(view)
    with st.expander(f"Calls left out of sentiment ({len(excluded)})"):
        if excluded:
            st.dataframe(pd.DataFrame(excluded), hide_index=True, width="stretch")
        else:
            st.caption("None.")

left, _ = st.columns(2, gap="large")
with left:
    rows = dd.hold_rows(view)
    heading("Average hold time per scenario", "Seconds per call, over all calls in the scenario (n).")
    st.altair_chart(bar_chart(rows, "seconds", [0, upper(rows, 10)], "d"), theme=None, width="stretch")
    table(rows)

if UI.presentation_mode:
    st.caption(dd.small_group_rule(MIN_GROUP))

# ---- drill-down -------------------------------------------------------------
st.divider()
heading("Drill-down", "The calls behind a bar. Text is redacted: from the redacted transcripts only.")
if UI.presentation_mode:
    card_ids()
a, b, c, d = st.columns(4)
levels = sorted(view.severity_ranks, key=view.severity_ranks.get)
pick_scenario = a.selectbox("Scenario", [ALL] + view.scenarios if scenario == ALL else [scenario],
                            key=f"drill_scenario_{origin}_{scenario}")
pick_severity = b.selectbox("Worst severity", [ALL] + levels, key="drill_severity")
pick_outcome = c.selectbox("Outcome", [ALL] + view.outcomes, key=f"drill_outcome_{origin}_{scenario}",
                           format_func=lambda o: o.replace("_", " "))
chosen = [None if v == ALL else v for v in (pick_scenario, pick_severity, pick_outcome)]
_, ids = dd.drill(DB, origin, *chosen, limit=0)
pages = max(1, -(-len(ids) // PAGE_SIZE))
page = d.number_input("Page", 1, pages, 1, key=f"page_{origin}_{'_'.join(map(str, chosen))}") if pages > 1 else 1
calls, ids = dd.drill(DB, origin, *chosen, limit=PAGE_SIZE, offset=(page - 1) * PAGE_SIZE)

st.markdown(f"**{len(ids)} call{'' if len(ids) == 1 else 's'}**")
if ids:
    with st.expander("All matching call ids"):
        st.text(", ".join(ids))
for call in calls:
    label = f"{call['call_id']} · {call['scenario']} · {call['worst_severity']} · {call['outcome'].replace('_', ' ')}"
    with st.expander(label):
        if mine:
            st.markdown(f'<a href="?page=result&id={html.escape(call["call_id"])}" target="_self">Open full results</a>',
                        unsafe_allow_html=True)
        # Model output is shown with st.text only: never interpreted as markdown or HTML.
        st.caption("Summary")
        st.text(wording.summary(call["scenario"], call["call_reason"]))
        st.caption("Problems")
        for p in call["problems"]:
            st.text(f"[{p['severity']}] {wording.problem(call['scenario'], p['description'])}")
        st.caption("Evidence quotes (redacted transcript)")
        for e in call["evidence"]:
            kind = e["kind"].replace("_", " ")
            ref = str(int(e["ref"]) + 1) if e["ref"].isdigit() else e["ref"]
            if not e["verified"]:          # never shown as a quote
                st.text(f"{kind} {ref}: not verified (the model's quote was not found in the transcript)")
                continue
            moment = f"segment {e['segment_id']}, {e['segment_start']:.0f} s to {e['segment_end']:.0f} s"
            st.text(f"{kind} {ref}, {moment}: \"{e['quote']}\"")

st.markdown("<div class='gp-foot'>GenAI Protos · call analytics PoC · everything runs locally</div>",
            unsafe_allow_html=True)

if UI.presentation_mode:
    with st.expander("About this data"):
        reasons = dd.warning_reasons(base)
        if reasons:
            st.markdown(f"**{dd.WARNING}**")
        for name, value in dd.about_lines(base):
            st.markdown(f"**{name}:** {value}")
        st.markdown(base.agg["resolution_definition"])
        st.markdown(f"**Small groups:** {dd.small_group_rule(MIN_GROUP)}")
