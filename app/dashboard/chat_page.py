"""The Chat page and the call view of the call analytics dashboard (M8).

Both are reached with query parameters (?page=chat, ?call=<id>&seg=<n>) so the page keeps its single
header and, in presentation mode, no sidebar. Everything shown from the model or from transcripts goes
through st.text (never markdown or HTML); the only HTML here is links built from call ids that match the
call id pattern.

Chat answers come from call_analytics.chat.ask: refusals before any model call, fixed read-only queries,
errors reduced by the central sanitiser (call_analytics/safe.py). Unverified evidence is never shown.
With no chat model (not set up, or it fails), the page shows matching lines from the redacted transcripts
instead (call_analytics.retrieval), after the same refusal rules. No answer is written then.
"""
import html
import re
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from call_analytics import add_call
from call_analytics import aggregates as ag
from call_analytics import chat as chat_mod
from call_analytics import retrieval
from call_analytics import wording
from call_analytics.chat_tools import CALL_ID, ChatTools, product_names
from call_analytics.db import NoDatabase, connect_readonly
from call_analytics.llm import LLMError
from call_analytics.safe import safe_error

MAX_LINKS = 60
FALLBACK_QUESTIONS = ["What do customers call about?"]
SEARCH_QUESTIONS = ["Internet connection keeps dropping", "I was charged twice", "My order is late",
                    "I want to cancel my plan", "I cannot log in to my account", "Where is my refund"]
NO_MATCH = "No call covers this, so there is nothing to show. Counts and rates are on the Dashboard."


def link(call_id: str, seg: int | None = None, label: str | None = None) -> str:
    """An HTML link to the call view, in a new tab so the chat answer stays where it is."""
    if not CALL_ID.match(call_id):
        return ""
    query = f"?call={call_id}" + (f"&seg={int(seg)}" if seg is not None else "")
    return f'<a href="{query}" target="_blank" rel="noopener">{html.escape(label or call_id)}</a>'


def _fill(question: str) -> None:
    """A suggested question goes into the box; it is answered when the user presses Enter."""
    st.session_state["chat_text"] = question
    for key in ("chat_answer", "chat_hits", "chat_question"):
        st.session_state.pop(key, None)
    st.session_state["chat_focus"] = st.session_state["chat_focus_count"] = st.session_state.get("chat_focus_count", 0) + 1


def _focus_box(count: int) -> None:
    """Puts the cursor in the question box, so Enter sends the question. count makes each run new."""
    components.html(f"""<script>/* {count} */
const box = window.parent.document.querySelector('input[aria-label="Your question"]');
if (box) {{ box.focus(); box.setSelectionRange(box.value.length, box.value.length); }}
</script>""", height=0)


def question_buttons(questions: list[str]) -> None:
    st.markdown("<style>.stButton button { height: auto; min-height: 44px; } "
                ".stButton button p { white-space: normal; }</style>", unsafe_allow_html=True)
    cols = st.columns(3)
    for i, q in enumerate(questions):
        cols[i % 3].button(q, key=f"suggest_{i}", width="stretch", on_click=_fill, args=(q,))


@st.cache_resource(show_spinner="Reading the calls", max_entries=4)
def _index(db: str, origin: str, modified: float) -> retrieval.Index:
    """modified: the database's time stamp, so a reload of the data rebuilds the index."""
    conn = connect_readonly(Path(db))
    try:
        return retrieval.Index(retrieval.from_db(conn, origin))
    finally:
        conn.close()


def show_hits(hits: list[dict]) -> None:
    st.markdown("<div class='gp-h3'>Matching lines from past calls</div>", unsafe_allow_html=True)
    st.caption("Question: " + st.session_state.get("chat_question", ""))
    if not hits:
        st.warning(NO_MATCH)
    for hit in hits:
        with st.container(border=True):
            st.markdown(link(hit["call"], label="Open call " + hit["call"]), unsafe_allow_html=True)
            st.text(hit["text"])                           # redacted transcript: never markdown or HTML


def show_groups(groups: list[dict]) -> None:
    """One button per topic and severity; the picked one is highlighted and its calls are listed."""
    st.markdown("**Click a group to see its calls**")
    by_label = {f"{g['scenario']} · {g['severity']} ({len(g['call_ids'])})": g for g in groups}
    pick = st.pills("Groups", list(by_label), key="chat_group_" + st.session_state.get("chat_question", ""),
                    label_visibility="collapsed")
    if pick:
        ids = sorted(by_label[pick]["call_ids"])
        st.markdown("<div style='border-left:4px solid #1F5BF0;padding:8px 12px;background:#EEF4FF'>"
                    f"<b>{html.escape(pick.rsplit(' (', 1)[0])}: {len(ids)} call{'' if len(ids) == 1 else 's'}</b><br>"
                    + " · ".join(link(i) for i in ids) + "</div>", unsafe_allow_html=True)


def show_answer(answer: chat_mod.ChatAnswer, groups: list[dict] | None = None) -> None:
    st.text(answer.text)                                   # model text: never markdown or HTML
    if answer.status != "answered":
        return
    st.caption(answer.footer(ids=False).replace("\n", " "))
    if groups:
        show_groups(groups)
    if answer.cites:
        st.markdown("**Where it is said**")
        rows = [f"{link(c['call_id'], c['segment_id'], c['call_id'])} · segment {int(c['segment_id'])}, "
                f"{c['start']:.0f} s to {c['end']:.0f} s" for c in answer.cites[:MAX_LINKS]]
        st.markdown("<br>".join(rows), unsafe_allow_html=True)
    if answer.call_ids:
        st.markdown(f"**Calls behind this answer** ({len(answer.call_ids)})")
        with st.expander("Show the call numbers"):
            st.markdown(" · ".join(link(i) for i in answer.call_ids), unsafe_allow_html=True)
    with st.expander("How this was answered"):
        st.text(f"Function: {answer.function}\nArguments: {answer.arguments}")


def render_chat(cfg, db, origin: str, min_group: int, presentation: bool) -> None:
    try:
        llm, why_no_model = chat_mod.make_llm(cfg), None
    except LLMError as e:                                  # no chat key: say how to fix it, never use another key
        llm, why_no_model = None, safe_error(e)
    # with chat.stand_in, keyword rules answer when no model is connected; the numbers still come from the queries
    stand_in = add_call.stand_in_llm(cfg) if cfg.get("chat.stand_in", False) else None
    how = ("Ask about the calls in plain words. Answers come from fixed read-only queries over the analytics data, "
           "with the calls behind them." if llm or stand_in else
           "Search past calls in plain words and read what was said, with a link to each call.")
    st.markdown(f"""<h1 class="gp-eyebrow">Ask the data</h1>
<p class="gp-lead">{how} Overall insights only: no agent is named, ranked or compared, and no customer is
looked up.</p>""", unsafe_allow_html=True)
    try:
        tools = ChatTools(db, origin, min_group, products=product_names(cfg))
    except (NoDatabase, ValueError) as e:
        st.markdown(f"<div class='gp-empty'>The chat is not available: {html.escape(safe_error(e))}</div>",
                    unsafe_allow_html=True)
        return
    if stand_in is not None:
        if llm is None:
            st.info("No AI chat model is connected yet. A stand-in that follows keyword rules picks the query, so "
                    "simple wording works best. The numbers come from the 102 sample calls, not from your uploads.")
        questions = list(cfg.get("chat.suggested_questions", FALLBACK_QUESTIONS))
    elif llm is None:
        st.info("No chat model is connected yet, so this page searches past calls and shows the matching lines. "
                "It does not write an answer or work out counts.")
        with st.expander("Why the chat model is not connected"):
            st.text(f"The chat is not set up: {why_no_model}")
        questions = SEARCH_QUESTIONS
    else:
        questions = list(cfg.get("chat.suggested_questions", FALLBACK_QUESTIONS))
    question_buttons(questions)
    with st.form("ask", clear_on_submit=False):
        typed = st.text_input("Your question", max_chars=chat_mod.MAX_QUESTION_CHARS, key="chat_text")
        sent = st.form_submit_button("Ask")
    question = typed if sent else None
    focus = st.session_state.pop("chat_focus", None)
    if focus:
        _focus_box(focus)
    try:
        if question:
            answer, hits = None, None
            if llm is not None or stand_in is not None:
                with st.spinner("Looking at the calls"):
                    answer = chat_mod.ask(question, tools, llm or stand_in)
                    if llm is not None and stand_in is not None and answer.status == "error":     # model down
                        answer = chat_mod.ask(question, tools, stand_in)
            elif chat_mod.refusal_reason(question, tools.known_names):      # same rules as with a model
                answer = chat_mod.ChatAnswer("refused", chat_mod.REFUSAL_TEXT, min_group_size=min_group)
            if answer is None or answer.status == "error" or (stand_in and answer.status == "cannot_answer"):
                if not chat_mod.refusal_reason(question, tools.known_names):
                    hits = _index(str(db), origin, Path(db).stat().st_mtime).search(question, top=3)
            st.session_state["chat_answer"], st.session_state["chat_hits"] = answer, hits
            st.session_state["chat_question"] = question
    finally:
        tools.close()
    answer = st.session_state.get("chat_answer")
    if answer is not None:
        st.markdown("<div class='gp-h3'>Answer</div>", unsafe_allow_html=True)
        st.caption("Question: " + st.session_state.get("chat_question", ""))
        groups = None
        if answer.status == "answered" and answer.function == "top_problems":
            tools = ChatTools(db, origin, min_group, products=product_names(cfg))
            try:
                groups = tools.problem_groups(answer.arguments)
            finally:
                tools.close()
        show_answer(answer, groups)
    if st.session_state.get("chat_hits") or (answer is None and st.session_state.get("chat_hits") is not None):
        show_hits(st.session_state["chat_hits"])


def render_call(db, call_id: str, seg: int | None, origin: str | None) -> None:
    """One call's redacted transcript with the cited segment highlighted. origin: required origin (presentation
    mode) or None."""
    st.markdown('<h1 class="gp-eyebrow">Call</h1>', unsafe_allow_html=True)
    if not CALL_ID.match(call_id or ""):
        st.markdown("<div class='gp-empty'>That is not a call id.</div>", unsafe_allow_html=True)
        return
    try:
        conn = connect_readonly(db)
    except NoDatabase:
        st.markdown("<div class='gp-empty'>No analytics database yet.</div>", unsafe_allow_html=True)
        return
    try:
        row = conn.execute("SELECT c.origin, a.scenario, a.worst_severity, a.outcome, a.call_reason FROM calls c "
                           "JOIN call_analysis a ON a.call_id = c.call_id WHERE c.call_id=?", (call_id,)).fetchone()
        if row is None or (origin and row["origin"] != origin):
            st.markdown("<div class='gp-empty'>No call with that id in this data.</div>", unsafe_allow_html=True)
            return
        detail = ag.call_detail(conn, call_id)
        segments = ag.call_segments(conn, call_id)
    finally:
        conn.close()
    st.markdown(f"**{call_id}** · {html.escape(row['scenario'])} · {row['worst_severity']} · "
                f"{str(row['outcome']).replace('_', ' ')}")
    st.caption("Summary")
    st.text(wording.summary(row["scenario"], row["call_reason"]))
    st.caption("Problems")
    for p in detail["problems"]:
        st.text(f"[{p['severity']}] {wording.problem(row['scenario'], p['description'])}")
    st.caption("Evidence quotes (redacted transcript)")
    shown = 0
    for e in detail["evidence"]:
        if not e["verified"]:                              # never shown as a quote
            continue
        shown += 1
        st.text(f"segment {e['segment_id']}, {e['segment_start']:.0f} s to {e['segment_end']:.0f} s: \"{e['quote']}\"")
    if not shown:
        st.text("No verified evidence for this call.")
    st.markdown("<div class='gp-h3'>Redacted transcript</div>", unsafe_allow_html=True)
    for s in segments:
        who = s["role"] or "tag"
        line = f"[{s['id']}] {s['start']:.0f} s  {who}: {s['text']}"
        if seg is not None and s["id"] == seg:
            st.markdown("<div style='border-left:4px solid #1F5BF0;padding-left:10px;background:#EEF4FF'>"
                        "<b>Cited segment</b></div>", unsafe_allow_html=True)
            st.text(line)
        else:
            st.text(line)
