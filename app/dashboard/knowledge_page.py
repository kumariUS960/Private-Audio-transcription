"""The Knowledge page (M9): training material per scenario, with the calls behind each item and a review status.

One card per scenario. Item text is shown with st.text (never markdown or HTML); the only HTML is links built from
call ids that match the call id pattern. Approve and unapprove call knowledge.set_status, the one validated write.
"""
import html

import streamlit as st

from call_analytics import knowledge as kn
from call_analytics.db import NoDatabase
from call_analytics.safe import safe_error

import chat_page

ALL = "All"


def _change(path, item_id: int, status: str) -> None:
    try:
        kn.set_status(path, item_id, status, st.session_state.get("reviewer_label", ""))
        st.session_state.pop("knowledge_error", None)
    except kn.KnowledgeError as e:
        st.session_state["knowledge_error"] = safe_error(e)


def _item(path, it: dict, last: dict | None) -> None:
    with st.container(border=True):
        head, action = st.columns([5, 1], vertical_alignment="center")
        head.caption(f"{kn.KIND_TITLES[it['kind']]} · {it['status']} · {it['source_call_count']} "
                     f"call{'' if it['source_call_count'] == 1 else 's'}")
        if it["status"] == "draft":
            action.button("Approve", key=f"approve_{it['id']}", on_click=_change, args=(path, it["id"], "approved"), width="stretch")
        else:
            action.button("Unapprove", key=f"unapprove_{it['id']}", on_click=_change, args=(path, it["id"], "draft"), width="stretch")
        st.text(it["text"])
        if last:
            st.text(f"Last review: {last['action']} by {last['reviewer']} on {last['at'][:10]}")
        quoted = {(s["call_id"], s["segment_id"]) for s in it["sources"] if s["segment_id"] is not None}
        links = [chat_page.link(c, seg, f"{c} · segment {seg}") for c, seg in sorted(quoted)]
        links += [chat_page.link(c) for c in sorted({s["call_id"] for s in it["sources"]} - {c for c, _ in quoted})]
        st.markdown("Calls behind this: " + " · ".join(links), unsafe_allow_html=True)


def render(cfg, analytics_db, knowledge_db, origin: str, min_group: int) -> None:
    st.markdown("""<h1 class="gp-eyebrow">Knowledge</h1>
<p class="gp-lead">Training material built from the analysed calls, one card per scenario. Every item lists the calls
behind it and stays a draft until a reviewer approves it. It describes steps and patterns: no agent is named, scored
or ranked.</p>""", unsafe_allow_html=True)
    try:
        counts = kn.scenario_counts(analytics_db, origin, min_group)
    except NoDatabase:
        counts = []
    try:
        conn = kn.open_readonly(knowledge_db)
    except kn.NoKnowledge:
        st.markdown("<div class='gp-empty'>No knowledge base yet.<br>Build it with: "
                    "<b>python -m call_analytics build-knowledge</b></div>", unsafe_allow_html=True)
        return
    try:
        rows = kn.items(conn, origin)
        log = kn.approval_log(conn)
    finally:
        conn.close()
    if st.session_state.get("knowledge_error"):
        st.error(st.session_state["knowledge_error"])
    st.text_input("Your reviewer label (needed to approve or unapprove)", key="reviewer_label",
                  max_chars=kn.MAX_REVIEWER, placeholder="For example: team lead, initials")
    pick = st.selectbox("Show", [ALL, "Drafts", "Approved"], key="knowledge_filter")
    want = {"Drafts": "draft", "Approved": "approved"}.get(pick)
    for c in counts:
        mine = [r for r in rows if r["scenario"] == c["scenario"]]
        shown = [r for r in mine if not want or r["status"] == want]
        with st.container(border=True):
            approved = sum(r["status"] == "approved" for r in mine)
            st.markdown(f"<div class='gp-h3'>{html.escape(c['scenario'])}</div>", unsafe_allow_html=True)
            if not c["enough"]:
                st.caption(f"Not enough calls yet: {c['calls']} call{'' if c['calls'] == 1 else 's'}, at least {min_group} needed.")
                continue
            st.caption(f"{c['calls']} calls · {len(mine)} items · {approved} approved · {len(mine) - approved} draft")
            if not mine:
                st.caption("No items yet. Build them with: python -m call_analytics build-knowledge")
            for it in shown:
                _item(knowledge_db, it, log.get(it["id"]))
