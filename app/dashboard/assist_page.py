"""The Agent assist page: a support agent types the customer's question and gets APPROVED solutions only.

Stored text is shown with st.text (never markdown or HTML); the only HTML is links built from call ids.
"""
import html

import streamlit as st

from call_analytics import assist
from call_analytics import knowledge as kn

import chat_page


def _sources(it: dict) -> None:
    links = [chat_page.link(c) for c in sorted({s["call_id"] for s in it["sources"]})]
    st.markdown("Calls behind this: " + " · ".join(links), unsafe_allow_html=True)


def _show(rows: list[dict], kinds, mark_drafts: bool = False) -> bool:
    mine = [r for kind in kinds for r in rows if r["kind"] == kind]
    for it in mine:
        with st.container(border=True):
            draft = " · draft, not reviewed" if mark_drafts and it["status"] != "approved" else ""
            st.caption(kn.KIND_TITLES[it["kind"]] + draft)
            st.text(it["text"])
            _sources(it)
    return bool(mine)


def render(cfg, analytics_db, knowledge_db, origin: str) -> None:
    st.markdown("""<h1 class="gp-eyebrow">Agent assist</h1>
<p class="gp-lead">Type what the customer is asking. You only see solutions a reviewer has approved. If there is none,
pass the question to your team lead. Do not promise a refund or a policy that is not written here.</p>""",
                unsafe_allow_html=True)
    names = assist.scenarios(analytics_db)
    question = st.text_input("Customer's question", max_chars=500,
                             placeholder="For example: I was charged twice this month")
    found = assist.match_scenario(question, names) if question else None
    if question:
        st.caption(f"Matched scenario: {assist.label(found)}" if found else "No scenario matched. Choose one below.")
    # a new question resets the picker to its own match, so an old choice is never carried over
    options = list(names)
    scenario = st.selectbox("Scenario", options, format_func=assist.label, index=options.index(found) if found else None,
                            key=f"assist_scenario_{question}", placeholder="Choose a scenario")
    if not scenario:
        return

    rows = assist.readable(assist.scenario_items(knowledge_db, origin, scenario, approved_only=False))
    approved = [r for r in rows if r["status"] == "approved"]
    st.markdown("<div class='gp-h3'>Approved answer</div>", unsafe_allow_html=True)
    if assist.has_answer(approved):
        _show(approved, assist.ANSWER_KINDS)
    else:
        st.warning("No approved answer for this scenario. Pass the question to your team lead.")
        st.markdown('Items are approved on the <a href="?page=knowledge" target="_self">Knowledge</a> page.',
                    unsafe_allow_html=True)

    if st.toggle("Generate training insight", key=f"insight_{scenario}"):
        example = assist.example_conversation(analytics_db, origin, scenario)
        st.download_button("Download training insight", assist.insight_markdown(scenario, rows, example),
                           file_name=f"{kn.slug(scenario)}_insight.md", mime="text/markdown", on_click="ignore")
        for title, kinds in assist.INSIGHT_SECTIONS:
            st.markdown(f"<div class='gp-h3'>{html.escape(title)}</div>", unsafe_allow_html=True)
            if not _show(rows, kinds, mark_drafts=True):
                st.caption("Nothing yet.")
        st.markdown("<div class='gp-h3'>Example conversation</div>", unsafe_allow_html=True)
        if example:
            st.markdown("Redacted transcript of " + chat_page.link(example["call_id"])
                        + (" (first part)" if example["cut"] else ""), unsafe_allow_html=True)
            st.text("\n".join(f"{who}: {text}" for who, text in example["lines"]))
        else:
            st.caption("No resolved call for this scenario.")
