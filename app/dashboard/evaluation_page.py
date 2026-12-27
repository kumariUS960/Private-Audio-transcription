"""The Evaluation page: what has been measured, and what has not.

Word error rates are worked out from the saved Spark transcripts with eval/evaluate.py, silence markers left out.
Only scores are shown, never transcript text. The other figures were measured separately and are typed in here.
"""
import json
import re
import sys
from pathlib import Path

import streamlit as st
import yaml

from call_analytics import retrieval
from call_analytics.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "eval"))
import evaluate  # noqa: E402

RUN = REPO_ROOT / "data" / "spark_run"
TAG = re.compile(r"\s*\[[^\]]*\]\s*")   # "[Silence]" and the like are not spoken words


def score(run: Path, scripts: Path) -> list[dict]:
    """One row per synthetic call that has both a saved transcript and the script its audio was made from."""
    rows = []
    for path in (run / "restricted" / "raw").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        name = Path(doc["source"]["file_name"]).stem
        script = scripts / f"{name}.json"
        if doc.get("synthetic") is not True or not script.is_file():
            continue
        ref = json.loads(script.read_text(encoding="utf-8"))["segments"]
        hyp = [s for s in doc["segments"] if not TAG.fullmatch(s["text"])]
        wer, cpwer = evaluate.wer(ref, hyp), evaluate.cpwer(ref, hyp)
        rows.append({"call": name, "words": wer["ref_words"], "errors": wer["errors"],
                     "wer": wer["wer"], "cpwer": cpwer["cpwer"]})
    return sorted(rows, key=lambda r: r["call"])


@st.cache_data(show_spinner="Scoring the saved transcripts...")
def _scores() -> list[dict]:
    return score(RUN, REPO_ROOT / "fixtures" / "transcripts")


@st.cache_data(show_spinner="Testing the call search...")
def _retrieval() -> list[dict]:
    """The same test questions on the scripts, the model's transcripts and the redacted copies of the same calls."""
    asr = retrieval.load(RUN / "restricted" / "raw")
    if not asr:
        return []
    questions = yaml.safe_load((REPO_ROOT / "fixtures" / "retrieval_questions.yaml").read_text(encoding="utf-8"))
    out = []
    for label, docs in (("Original scripts", retrieval.load(REPO_ROOT / "fixtures" / "transcripts", set(asr))),
                        ("Speech model transcripts", asr),
                        ("Redacted transcripts", retrieval.load(RUN / "transcripts", set(asr)))):
        if set(docs) == set(asr):       # compare only like with like
            out.append({"searched": label, **retrieval.evaluate(docs, questions)})
    return out


def _search_section() -> None:
    _heading("Call search (the retrieval step of RAG)")
    rows = _retrieval()
    if not rows:
        st.info("The saved transcripts are not on this machine, so the search cannot be tested.")
        return
    st.table([{"Searched": r["searched"], "Right call first": f"{r['hit1']:.0%}",
               "Right calls in top 3": f"{r['recall3']:.0%}", "MRR": f"{r['mrr']:.2f}",
               "Refused when no answer": f"{r['refused']} of {r['unanswerable']}"} for r in rows])
    st.caption(f"{rows[0]['questions']} questions with an answer and {rows[0]['unanswerable']} without, on 11 "
               "synthetic calls with keyword search (BM25). This is a small, easy test: read it as an early sign. "
               "No answer is written by a model yet, so faithfulness and answer relevance are not measured.")
    question = st.text_input("Ask the calls", placeholder="Internet connection keeps dropping")
    docs = retrieval.load(RUN / "transcripts")     # redacted copies only
    if question and docs:
        hits = retrieval.Index(docs).search(question, top=3)
        if not hits:
            st.warning("No call covers this, so there is no answer to show.")
        for hit in hits:
            with st.container(border=True):
                st.caption(f"Evidence from call {hit['call']}")
                st.text(hit["text"])


def _heading(text: str) -> None:
    st.markdown(f"<div class='gp-h3'>{text}</div>", unsafe_allow_html=True)


def render() -> None:
    st.markdown("""<h1 class="gp-eyebrow">Evaluation</h1>
<p class="gp-lead">How well each part works so far, measured on synthetic calls only. Real calls may score
differently.</p>""", unsafe_allow_html=True)

    _heading("Transcription accuracy")
    rows = _scores()
    if not rows:
        st.info("The saved Spark transcripts are not on this machine, so there is nothing to score.")
    else:
        a, b, c = st.columns(3)
        a.metric("Average word error rate", f"{sum(r['wer'] for r in rows) / len(rows):.1%}")
        b.metric("Speaker-aware error (cpWER)", f"{sum(r['cpwer'] for r in rows) / len(rows):.1%}")
        c.metric("Calls scored", f"{len(rows)} of 12")
        st.bar_chart({"call": [r["call"] for r in rows], "word error rate %": [round(100 * r["wer"], 1) for r in rows]},
                     x="call", y="word error rate %", height=260)
        st.table([{"Call": r["call"], "Words": r["words"], "Word errors": r["errors"],
                   "WER": f"{r['wer']:.1%}", "cpWER": f"{r['cpwer']:.1%}"} for r in rows])
        st.caption("Lower is better. Capitals and punctuation are ignored; silence markers are left out. "
                   "Numbers written as digits instead of words count as errors.")

    _search_section()

    _heading("Redaction, on the test scripts")
    a, b, c = st.columns(3)
    a.metric("Planted details removed", "114 of 114")
    b.metric("Given the right label", "113 of 114")
    c.metric("Wrongly removed", "0 of 98")
    st.caption("Measured 26 December 2026 with python -m call_analytics redaction-report. Rules were also tuned "
               "on 11 transcribed calls, so new recordings still need checking.")

    _heading("Speed")
    st.metric("Real-time factor", "0.86")
    st.caption("Processing time divided by audio length, on 5 calls in one run on the DGX Spark. Below 1 is faster "
               "than real time. Later runs on the shared machine were slower and were not measured the same way.")

    _heading("Not measured yet")
    st.table([{"Measure": m, "Why not": why} for m, why in (
        ("Speaker timing (DER)", "The test audio does not follow the script's timestamps"),
        ("Scenario, severity, outcome, sentiment accuracy", "No real text model is connected"),
        ("Chat answer accuracy", "No real text model is connected"),
        ("Usefulness of training material", "Needs real drafts and human reviewers"),
        ("Anything on real customer calls", "Needs written compliance approval"),
    )])
