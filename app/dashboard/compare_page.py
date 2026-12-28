"""The Redaction page: a real Spark transcript of a SYNTHETIC test call, before and after redaction.

The "before" text is unredacted, so only calls marked synthetic are ever listed. Transcript text is HTML-escaped so it
wraps and is never read as markup.
"""
import html
import json
from pathlib import Path

import streamlit as st

from call_analytics.config import REPO_ROOT

RUN = REPO_ROOT / "data" / "spark_run"


def _load(folder: Path) -> dict[str, dict]:
    docs = (json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json")))
    return {d["call_id"]: d for d in docs if d.get("synthetic") is True}


def _turns(doc: dict) -> dict[int, dict]:
    return {s["id"]: s for s in doc["segments"] if s["speaker"] is not None}   # skips [Silence] and the like


def _clock(seconds: float) -> str:
    """Minutes:seconds, as an audio player shows it: 177.26 -> "2:57.26"."""
    minutes, rest = divmod(round(seconds * 100), 6000)
    return f"{minutes}:{rest // 100:02d}.{rest % 100:02d}"


def render() -> None:
    st.markdown("""<h1 class="gp-eyebrow">Redaction</h1>
<p class="gp-lead">What the speech model on the DGX Spark wrote for a synthetic test call, and the same text after
personal details were removed. All names and numbers are invented.</p>""", unsafe_allow_html=True)
    raw, clean = _load(RUN / "restricted" / "raw"), _load(RUN / "transcripts")
    calls = {d["source"]["file_name"]: c for c, d in clean.items() if c in raw}
    if not calls:
        st.info("No redacted Spark transcripts on this machine yet. Run: "
                "python -m call_analytics --config data/spark_run/config.yaml redact")
        return

    st.info("The rules were fixed on 26 December 2026 after phone numbers, order numbers and one address got through "
            "on these calls. They were tuned on these same calls, so new recordings still need checking before real use.")
    name = st.selectbox("Call", sorted(calls))
    only_changed = st.toggle("Show only lines where something was removed", value=True)
    before, after = _turns(raw[calls[name]]), _turns(clean[calls[name]])
    st.caption(f"{sum(clean[calls[name]]['redactions'].values())} details removed in this call")

    left, right = st.columns(2)
    st.markdown("<style>.gp-turn { white-space: pre-wrap; font-size: 14px; }</style>", unsafe_allow_html=True)
    left.markdown("<div class='gp-h3'>Before</div>", unsafe_allow_html=True)
    right.markdown("<div class='gp-h3'>After</div>", unsafe_allow_html=True)
    for seg_id, turn in after.items():
        original = before[seg_id]["text"]
        if only_changed and original == turn["text"]:
            continue
        who = "Agent" if turn["speaker"] == 0 else "Customer"
        left, right = st.columns(2)
        for column, text in ((left, original), (right, turn["text"])):
            with column.container(border=True):
                st.caption(f"{who} · {_clock(turn['start'])} to {_clock(turn['end'])}")   # exactly as the model gave them
                st.markdown(f"<div class='gp-turn'>{html.escape(text)}</div>", unsafe_allow_html=True)
