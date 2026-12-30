"""Sample calls under the Transcribe page: play a SYNTHETIC test call and read what the DGX Spark wrote for it.

These are SAVED results from an earlier run, not a live transcription. The text is unredacted, so only calls marked
synthetic are ever listed.
"""
import json
from pathlib import Path

import streamlit as st

from call_analytics.add_call import saved_raw_doc
from call_analytics.config import REPO_ROOT

from results_flow import SAVED_NOTE, analyse
from transcribe_page import segment_html

RUN = REPO_ROOT / "data" / "spark_run"
WHO = {0: "Agent", 1: "Customer"}


def samples(run: Path) -> dict[str, tuple[Path, list[dict]]]:
    """File name -> (audio, turns) for every synthetic call that has both a saved transcript and its audio."""
    found = {}
    for path in (run / "restricted" / "raw").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        name = doc["source"]["file_name"]
        audio = run / "incoming" / name
        if doc.get("synthetic") is True and audio.is_file():
            turns = [{**s, "speaker": WHO.get(s["speaker"], s["speaker"])}
                     for s in doc["segments"] if s["speaker"] is not None]     # skips [Silence] and the like
            found[name] = (audio, turns)
    return dict(sorted(found.items()))


def render(cfg=None) -> None:
    calls = samples(RUN)
    if not calls:          # another machine: the saved results are not in the repository
        return
    st.divider()
    st.markdown("<div class='gp-h3'>Or try a sample call</div>"
                "<div class='gp-sub'>Saved results from the speech model on the DGX Spark, not a live "
                "transcription. The calls are synthetic: all names and numbers are invented.</div>",
                unsafe_allow_html=True)
    name = st.selectbox("Sample call", list(calls), index=None, placeholder="Choose a sample call")
    if not name:
        return
    audio, turns = calls[name]
    st.audio(str(audio))
    styles: dict = {}
    with st.container(height=420):
        for turn in turns:
            st.markdown(segment_html(turn, styles.setdefault(turn["speaker"], len(styles))), unsafe_allow_html=True)
    if cfg is not None:
        if st.button("Analyse this call  →", type="primary", key=f"analyse_{name}"):
            analyse(cfg, lambda: saved_raw_doc(RUN, name), audio.read_bytes(), SAVED_NOTE)
