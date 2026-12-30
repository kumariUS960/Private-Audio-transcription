"""From a recording to its results: upload, then redaction and analysis, then the results page."""
import hashlib
import json
import os
import sys
from pathlib import Path

import streamlit as st

from call_analytics import add_call as ac
from call_analytics import aggregates as ag
from call_analytics.config import REPO_ROOT
from call_analytics.db import NoDatabase, connect_readonly
from call_analytics.safe import safe_error

import chat_page

for folder in ("client", "app"):          # the speech model client and the hotword picker
    sys.path.insert(0, str(REPO_ROOT / folder))

from exports import to_docx  # noqa: E402
from hotword_picker import load_terms, pick  # noqa: E402
from transcribe import AUDIO_FORMATS, loop_buffer_setting, transcribe_bytes  # noqa: E402

RUN = REPO_ROOT / "data" / "spark_run"
SAVED_NOTE = ("This recording was transcribed earlier by the speech model on the DGX Spark. That saved transcript "
              "was used; it is not a live transcription.")


def saved_doc(audio: bytes, run: Path = RUN) -> dict | None:
    """The saved transcript of exactly this audio (a synthetic sample), or None."""
    digest = hashlib.sha256(audio).hexdigest()
    for path in (run / "restricted" / "raw").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("synthetic") is True and doc["source"].get("sha256") == digest:
            return doc
    return None


def analyse(cfg, make_doc, audio: bytes, note: str) -> None:
    """Redact and analyse the transcript make_doc() returns, then move to its results page."""
    try:
        with st.spinner("Hiding personal details and studying the call…"):
            result = ac.add_call(cfg, make_doc())
    except Exception as e:  # show what failed, keep the page
        st.error(f"Could not analyse the call: {safe_error(e)}")
        return
    st.session_state["result"] = {**result, "audio": audio, "note": note}
    st.query_params.from_dict({"page": "result", "id": result["call_id"]})
    st.rerun()


class Upload:
    """What the Transcribe page does with a recording."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg

    def saved(self, audio: bytes) -> dict | None:
        return saved_doc(audio)

    def from_saved(self, doc: dict, audio: bytes) -> None:
        analyse(self.cfg, lambda: doc, audio, SAVED_NOTE)

    def done(self, name: str, audio: bytes, segments: list[dict]) -> None:
        first = segments[0]["speaker"]
        analyse(self.cfg, lambda: ac.build_doc(self.cfg, segments, name, audio, first,
                                               os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr")),
                audio, "The first speaker is taken to be the agent.")


def transcribe(audio: bytes, fmt: str) -> list[dict]:
    """Transcribe a new recording; a second pass uses the company terms heard in the first."""
    def run(hotwords: list[str]) -> list[dict]:
        return list(transcribe_bytes(audio, fmt, hotwords, os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1"),
                                     os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev"),
                                     os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr"),
                                     loop_buffer=loop_buffer_setting()))

    first = run([])
    words = pick(" ".join(s["text"] for s in first), load_terms())
    return run(words) if words else first


def upload_box(cfg) -> None:
    """Upload a recording and go to its results."""
    audio = st.file_uploader("Recording (WAV, MP3, FLAC, M4A or OGG). Test recordings only.",
                             type=[e.lstrip(".") for e in AUDIO_FORMATS], key="dash_audio")
    if audio:
        st.audio(audio)
    if not st.button("Analyse  →", type="primary", disabled=audio is None, key="dash_analyse"):
        return
    data = audio.getvalue()
    saved = saved_doc(data)
    if saved:          # a known sample recording: no speech model needed
        analyse(cfg, lambda: saved, data, SAVED_NOTE)
        return
    try:
        with st.spinner("Transcribing…"):
            segments = transcribe(data, AUDIO_FORMATS[Path(audio.name).suffix.lower()])
    except Exception as e:
        st.error("This recording could not be transcribed. A new recording needs the speech model, which is not "
                 f"running. ({safe_error(e)})")
        return
    if not segments:
        st.error("No speech was found in this recording.")
        return
    Upload(cfg).done(audio.name, data, segments)


def word_document(cfg, call_id: str) -> bytes | None:
    """The stored (redacted) transcript of one call as a Word file, or None if there is no such call."""
    try:
        conn = connect_readonly(ac.db_path(cfg))
    except NoDatabase:
        return None
    try:
        segments = ag.call_segments(conn, call_id)
    finally:
        conn.close()
    if not segments:
        return None
    return to_docx([{**s, "speaker": (s["role"] or "tag").capitalize()} for s in segments], call_id)


def render_result(cfg) -> None:
    """The results for one call added on the Dashboard."""
    call_id = st.query_params.get("id") or ""
    result = st.session_state.get("result") or {}
    if result.get("call_id") == call_id:
        if result["note"]:
            st.info(result["note"])
        st.audio(result["audio"])
        st.caption(f"{result['removed']} personal details hidden.")
        if result["backend"] == "mock-llm":
            st.caption("Topic, severity and result come from a stand-in (mock) model, not real AI.")
    st.markdown('<a href="?page=dashboard" target="_self">Back to the Dashboard</a>', unsafe_allow_html=True)
    document = word_document(cfg, call_id)
    if document:
        st.download_button("Download as Word", document, file_name=f"{call_id}_transcript.docx", on_click="ignore",
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    chat_page.render_call(ac.db_path(cfg), call_id, None, None)
