"""Demo UI: upload audio, add hotwords, watch the transcript stream in by speaker.

Run:  streamlit run app/streamlit_app.py
"""
import json
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from transcribe import AUDIO_FORMATS, transcribe_bytes  # noqa: E402

SPEAKER_COLORS = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#dc2626", "#0891b2"]


def fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


st.set_page_config(page_title="Private Transcription", page_icon="🎙️", layout="wide")
st.title("🎙️ Private Audio Transcription")
st.caption("Speaker labels and timestamps. Audio stays on our own infrastructure.")

with st.sidebar:
    st.header("Connection")
    base_url = st.text_input("Endpoint", os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1"))
    api_key = st.text_input("API key", os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev"), type="password")
    model = st.text_input("Model", os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr"))
    st.caption("Mock: :8001 · vLLM: :8000 · LiteLLM: :4000")

audio = st.file_uploader("Audio file (up to 60 minutes)", type=[e.lstrip(".") for e in AUDIO_FORMATS])
hotwords_raw = st.text_area("Hotwords (one per line or comma-separated)",
                            placeholder="Acme Corp\nDGX Spark\nKubernetes")

if audio:
    st.audio(audio)

if st.button("Transcribe", type="primary", disabled=audio is None):
    hotwords = [h.strip() for h in hotwords_raw.replace("\n", ",").split(",") if h.strip()]
    fmt = AUDIO_FORMATS[Path(audio.name).suffix.lower()]
    segments, colors = [], {}
    box = st.container()
    status = st.empty()
    status.info("Transcribing… segments appear as they're ready.")
    try:
        for seg in transcribe_bytes(audio.getvalue(), fmt, hotwords, base_url, api_key, model):
            segments.append(seg)
            color = colors.setdefault(seg["speaker"], SPEAKER_COLORS[len(colors) % len(SPEAKER_COLORS)])
            box.markdown(
                f"<span style='color:#6b7280;font-family:monospace'>"
                f"{fmt_time(seg['start'])}–{fmt_time(seg['end'])}</span> "
                f"<b style='color:{color}'>{seg['speaker']}</b>: {seg['text']}",
                unsafe_allow_html=True,
            )
        status.success(f"Done: {len(segments)} segments, {len(colors)} speakers.")
    except Exception as e:  # show connection/model errors in the UI
        status.error(f"Transcription failed: {e}")

    if segments:
        st.download_button("Download JSON", json.dumps(segments, indent=2, ensure_ascii=False),
                           file_name=f"{Path(audio.name).stem}_transcript.json", mime="application/json")
