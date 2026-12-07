"""Demo UI: upload audio, add hotwords, watch the transcript stream in by speaker.

Styled to the GenAI Protos brand guidelines (theme in .streamlit/config.toml,
extra styles in app/brand.css, logo in app/assets/).

Run from the repo root:  streamlit run app/streamlit_app.py
"""
import base64
import html
import os
import sys
import time
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ASSETS = APP_DIR / "assets"
sys.path.insert(0, str(APP_DIR.parent / "client"))
from transcribe import AUDIO_FORMATS, loop_buffer_setting, transcribe_bytes  # noqa: E402
from exports import EXPORTERS, MIME as EXPORT_MIME  # noqa: E402

SPEAKER_STYLES = 6  # number of brand speaker tag styles (.gp-spk.c0 to .c5 in brand.css)


def fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def logo_data_uri(name: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ASSETS / name).read_bytes()).decode()


def status_box(kind: str, text: str) -> str:
    """kind: info | success | error (brand status colours)."""
    return f"<div class='gp-status {kind}'>{html.escape(text)}</div>"


def segment_html(seg: dict, style_idx: int) -> str:
    # Model output is escaped before it goes into HTML.
    return (
        "<div class='gp-seg'><div class='gp-seg-meta'>"
        f"<span class='gp-spk c{style_idx}'>{html.escape(seg['speaker'])}</span>"
        f"<span class='gp-ts'>{fmt_time(seg['start'])} – {fmt_time(seg['end'])}</span>"
        f"</div><div class='gp-seg-text'>{html.escape(seg['text'])}</div></div>"
    )


def stats_html(segments: list, speakers: int, seconds: float) -> str:
    covered = max((s["end"] for s in segments), default=0.0)
    items = [(len(segments), "Segments"), (speakers, "Speakers"),
             (fmt_time(covered), "Audio covered"), (f"{seconds:.1f} s", "Processing time")]
    cells = "".join(f"<div class='gp-stat'><div class='n'>{n}</div><div class='l'>{label}</div></div>"
                    for n, label in items)
    return f"<div class='gp-stats'>{cells}</div>"


st.set_page_config(page_title="Private Audio Transcription | GenAI Protos",
                   page_icon=str(ASSETS / "favicon.png"), layout="wide")
st.markdown(f"<style>{(APP_DIR / 'brand.css').read_text()}</style>", unsafe_allow_html=True)

# ---- top bar + hero ---------------------------------------------------------
st.markdown(
    f"""
    <div class="gp-nav">
      <img src="{logo_data_uri('genai_protos_logo.png')}" alt="genai protos">
      <span class="gp-pill"><span class="dot"></span>Private by design</span>
    </div>
    <div class="gp-eyebrow">Private audio intelligence</div>
    <h1 class="gp-h1">Private Audio Transcription</h1>
    <p class="gp-lead">Long recordings turned into structured transcripts: who spoke, when, and what
    they said. Audio is processed on our own infrastructure and never sent to a public service.</p>
    """,
    unsafe_allow_html=True,
)

# ---- sidebar: connection -----------------------------------------------------
with st.sidebar:
    st.markdown("<div class='gp-h3'>Connection</div>"
                "<div class='gp-sub'>Mock :8001 · vLLM :8000 · LiteLLM :4000</div>",
                unsafe_allow_html=True)
    base_url = st.text_input("Endpoint", os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1"))
    api_key = st.text_input("API key", os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev"), type="password")
    model = st.text_input("Model", os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr"))
    try:
        default_buffer = loop_buffer_setting()
    except ValueError as e:  # bad TRANSCRIBE_LOOP_BUFFER: say so, keep the page usable
        st.warning(str(e))
        default_buffer = loop_buffer_setting(150)
    loop_buffer = st.number_input(
        "Loop-check buffer (characters)", min_value=0, max_value=2000, step=50,
        value=default_buffer,
        help="A segment is shown once the model has written this many characters after it, "
             "so a repetition loop can be caught first. Lower shows segments sooner. "
             "Microsoft's client uses 400.")

# ---- main: input (left) and transcript (right) --------------------------------
left, right = st.columns([5, 7], gap="large")

with left:
    st.markdown("<div class='gp-h3'>Recording</div>"
                "<div class='gp-sub'>WAV, MP3, FLAC, M4A or OGG, up to 60 minutes.</div>",
                unsafe_allow_html=True)
    audio = st.file_uploader("Audio file", type=[e.lstrip(".") for e in AUDIO_FORMATS],
                             label_visibility="collapsed")
    if audio:
        st.audio(audio)
    hotwords_raw = st.text_area("Hotwords", height=110,
                                placeholder="Acme Corp\nDGX Spark\nKubernetes",
                                help="Names and terms the model should spell exactly. One per line or comma-separated.")
    run = st.button("Transcribe  →", type="primary", disabled=audio is None, use_container_width=True)

with right:
    st.markdown("<div class='gp-h3'>Transcript</div>"
                "<div class='gp-sub'>Segments appear as soon as the model produces them.</div>",
                unsafe_allow_html=True)
    status = st.empty()
    stats = st.empty()
    box = st.container()

    if not run:
        box.markdown("<div class='gp-empty'>Upload a recording and press <b>Transcribe</b>.<br>"
                     "Each speaker gets a label and every segment gets a start and end time.</div>",
                     unsafe_allow_html=True)
    else:
        hotwords = [h.strip() for h in hotwords_raw.replace("\n", ",").split(",") if h.strip()]
        fmt = AUDIO_FORMATS[Path(audio.name).suffix.lower()]
        segments, styles = [], {}
        status.markdown(status_box("info", "Transcribing… segments appear as they're ready."),
                        unsafe_allow_html=True)
        t0 = time.time()

        def on_recover(attempt: int, temperature: float) -> None:
            status.markdown(status_box("info", f"The model started repeating itself. Resuming from the "
                                               f"last good segment (retry {attempt} of 3)…"),
                            unsafe_allow_html=True)

        try:
            for seg in transcribe_bytes(audio.getvalue(), fmt, hotwords, base_url, api_key, model,
                                        on_recover=on_recover, loop_buffer=int(loop_buffer)):
                segments.append(seg)
                idx = styles.setdefault(seg["speaker"], len(styles) % SPEAKER_STYLES)
                box.markdown(segment_html(seg, idx), unsafe_allow_html=True)
            elapsed = time.time() - t0
            status.markdown(status_box("success", f"Done: {len(segments)} segments, {len(styles)} speakers."),
                            unsafe_allow_html=True)
            stats.markdown(stats_html(segments, len(styles), elapsed), unsafe_allow_html=True)
        except Exception as e:  # show connection/model errors in the UI
            status.markdown(status_box("error", f"Transcription failed: {e}"), unsafe_allow_html=True)

        if segments:
            for col, fmt in zip(st.columns(len(EXPORTERS)), EXPORTERS):
                col.download_button(f"{fmt.upper()}", EXPORTERS[fmt](segments), use_container_width=True,
                                    file_name=f"{Path(audio.name).stem}_transcript.{fmt}", mime=EXPORT_MIME[fmt])

st.markdown("<div class='gp-foot'>GenAI Protos · R&amp;D prototype. "
            "Get started with AI. Experiment fast. Invest with clarity.</div>",
            unsafe_allow_html=True)
