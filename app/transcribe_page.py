"""The upload-and-transcribe page, shared by the demo app and the call analytics dashboard."""
import html
import os
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from transcribe import AUDIO_FORMATS, loop_buffer_setting, transcribe_bytes  # noqa: E402
from exports import EXPORTERS, MIME as EXPORT_MIME, to_docx  # noqa: E402
from highlight import highlight_hotwords  # noqa: E402
from hotword_picker import load_terms, pick  # noqa: E402

SPEAKER_STYLES = 6  # number of brand speaker tag styles (.gp-spk.c0 to .c5 in brand.css)
HOTWORDS_FILE = Path(__file__).resolve().parents[1] / "config" / "hotwords.txt"   # also used by batch runs


def saved_hotwords(path: Path = HOTWORDS_FILE) -> str:
    """The saved hotwords, one per line. Blank lines and # comments are left out; no file gives ""."""
    if not path.is_file():
        return ""
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return "\n".join(line for line in lines if line and not line.startswith("#"))


def fmt_time(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def status_box(kind: str, text: str) -> str:
    """kind: info | success | error (brand status colours)."""
    return f"<div class='gp-status {kind}'>{html.escape(text)}</div>"


def segment_html(seg: dict, style_idx: int, hotwords: list[str] | None = None) -> str:
    # Model output is escaped before it goes into HTML (highlight_hotwords escapes it).
    return (
        "<div class='gp-seg'><div class='gp-seg-meta'>"
        f"<span class='gp-spk c{style_idx}'>{html.escape(seg['speaker'])}</span>"
        f"<span class='gp-ts'>{fmt_time(seg['start'])} – {fmt_time(seg['end'])}</span>"
        f"</div><div class='gp-seg-text'>{highlight_hotwords(seg['text'], hotwords)}</div></div>"
    )


def stats_html(segments: list, speakers: int, seconds: float) -> str:
    covered = max((s["end"] for s in segments), default=0.0)
    items = [(len(segments), "Segments"), (speakers, "Speakers"),
             (fmt_time(covered), "Audio covered"), (f"{seconds:.1f} s", "Processing time")]
    cells = "".join(f"<div class='gp-stat'><div class='n'>{n}</div><div class='l'>{label}</div></div>"
                    for n, label in items)
    return f"<div class='gp-stats'>{cells}</div>"


def render(flow=None) -> None:
    """flow: what happens with a finished recording (the dashboard moves on to its results). None: just show the
    transcript."""
    st.markdown(
        """<h1 class="gp-eyebrow">Private audio intelligence</h1>
<p class="gp-lead">Long recordings turned into structured transcripts: who spoke, when, and what
they said. Audio is processed on our own infrastructure and never sent to a public service.</p>""",
        unsafe_allow_html=True,
    )

    # ---- connection: set by whoever runs the app, not shown to users --------------
    # TRANSCRIBE_BASE_URL (mock :8001, vLLM :8000, LiteLLM :4000), TRANSCRIBE_API_KEY,
    # TRANSCRIBE_MODEL and TRANSCRIBE_LOOP_BUFFER, from the environment or .env.
    base_url = os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1")
    api_key = os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev")
    model = os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr")
    try:
        loop_buffer = loop_buffer_setting()
    except ValueError as e:  # bad TRANSCRIBE_LOOP_BUFFER: say so, keep the page usable
        st.warning(str(e))
        loop_buffer = loop_buffer_setting(150)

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
        auto = st.toggle("Pick hotwords from the audio", value=True, key="auto_hotwords",
                         help="Listens twice: first to find which company terms are said, then to transcribe "
                              "with them. Takes about twice as long.")
        # With picking off, a new recording fills an empty box from the saved list; typed text is left alone.
        if not auto and audio and st.session_state.get("hotwords_for") != audio.file_id:
            st.session_state["hotwords_for"] = audio.file_id
            if not st.session_state.get("hotwords", "").strip():
                st.session_state["hotwords"] = saved_hotwords()
        hotwords_raw = st.text_area("Extra hotwords" if auto else "Hotwords", height=110, key="hotwords",
                                    placeholder="Acme Corp\nDGX Spark\nKubernetes",
                                    help="Names and terms the model should spell exactly. One per line or comma-separated.")
        run = st.button("Transcribe  →", type="primary", disabled=audio is None, use_container_width=True)

    with right:
        st.markdown("<div class='gp-h3'>Transcript</div>"
                    "<div class='gp-sub'>Segments appear as soon as the model produces them.</div>",
                    unsafe_allow_html=True)
        status = st.empty()
        picked_note = st.empty()
        stats = st.empty()
        box = st.container()

        saved = flow.saved(audio.getvalue()) if run and flow else None
        if saved:          # a known sample recording: no speech model needed
            flow.from_saved(saved, audio.getvalue())
        elif not run:
            box.markdown("<div class='gp-empty'>Upload a recording and press <b>Transcribe</b>.<br>"
                         "Each speaker gets a label and every segment gets a start and end time.</div>",
                         unsafe_allow_html=True)
        else:
            hotwords = [h.strip() for h in hotwords_raw.replace("\n", ",").split(",") if h.strip()]
            fmt = AUDIO_FORMATS[Path(audio.name).suffix.lower()]
            segments, styles, done = [], {}, False
            status.markdown(status_box("info", "Transcribing… segments appear as they're ready."),
                            unsafe_allow_html=True)
            t0 = time.time()

            def on_recover(attempt: int, temperature: float) -> None:
                status.markdown(status_box("info", f"The model started repeating itself. Resuming from the "
                                                   f"last good segment (retry {attempt} of 3)…"),
                                unsafe_allow_html=True)

            try:
                if auto:
                    status.markdown(status_box("info", "First pass: listening for company terms…"),
                                    unsafe_allow_html=True)
                    first = list(transcribe_bytes(audio.getvalue(), fmt, hotwords, base_url, api_key, model,
                                                  on_recover=on_recover, loop_buffer=loop_buffer))
                    picked = pick(" ".join(seg["text"] for seg in first), load_terms())
                    new = [term for term in picked if term.lower() not in {h.lower() for h in hotwords}]
                    hotwords = hotwords + new
                    picked_note.markdown(status_box("info", "Hotwords picked from this audio: " + ", ".join(picked)
                                                    if picked else "No company terms were heard in this audio."),
                                         unsafe_allow_html=True)
                    status.markdown(status_box("info", "Second pass: transcribing with the hotwords…"),
                                    unsafe_allow_html=True)
                # Nothing new to add: the first pass is already the result.
                if auto and not new:
                    source = first
                else:
                    source = transcribe_bytes(audio.getvalue(), fmt, hotwords, base_url, api_key, model,
                                              on_recover=on_recover, loop_buffer=loop_buffer)
                for seg in source:
                    segments.append(seg)
                    idx = styles.setdefault(seg["speaker"], len(styles) % SPEAKER_STYLES)
                    box.markdown(segment_html(seg, idx, hotwords), unsafe_allow_html=True)
                elapsed = time.time() - t0
                status.markdown(status_box("success", f"Done: {len(segments)} segments, {len(styles)} speakers."),
                                unsafe_allow_html=True)
                stats.markdown(stats_html(segments, len(styles), elapsed), unsafe_allow_html=True)
                done = True
            except Exception as e:  # show connection/model errors in the UI
                status.markdown(status_box("error", f"Transcription failed: {e}"), unsafe_allow_html=True)

            if flow and done and segments:
                flow.done(audio.name, audio.getvalue(), segments)

            if segments:
                st.download_button(
                    "Download Word document", to_docx(segments, Path(audio.name).stem),
                    file_name=f"{Path(audio.name).stem}_transcript.docx", type="primary",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    on_click="ignore", use_container_width=True)  # "ignore": keep the transcript on screen
                for col, fmt in zip(st.columns(len(EXPORTERS)), EXPORTERS):
                    col.download_button(f"{fmt.upper()}", EXPORTERS[fmt](segments), use_container_width=True, on_click="ignore",
                                        file_name=f"{Path(audio.name).stem}_transcript.{fmt}", mime=EXPORT_MIME[fmt])
