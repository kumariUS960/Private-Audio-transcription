"""Turn schema.json segments into SRT, WebVTT, plain text or JSON.

    from exports import to_srt, to_vtt, to_txt, EXPORTERS
    EXPORTERS["srt"](segments)  -> str
"""
from __future__ import annotations

import json
from io import BytesIO


def _clock(seconds: float, sep: str) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _end(seg: dict) -> float:
    # zero-length cues are dropped by some players; give them at least 0.5 s
    return max(seg["end"], seg["start"] + 0.5)


def to_srt(segments: list[dict]) -> str:
    blocks = [f"{i}\n{_clock(s['start'], ',')} --> {_clock(_end(s), ',')}\n[{s['speaker']}] {s['text']}\n"
              for i, s in enumerate(segments, 1)]
    return "\n".join(blocks)


def to_vtt(segments: list[dict]) -> str:
    # <v Speaker> is the WebVTT voice tag; players show it as the speaker name
    blocks = [f"{_clock(s['start'], '.')} --> {_clock(_end(s), '.')}\n<v {s['speaker']}>{_vtt_escape(s['text'])}\n"
              for s in segments]
    return "WEBVTT\n\n" + "\n".join(blocks)


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def to_txt(segments: list[dict]) -> str:
    """Readable transcript; consecutive segments from one speaker are merged into one paragraph."""
    paras: list[tuple[str, float, list[str]]] = []
    for s in segments:
        if paras and paras[-1][0] == s["speaker"]:
            paras[-1][2].append(s["text"])
        else:
            paras.append((s["speaker"], s["start"], [s["text"]]))
    return "\n\n".join(f"[{_clock(start, '.')[:8]}] {spk}: {' '.join(texts)}"
                       for spk, start, texts in paras) + "\n"


def to_json(segments: list[dict]) -> str:
    return json.dumps(segments, indent=2, ensure_ascii=False)


def to_docx(segments: list[dict], title: str = "Transcript") -> bytes:
    """Word document with one paragraph per speaker turn. Binary, so it is not in EXPORTERS."""
    from docx import Document  # python-docx; imported here so the text formats work without it

    def clean(text: str) -> str:  # Word files cannot hold most control characters
        return "".join(c for c in text if c >= " " or c in "\t\n")

    doc = Document()
    doc.add_heading(clean(title), level=1)
    for para in to_txt(segments).strip().split("\n\n"):
        label, _, text = para.partition(": ")
        p = doc.add_paragraph()
        p.add_run(clean(label) + ": ").bold = True
        p.add_run(clean(text))
    out = BytesIO()
    doc.save(out)
    return out.getvalue()


EXPORTERS = {"json": to_json, "srt": to_srt, "vtt": to_vtt, "txt": to_txt}
MIME = {"json": "application/json", "srt": "application/x-subrip", "vtt": "text/vtt", "txt": "text/plain"}
