"""Shared client: build the request, stream the response, parse segments.

The model is called through a normal OpenAI-compatible chat request:
audio goes in as an `input_audio` content part, and the instructions
(output format + hotwords) go in as text in the same message.

Usage:
    python client/transcribe.py samples/meeting.wav --hotwords "Acme,DGX Spark"
    python client/transcribe.py samples/meeting.wav --out outputs/meeting.json
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
from pathlib import Path
from typing import Iterable, Iterator

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

AUDIO_FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".m4a": "m4a", ".ogg": "ogg"}

# TODO(Person A): tune this against the real model. Check the model card for
# its native output format; if it has one, prefer it and adapt parse_line().
INSTRUCTIONS = (
    "Transcribe this audio. Identify each speaker as S1, S2, ... and keep the same "
    "ID for the same voice throughout. Output ONE JSON object per line, nothing else, "
    'in this exact form: {"speaker": "S1", "start": 0.0, "end": 4.2, "text": "..."} '
    "where start and end are in seconds."
)


def build_messages(audio_bytes: bytes, audio_format: str, hotwords: list[str] | None = None) -> list[dict]:
    """Build the chat messages for one transcription request."""
    text = INSTRUCTIONS
    if hotwords:
        text += (
            "\nThese names and terms may appear; spell them exactly like this: "
            + ", ".join(hotwords) + "."
        )
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "input_audio", "input_audio": {
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "format": audio_format,
            }},
        ],
    }]


_LOOSE = re.compile(
    r"\[?\s*(?P<start>\d+(?:\.\d+)?)\s*[-–]\s*(?P<end>\d+(?:\.\d+)?)\s*\]?\s*"
    r"(?P<speaker>S(?:peaker)?\s*\d+)\s*[:\-]\s*(?P<text>.+)",
    re.IGNORECASE,
)


def parse_line(line: str) -> dict | None:
    """Turn one line of model output into a segment dict, or None if it isn't one.

    Accepts JSON lines (preferred) and a loose "[0.0-4.2] S1: text" fallback.
    """
    line = line.strip().strip(",")
    if not line or line in ("[", "]"):
        return None
    try:
        obj = json.loads(line)
        if isinstance(obj, dict) and {"speaker", "start", "end", "text"} <= obj.keys():
            return {"speaker": str(obj["speaker"]), "start": float(obj["start"]),
                    "end": float(obj["end"]), "text": str(obj["text"]).strip()}
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    m = _LOOSE.match(line)
    if m:
        speaker = re.sub(r"(?i)speaker\s*", "S", m["speaker"]).replace(" ", "")
        return {"speaker": speaker, "start": float(m["start"]),
                "end": float(m["end"]), "text": m["text"].strip()}
    return None


def segments_from_stream(chunks: Iterable[str]) -> Iterator[dict]:
    """Yield segments as soon as each full line of streamed text arrives."""
    buf = ""
    for piece in chunks:
        buf += piece
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            seg = parse_line(line)
            if seg:
                yield seg
    seg = parse_line(buf)
    if seg:
        yield seg


def transcribe(
    audio_path: str | os.PathLike,
    hotwords: list[str] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Iterator[dict]:
    """Stream transcript segments for one audio file."""
    path = Path(audio_path)
    fmt = AUDIO_FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError(f"Unsupported audio type {path.suffix}; use one of {list(AUDIO_FORMATS)}")
    return transcribe_bytes(path.read_bytes(), fmt, hotwords, base_url, api_key, model)


def transcribe_bytes(
    audio_bytes: bytes,
    audio_format: str,
    hotwords: list[str] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Iterator[dict]:
    client = OpenAI(
        base_url=base_url or os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1"),
        api_key=api_key or os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev"),
        timeout=3600,  # long audio can take a while
    )
    stream = client.chat.completions.create(
        model=model or os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr"),
        messages=build_messages(audio_bytes, audio_format, hotwords),
        stream=True,
        temperature=0,
    )

    def text_pieces() -> Iterator[str]:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    return segments_from_stream(text_pieces())


def main() -> None:
    p = argparse.ArgumentParser(description="Transcribe audio with speaker labels and timestamps.")
    p.add_argument("audio")
    p.add_argument("--hotwords", default="", help="Comma-separated names/terms")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None, help="Write all segments to this JSON file")
    args = p.parse_args()

    hotwords = [h.strip() for h in args.hotwords.split(",") if h.strip()]
    segments = []
    for seg in transcribe(args.audio, hotwords, args.base_url, args.api_key, args.model):
        segments.append(seg)
        print(f"[{seg['start']:7.2f}-{seg['end']:7.2f}] {seg['speaker']}: {seg['text']}", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {len(segments)} segments to {args.out}")


if __name__ == "__main__":
    main()
