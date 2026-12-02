"""Shared client: build the request, stream the response, parse segments.

The model is called through a normal OpenAI-compatible chat request, using the
exact request format of Microsoft's VibeVoice vLLM plugin
(github.com/microsoft/VibeVoice, vllm_plugin/tests/test_api.py):

  * audio goes in as an `audio_url` content part holding a base64 data URI
  * the text part is VibeVoice's trained prompt: audio duration, optional
    hotwords ("with extra info: ..."), and the four output keys
  * the model answers with ONE JSON array, usually on a single line:
      [{"Start time": 0.0, "End time": 4.2, "Speaker ID": 0, "Content": "..."}, ...]

`segments_from_stream()` emits each segment as soon as its closing brace
arrives and converts it to our contract (schema.json):
      {"speaker": "S1", "start": 0.0, "end": 4.2, "text": "..."}

Usage:
    python client/transcribe.py samples/team_meeting.wav --hotwords "Acme Corp,DGX Spark"
    python client/transcribe.py samples/team_meeting.wav --out outputs/meeting.json
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# file extension -> format name (the app uses the values as "fmt")
AUDIO_FORMATS = {".wav": "wav", ".mp3": "mp3", ".flac": "flac", ".m4a": "m4a", ".ogg": "ogg"}
# format name -> MIME type for the data URI
MIME_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac",
              "m4a": "audio/mp4", "ogg": "audio/ogg"}

MAX_AUDIO_SECONDS = 60 * 60     # VibeVoice-ASR limit: 60 minutes in one pass
MAX_TOKENS = 32768              # value used by Microsoft's reference client

# VibeVoice's trained prompt. Do not reword: the model was trained on this exact text.
SYSTEM_PROMPT = "You are a helpful assistant that transcribes audio input into text output in JSON format."
OUTPUT_KEYS = ["Start time", "End time", "Speaker ID", "Content"]


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #
def get_duration(audio_bytes: bytes, audio_format: str) -> float:
    """Audio length in seconds. soundfile first (wav/flac/ogg/mp3), ffprobe as fallback (m4a)."""
    try:
        import soundfile as sf
        return float(sf.info(io.BytesIO(audio_bytes)).duration)
    except Exception:
        pass
    if shutil.which("ffprobe"):
        with tempfile.NamedTemporaryFile(suffix=f".{audio_format}", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", tmp_path],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
            return float(out)
        except (subprocess.CalledProcessError, ValueError):
            pass
        finally:
            os.unlink(tmp_path)
    raise ValueError(
        f"Could not read the length of this {audio_format} file. "
        "Convert it to WAV, or install ffmpeg (which provides ffprobe)."
    )


def build_prompt(duration: float, hotwords: list[str] | None = None) -> str:
    """VibeVoice's prompt text, with hotwords embedded as 'extra info'."""
    keys = ", ".join(OUTPUT_KEYS)
    hw = ", ".join(h.strip() for h in (hotwords or []) if h.strip())
    if hw:
        return (f"This is a {duration:.2f} seconds audio, with extra info: {hw}\n\n"
                f"Please transcribe it with these keys: {keys}")
    return f"This is a {duration:.2f} seconds audio, please transcribe it with these keys: {keys}"


def build_messages(audio_bytes: bytes, audio_format: str, hotwords: list[str] | None = None,
                   duration: float | None = None) -> list[dict]:
    """Build the chat messages for one transcription request (audio part first, then text)."""
    if duration is None:
        duration = get_duration(audio_bytes, audio_format)
    mime = MIME_TYPES.get(audio_format, "application/octet-stream")
    data_uri = f"data:{mime};base64,{base64.b64encode(audio_bytes).decode('ascii')}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": data_uri}},
            {"type": "text", "text": build_prompt(duration, hotwords)},
        ]},
    ]


# --------------------------------------------------------------------------- #
# Response parsing
# --------------------------------------------------------------------------- #
_START_KEYS = ("Start time", "Start", "start_time", "start")
_END_KEYS = ("End time", "End", "end_time", "end")
_SPEAKER_KEYS = ("Speaker ID", "Speaker", "speaker_id", "speaker")
_TEXT_KEYS = ("Content", "content", "Text", "text")


def _first(d: dict, keys: Iterable[str]) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return None


def parse_time(value: Any) -> float | None:
    """Accept 12.5, "12.5", "12.5s", "00:00:12.5", "0:12.50"."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().rstrip("s").strip()
    try:
        if ":" in s:
            total = 0.0
            for part in s.split(":"):
                total = total * 60 + float(part)
            return total
        return float(s)
    except ValueError:
        return None


def speaker_label(value: Any) -> str | None:
    """VibeVoice gives 0-based numbers (0, 1, 2). Our contract uses S1, S2, S3."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return f"S{int(value) + 1}"
    s = str(value).strip()
    if re.fullmatch(r"S\d+", s):          # already in our format
        return s
    m = re.search(r"\d+", s)              # "0", "Speaker 0" -> 0-based like the model
    return f"S{int(m.group()) + 1}" if m else None


def normalize(obj: dict, last_speaker: str = "S1", last_end: float = 0.0) -> dict | None:
    """Convert one model object (VibeVoice keys or our own keys) to a schema.json segment."""
    text = _first(obj, _TEXT_KEYS)
    if text is None or not str(text).strip():
        return None
    start = parse_time(_first(obj, _START_KEYS))
    end = parse_time(_first(obj, _END_KEYS))
    speaker = speaker_label(_first(obj, _SPEAKER_KEYS))
    start = last_end if start is None else start
    end = start if end is None else max(end, start)
    return {"speaker": speaker or last_speaker, "start": round(start, 2),
            "end": round(end, 2), "text": str(text).strip()}


_LOOSE = re.compile(
    r"\[?\s*(?P<start>\d+(?:\.\d+)?)\s*[-–]\s*(?P<end>\d+(?:\.\d+)?)\s*\]?\s*"
    r"(?P<speaker>S(?:peaker)?\s*\d+)\s*[:\-]\s*(?P<text>.+)",
    re.IGNORECASE,
)


def parse_line(line: str) -> dict | None:
    """Turn one line of text into a segment dict, or None if it isn't one.

    Accepts a JSON object with VibeVoice keys or our own keys, and a loose
    "[0.0-4.2] S1: text" fallback. Kept for one-off checks; streaming uses
    SegmentStreamParser, which does not depend on line breaks.
    """
    line = line.strip().strip(",")
    if not line or line in ("[", "]"):
        return None
    try:
        obj = json.loads(line)
        if isinstance(obj, dict):
            return normalize(obj)
    except (json.JSONDecodeError, ValueError, TypeError):
        pass
    m = _LOOSE.match(line)
    if m:
        speaker = re.sub(r"(?i)speaker\s*", "S", m["speaker"]).replace(" ", "")
        return {"speaker": speaker, "start": float(m["start"]),
                "end": float(m["end"]), "text": m["text"].strip()}
    return None


class SegmentStreamParser:
    """Finds complete {...} objects in streamed text, whatever the line breaks.

    Braces inside quoted strings are ignored, so text like "use {curly} braces"
    does not break parsing. Works on a JSON array, JSON lines, or a mix.
    """

    def __init__(self) -> None:
        self.buf = ""
        self._pos = 0
        self._depth = 0
        self._in_str = False
        self._escape = False
        self._obj_start: int | None = None
        self._last_speaker = "S1"
        self._last_end = 0.0
        self.count = 0

    def feed(self, piece: str) -> list[dict]:
        self.buf += piece
        found: list[dict] = []
        for i in range(self._pos, len(self.buf)):
            c = self.buf[i]
            if self._in_str:
                if self._escape:
                    self._escape = False
                elif c == "\\":
                    self._escape = True
                elif c == '"':
                    self._in_str = False
            elif c == '"':
                if self._obj_start is not None:
                    self._in_str = True
            elif c == "{":
                if self._obj_start is None:
                    self._obj_start, self._depth = i, 1
                else:
                    self._depth += 1
            elif c == "}" and self._obj_start is not None:
                self._depth -= 1
                if self._depth == 0:
                    raw = self.buf[self._obj_start:i + 1]
                    self._obj_start = None
                    seg = self._to_segment(raw)
                    if seg:
                        found.append(seg)
        self._pos = len(self.buf)
        return found

    def _to_segment(self, raw: str) -> dict | None:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        seg = normalize(obj, self._last_speaker, self._last_end)
        if seg:
            self._last_speaker, self._last_end = seg["speaker"], seg["end"]
            self.count += 1
        return seg


def segments_from_stream(chunks: Iterable[str]) -> Iterator[dict]:
    """Yield segments as soon as each object's closing brace arrives."""
    parser = SegmentStreamParser()
    for piece in chunks:
        yield from parser.feed(piece)
    # Fallback for plain "[0.0-4.2] S1: text" lines with no JSON at all.
    if parser.count == 0:
        for line in parser.buf.splitlines():
            seg = parse_line(line)
            if seg:
                yield seg


def _deltas(pieces: Iterable[str]) -> Iterator[str]:
    """Guard against servers that resend the full text so far instead of a delta.

    Microsoft's reference client handles this case for the VibeVoice plugin.
    The length check stops a tiny real delta (e.g. "a" after "a") being dropped.
    """
    received = ""
    for piece in pieces:
        if len(received) >= 20 and len(piece) > len(received) and piece.startswith(received):
            piece = piece[len(received):]
        received += piece
        if piece:
            yield piece


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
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
    # Checks run now, before any request is sent, so errors show up immediately.
    duration = get_duration(audio_bytes, audio_format)
    if duration > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio is {duration / 60:.1f} min; the model handles up to 60 min per request. "
                         "Split the file and transcribe the parts separately.")
    messages = build_messages(audio_bytes, audio_format, hotwords, duration)

    client = OpenAI(
        base_url=base_url or os.getenv("TRANSCRIBE_BASE_URL", "http://localhost:8001/v1"),
        api_key=api_key or os.getenv("TRANSCRIBE_API_KEY", "sk-local-dev"),
        timeout=3600,  # long audio can take a while
    )
    stream = client.chat.completions.create(
        model=model or os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr"),
        messages=messages,
        stream=True,
        temperature=0,
        top_p=1.0,
        max_tokens=MAX_TOKENS,
    )

    def text_pieces() -> Iterator[str]:
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    return segments_from_stream(_deltas(text_pieces()))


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
