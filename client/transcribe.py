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
    python client/transcribe.py samples/team_meeting.wav --out outputs/meeting.json   (.srt .vtt .txt too)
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
import sys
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
        self.seg_ends: list[int] = []   # buffer index of each emitted segment's closing brace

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
                        self.seg_ends.append(i)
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
# Repetition-loop recovery
# Port of microsoft/VibeVoice vllm_plugin/tests/test_api_auto_recover.py.
# Long audio sometimes makes the model repeat one phrase until max_tokens. We
# watch the last 400 characters; on a loop we stop the stream, keep the text up
# to the last segment already shown, and ask the model to continue from there
# (assistant prefix) with a little sampling: temperature 0.2, 0.3, 0.4.
#
# Display buffer: a segment is shown once the model has written this many
# characters after it. A loop is caught on the delta that completes its 10th
# repeat, before the segment holding it can close, so looping text is not shown
# even with a small buffer; the buffer is a safety margin, not the detector.
# Microsoft's client uses 400. We default to 150 (about one segment) so the demo
# feels live. Set TRANSCRIBE_LOOP_BUFFER, --loop-buffer or loop_buffer=.
# --------------------------------------------------------------------------- #
LOOP_MIN_PATTERN = 10     # characters
LOOP_MIN_REPEATS = 10
LOOP_WINDOW = 400         # characters checked for a loop (10 x up to 40-char pattern)
DEFAULT_LOOP_BUFFER = 150 # characters a segment waits before it is shown
MAX_RECOVERIES = 3        # 4 attempts in all, like Microsoft's client


def loop_buffer_setting(value: int | None = None) -> int:
    """The display buffer: argument, else TRANSCRIBE_LOOP_BUFFER, else 150. Never negative."""
    if value is None:
        raw = os.getenv("TRANSCRIBE_LOOP_BUFFER", "").strip()
        try:
            value = int(raw) if raw else DEFAULT_LOOP_BUFFER
        except ValueError:
            raise ValueError(f"TRANSCRIBE_LOOP_BUFFER must be a whole number of characters, got {raw!r}")
    return max(0, int(value))


class TranscriptionLoopError(RuntimeError):
    pass


def _repeats_at_end(seq, n: int) -> int:
    """How many times the last n items of seq repeat back to back at its end."""
    pattern, count, end = seq[-n:], 0, len(seq)
    while end >= n and seq[end - n:end] == pattern:
        count, end = count + 1, end - n
    return count


def is_looping(text: str, min_pattern: int = LOOP_MIN_PATTERN,
               min_repeats: int = LOOP_MIN_REPEATS, window: int = LOOP_WINDOW) -> bool:
    """True if the end of text is one pattern repeated min_repeats+ times.

    Same two checks as Microsoft's RepetitionDetector: a 10-40 character
    pattern, then a 2-5 word phrase.
    """
    if len(text) < min_pattern * min_repeats:
        return False
    w = text[-window:]
    for n in range(min_pattern, len(w) // min_repeats + 1):
        if _repeats_at_end(w, n) >= min_repeats:
            return True
    words = w.split()
    for n in range(2, 6):
        if len(words) >= n * min_repeats and _repeats_at_end(words, n) >= min_repeats:
            return True
    return False


_BROKEN_START = re.compile(r'^\s*\[?\s*\{"(\d+\.?\d*),')


def _fix_continuation(head: str) -> str:
    """A continuation sometimes opens with '{"12.3,' instead of '{"Start time": 12.3,'."""
    return _BROKEN_START.sub(r'{"Start time": \1,', head, count=1)


def segments_with_recovery(open_stream, max_recoveries: int = MAX_RECOVERIES,
                           window: int = LOOP_WINDOW, buffer: int | None = None,
                           on_recover=None) -> Iterator[dict]:
    """Yield segments; restart from the last shown segment if the model loops.

    open_stream(assistant_prefix, temperature, top_p) -> iterator of text deltas.
    window: characters checked for a loop. buffer: characters a segment waits
    before it is shown (default TRANSCRIBE_LOOP_BUFFER or 150).
    on_recover(attempt, temperature) is called before each retry (for logs or UI).
    """
    buffer = loop_buffer_setting(buffer)
    prefix, emitted, attempt = "", 0, 0
    while True:
        temperature, top_p = (0.0, 1.0) if attempt == 0 else (round(0.1 + 0.1 * attempt, 2), 0.95)
        parser = SegmentStreamParser()
        parser.feed(prefix)                       # segments the user has already seen
        last_kept = parser.seg_ends[emitted - 1] if emitted else -1
        pending: list[tuple[dict, int]] = []      # parsed, not yet shown
        head, head_done = "", not prefix
        looped = False

        def take(piece: str) -> None:
            new = parser.feed(piece)
            if new:
                pending.extend(zip(new, parser.seg_ends[-len(new):]))

        stream = open_stream(prefix, temperature, top_p)
        try:
            for piece in stream:
                if not head_done:                 # hold the first 40 chars to repair them
                    head += piece
                    if len(head) < 40:
                        continue
                    piece, head_done = _fix_continuation(head), True
                take(piece)
                if is_looping(parser.buf, window=window):
                    looped = True
                    break
                safe = len(parser.buf) - buffer
                while pending and pending[0][1] < safe:
                    seg, last_kept = pending.pop(0)
                    emitted += 1
                    yield seg
        finally:
            close = getattr(stream, "close", None)
            if close:
                close()                           # stop the server generating

        if not looped:
            if not head_done and head:
                take(_fix_continuation(head))
            for seg, _ in pending:
                yield seg
            if parser.count == 0:                 # plain "[0.0-4.2] S1: text" output
                for line in parser.buf.splitlines():
                    seg = parse_line(line)
                    if seg:
                        yield seg
            return

        attempt += 1
        if attempt > max_recoveries:
            raise TranscriptionLoopError(
                f"The model kept repeating itself after {max_recoveries} restarts. "
                f"{emitted} segments were transcribed; try a shorter clip or different hotwords.")
        prefix = parser.buf[:last_kept + 1] + "," if last_kept >= 0 else ""
        if on_recover:
            on_recover(attempt, temperature=round(0.1 + 0.1 * attempt, 2))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def transcribe(
    audio_path: str | os.PathLike,
    hotwords: list[str] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    recover: bool = True,
    on_recover=None,
    loop_buffer: int | None = None,
) -> Iterator[dict]:
    """Stream transcript segments for one audio file."""
    path = Path(audio_path)
    fmt = AUDIO_FORMATS.get(path.suffix.lower())
    if not fmt:
        raise ValueError(f"Unsupported audio type {path.suffix}; use one of {list(AUDIO_FORMATS)}")
    return transcribe_bytes(path.read_bytes(), fmt, hotwords, base_url, api_key, model,
                            recover=recover, on_recover=on_recover, loop_buffer=loop_buffer)


def transcribe_bytes(
    audio_bytes: bytes,
    audio_format: str,
    hotwords: list[str] | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    recover: bool = True,
    on_recover=None,
    loop_buffer: int | None = None,
) -> Iterator[dict]:
    """Stream segments. With recover=True (default), repetition loops are detected and
    the request is resumed from the last good segment; segments then show up
    loop_buffer characters behind the model (default TRANSCRIBE_LOOP_BUFFER or 150).
    recover=False shows each segment immediately."""
    loop_buffer = loop_buffer_setting(loop_buffer)   # bad env value fails before sending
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
    model = model or os.getenv("TRANSCRIBE_MODEL", "vibevoice-asr")

    def open_stream(prefix: str = "", temperature: float = 0.0, top_p: float = 1.0) -> Iterator[str]:
        msgs = messages + ([{"role": "assistant", "content": prefix}] if prefix else [])
        stream = client.chat.completions.create(
            model=model, messages=msgs, stream=True,
            temperature=temperature, top_p=top_p, max_tokens=MAX_TOKENS,
        )

        def pieces() -> Iterator[str]:
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        def gen() -> Iterator[str]:
            try:
                yield from _deltas(pieces())
            finally:
                stream.close()
        return gen()

    if recover:
        return segments_with_recovery(open_stream, buffer=loop_buffer, on_recover=on_recover)
    return segments_from_stream(open_stream())


def main() -> None:
    p = argparse.ArgumentParser(description="Transcribe audio with speaker labels and timestamps.")
    p.add_argument("audio")
    p.add_argument("--hotwords", default="", help="Comma-separated names/terms")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--no-recover", action="store_true",
                   help="Show segments immediately; do not watch for repetition loops")
    p.add_argument("--loop-buffer", type=int, default=None, metavar="CHARS",
                   help="Characters a segment waits before it is shown while watching for loops "
                        f"(default $TRANSCRIBE_LOOP_BUFFER or {DEFAULT_LOOP_BUFFER}; Microsoft uses 400)")
    p.add_argument("--out", default=None,
                   help="Save the transcript; format from the extension: .json, .srt, .vtt or .txt")
    args = p.parse_args()

    hotwords = [h.strip() for h in args.hotwords.split(",") if h.strip()]
    segments = []
    def on_recover(attempt: int, temperature: float) -> None:
        print(f"  (model started repeating itself; resuming, attempt {attempt}, "
              f"temperature {temperature})", file=sys.stderr, flush=True)

    for seg in transcribe(args.audio, hotwords, args.base_url, args.api_key, args.model,
                          recover=not args.no_recover, on_recover=on_recover,
                          loop_buffer=args.loop_buffer):
        segments.append(seg)
        print(f"[{seg['start']:7.2f}-{seg['end']:7.2f}] {seg['speaker']}: {seg['text']}", flush=True)

    if args.out:
        from exports import EXPORTERS
        out = Path(args.out)
        fmt = out.suffix.lower().lstrip(".")
        if fmt not in EXPORTERS:
            raise SystemExit(f"--out must end in one of: {', '.join('.' + f for f in EXPORTERS)}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(EXPORTERS[fmt](segments), encoding="utf-8")
        print(f"\nSaved {len(segments)} segments to {out}")


if __name__ == "__main__":
    main()
