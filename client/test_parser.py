"""Checks for the request builder and segment parser. Run: python client/test_parser.py

The "real format" cases use the exact output shape of VibeVoice-ASR:
one JSON array, VibeVoice keys, 0-based speaker numbers.
"""
import base64
import io
import json
import random
import struct
import wave

from transcribe import (SYSTEM_PROMPT, _deltas, build_messages, build_prompt, get_duration,
                        parse_line, segments_from_stream)

# ---- old format still works -------------------------------------------------
assert parse_line('{"speaker": "S1", "start": 0, "end": 4.2, "text": " hi "}') == \
    {"speaker": "S1", "start": 0.0, "end": 4.2, "text": "hi"}
assert parse_line("[1.5 - 3.0] Speaker 2: hello there") == \
    {"speaker": "S2", "start": 1.5, "end": 3.0, "text": "hello there"}
assert parse_line("") is None
assert parse_line("some chatter") is None

pieces = ['{"speaker": "S1", "sta', 'rt": 0, "end": 1, "text": "a"}\n{"speaker": "S2", ',
          '"start": 1, "end": 2, "text": "b"}']
assert [s["speaker"] for s in segments_from_stream(pieces)] == ["S1", "S2"]

# ---- real VibeVoice format --------------------------------------------------
REAL = [
    {"Start time": 0.0, "End time": 3.21, "Speaker ID": 0, "Content": "Good morning, Acme Corp."},
    {"Start time": 3.21, "End time": 7.5, "Speaker ID": 1, "Content": 'She said "use {curly} braces", ok?'},
    {"Start time": 7.5, "End time": 9.0, "Speaker ID": 2, "Content": "Raj here, from DGX Spark."},
    {"Start time": 9.0, "End time": 10.0, "Speaker ID": 0, "Content": "Thanks all."},
]
EXPECTED = [
    {"speaker": "S1", "start": 0.0, "end": 3.21, "text": "Good morning, Acme Corp."},
    {"speaker": "S2", "start": 3.21, "end": 7.5, "text": 'She said "use {curly} braces", ok?'},
    {"speaker": "S3", "start": 7.5, "end": 9.0, "text": "Raj here, from DGX Spark."},
    {"speaker": "S1", "start": 9.0, "end": 10.0, "text": "Thanks all."},
]
one_line = json.dumps(REAL)

# whole array at once, on one line
assert list(segments_from_stream([one_line])) == EXPECTED

# pretty-printed over many lines
assert list(segments_from_stream([json.dumps(REAL, indent=2)])) == EXPECTED

# one character at a time, and random splits (cuts through keys, quotes, braces)
assert list(segments_from_stream(list(one_line))) == EXPECTED
rng = random.Random(7)
for _ in range(200):
    cuts, i = [], 0
    while i < len(one_line):
        n = rng.randint(1, 12)
        cuts.append(one_line[i:i + n])
        i += n
    assert list(segments_from_stream(cuts)) == EXPECTED

# segments come out while the stream is still going, not only at the end
gen = segments_from_stream(iter([one_line[:120], one_line[120:]]))
assert next(gen)["speaker"] == "S1"

# unfinished last object (stream cut off) is not emitted
cut = one_line[: one_line.rfind("{") + 25]
assert len(list(segments_from_stream([cut]))) == 3

# time strings and missing fields
assert list(segments_from_stream(['[{"Start time": "00:01:02.5", "End time": "1:05", '
                                  '"Speaker ID": "1", "Content": "x"}]'])) == \
    [{"speaker": "S2", "start": 62.5, "end": 65.0, "text": "x"}]
assert list(segments_from_stream(['[{"Start time": 1, "End time": 2, "Speaker ID": 0, "Content": "  "}]'])) == []

# servers that resend the whole text so far are de-duplicated
cumulative = [one_line[:30], one_line[:80], one_line]
assert list(segments_from_stream(_deltas(cumulative))) == EXPECTED
# ...but tiny real deltas are kept ("a" after "a")
assert "".join(_deltas(["a", "a", "b"])) == "aab"

# ---- request shape -----------------------------------------------------------
assert build_prompt(58.04) == ("This is a 58.04 seconds audio, please transcribe it with these "
                               "keys: Start time, End time, Speaker ID, Content")
assert build_prompt(58.04, ["Acme Corp", " DGX Spark ", ""]) == (
    "This is a 58.04 seconds audio, with extra info: Acme Corp, DGX Spark\n\n"
    "Please transcribe it with these keys: Start time, End time, Speaker ID, Content")

# a 2.5 s silent 16 kHz wav, built in memory
buf = io.BytesIO()
with wave.open(buf, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(struct.pack("<h", 0) * 40000)
wav = buf.getvalue()
assert abs(get_duration(wav, "wav") - 2.5) < 0.01

msgs = build_messages(wav, "wav", ["Acme Corp"])
assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
audio_part, text_part = msgs[1]["content"]
assert audio_part["type"] == "audio_url"
assert audio_part["audio_url"]["url"].startswith("data:audio/wav;base64,")
assert base64.b64decode(audio_part["audio_url"]["url"].split(",", 1)[1]) == wav
assert text_part == {"type": "text", "text": build_prompt(2.5, ["Acme Corp"])}

print("parser OK")
