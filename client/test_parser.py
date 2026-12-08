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


# ---- exports ------------------------------------------------------------------
from exports import to_srt, to_txt, to_vtt  # noqa: E402

segs = [{"speaker": "S1", "start": 0.0, "end": 3.21, "text": "Hi <all> & welcome."},
        {"speaker": "S1", "start": 3.21, "end": 3.21, "text": "Second line."},
        {"speaker": "S2", "start": 3725.5, "end": 3727.0, "text": "Late reply."}]
srt = to_srt(segs)
assert srt.startswith("1\n00:00:00,000 --> 00:00:03,210\n[S1] Hi <all> & welcome.\n")
assert "00:00:03,210 --> 00:00:03,710" in srt          # zero-length cue padded to 0.5 s
assert "3\n01:02:05,500 --> 01:02:07,000\n[S2] Late reply." in srt
vtt = to_vtt(segs)
assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:03.210\n<v S1>Hi &lt;all&gt; &amp; welcome.\n")
assert to_txt(segs) == "[00:00:00] S1: Hi <all> & welcome. Second line.\n\n[01:02:05] S2: Late reply.\n"

# ---- repetition-loop recovery -----------------------------------------------
from transcribe import TranscriptionLoopError, is_looping, segments_with_recovery  # noqa: E402

assert not is_looping(json.dumps(REAL) * 1)
assert is_looping('[{"Content": "' + "thank you very much " * 15)
assert is_looping("x" * 50 + "ab cd " * 30)                    # word-level phrase
assert not is_looping("short " * 5)


def seg_json(i):
    return json.dumps({"Start time": i * 2.0, "End time": i * 2.0 + 1.5,
                       "Speaker ID": i % 2, "Content": f"Sentence number {i} is here."})


GOOD = [seg_json(i) for i in range(12)]
LOOPED = "[" + ", ".join(GOOD[:8]) + ', {"Start time": 16.0, "End time": 17.0, "Speaker ID": 0, "Content": "' \
         + "so so so so so so " * 40
calls = []


def fake_open(prefix, temperature, top_p):
    calls.append((prefix, temperature, top_p))
    if len(calls) == 1:
        text = LOOPED
    else:  # continuation: the model reopens the array and uses the broken '{"16.0,' key
        assert prefix.endswith("},") and not is_looping(prefix)
        done = prefix.count('"Content"')
        text = "[" + ", ".join(GOOD[done:]).replace('{"Start time": ', '{"', 1) + "]"
    rnd = random.Random(len(calls))
    i, out = 0, []
    while i < len(text):
        n = rnd.randint(1, 9)
        out.append(text[i:i + n])
        i += n
    return iter(out)


recovered = []
out = list(segments_with_recovery(fake_open, on_recover=lambda a, temperature: recovered.append(temperature)))
assert [s["text"] for s in out] == [f"Sentence number {i} is here." for i in range(12)], out
assert recovered == [0.2]
assert calls[0][1:] == (0.0, 1.0) and calls[1][1:] == (0.2, 0.95)
assert all("so so" not in s["text"] for s in out)

# a model that never stops looping gives up after 3 restarts, keeping what it had
calls.clear()
try:
    list(segments_with_recovery(lambda p, t, tp: iter(["[", GOOD[0], ", ", "la la " * 200])))
    raise AssertionError("expected TranscriptionLoopError")
except TranscriptionLoopError:
    pass

# no loop: identical result to the plain stream parser
pieces = ["[", ", ".join(GOOD[:3]), "]"]
assert list(segments_with_recovery(lambda p, t, tp: iter(pieces))) == list(segments_from_stream(pieces))


# ---- display buffer: how far behind the model a segment is shown -------------
import os  # noqa: E402

from transcribe import DEFAULT_LOOP_BUFFER, loop_buffer_setting  # noqa: E402

STREAM = "[" + ", ".join(GOOD) + "]"
FIRST_END = STREAM.index("}") + 1                 # chars up to the end of segment 1


def chars_read_at_first_segment(buffer):
    """Feed the stream 1 char at a time; return how much had been read when segment 1 came out."""
    read = [0]

    def opener(prefix, temperature, top_p):
        for c in STREAM:
            read[0] += 1
            yield c
    gen = segments_with_recovery(opener, buffer=buffer)
    next(gen)
    return read[0]


assert DEFAULT_LOOP_BUFFER == 150
for b in (0, 150, 400):
    lag = chars_read_at_first_segment(b) - FIRST_END
    assert b <= lag <= b + 1, (b, lag)             # shown as soon as b chars follow it
assert chars_read_at_first_segment(150) < chars_read_at_first_segment(400)

# all segments still arrive, in order, whatever the buffer
for b in (0, 150, 400, 10_000):
    assert [s["text"] for s in segments_with_recovery(lambda p, t, tp: iter([STREAM]), buffer=b)] == \
        [f"Sentence number {i} is here." for i in range(12)]

# setting: argument > env var > default; never negative; bad env value is a clear error
os.environ.pop("TRANSCRIBE_LOOP_BUFFER", None)
assert loop_buffer_setting() == 150 and loop_buffer_setting(40) == 40 and loop_buffer_setting(-5) == 0
os.environ["TRANSCRIBE_LOOP_BUFFER"] = "250"
assert loop_buffer_setting() == 250 and loop_buffer_setting(0) == 0
assert chars_read_at_first_segment(None) - FIRST_END >= 250
os.environ["TRANSCRIBE_LOOP_BUFFER"] = "lots"
try:
    loop_buffer_setting()
    raise AssertionError("expected ValueError")
except ValueError as e:
    assert "TRANSCRIBE_LOOP_BUFFER" in str(e)
os.environ.pop("TRANSCRIBE_LOOP_BUFFER")

# loops are still kept out of the transcript with no buffer at all
calls.clear()
recovered.clear()
out = list(segments_with_recovery(fake_open, buffer=0,
                                  on_recover=lambda a, temperature: recovered.append(temperature)))
assert [s["text"] for s in out] == [f"Sentence number {i} is here." for i in range(12)], out
assert recovered == [0.2] and all("so so" not in s["text"] for s in out)

print("parser OK")
