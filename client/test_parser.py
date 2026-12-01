"""Quick checks for the segment parser. Run: python client/test_parser.py"""
from transcribe import parse_line, segments_from_stream

assert parse_line('{"speaker": "S1", "start": 0, "end": 4.2, "text": " hi "}') == \
    {"speaker": "S1", "start": 0.0, "end": 4.2, "text": "hi"}
assert parse_line("[1.5 - 3.0] Speaker 2: hello there") == \
    {"speaker": "S2", "start": 1.5, "end": 3.0, "text": "hello there"}
assert parse_line("") is None
assert parse_line("some chatter") is None

# Stream split mid-line must still produce whole segments
pieces = ['{"speaker": "S1", "sta', 'rt": 0, "end": 1, "text": "a"}\n{"speaker": "S2", ',
          '"start": 1, "end": 2, "text": "b"}']
assert [s["speaker"] for s in segments_from_stream(pieces)] == ["S1", "S2"]
print("parser OK")
