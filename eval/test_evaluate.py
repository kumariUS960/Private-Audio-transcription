"""Checks for the metrics. Run: python eval/test_evaluate.py"""
import tempfile
from pathlib import Path

from evaluate import cpwer, der, edit_distance, load_segments, normalize, wer


def seg(spk, start, end, text=""):
    return {"speaker": spk, "start": start, "end": end, "text": text}


assert normalize("Hi, this is Raj's TEAM. Don't-stop 'quoted'") == \
    ["hi", "this", "is", "raj's", "team", "don't", "stop", "quoted"]
assert edit_distance("a b c".split(), "a x c d".split()) == 2

ref = [seg("S1", 0, 2, "good morning everyone"), seg("S2", 2, 4, "thanks a lot")]

# perfect transcript, speaker names swapped: WER, cpWER and DER all zero
hyp = [seg("S2", 0, 2, "Good morning, everyone."), seg("S1", 2, 4, "Thanks a lot!")]
assert wer(ref, hyp)["wer"] == 0
c = cpwer(ref, hyp)
assert c["cpwer"] == 0 and c["speaker_map"] == {"S2": "S1", "S1": "S2"}
assert der(ref, hyp)["der"] == 0

# right words, wrong speaker for one turn: WER 0, cpWER > 0
hyp = [seg("S1", 0, 2, "good morning everyone"), seg("S1", 2, 4, "thanks a lot")]
assert wer(ref, hyp)["wer"] == 0
assert abs(cpwer(ref, hyp)["cpwer"] - 6 / 6) < 1e-9   # 3 inserted into S1 + 3 deleted from S2
d = der(ref, hyp)
assert abs(d["confusion"] - 0.5) < 0.01 and d["missed"] == 0 and d["false_alarm"] == 0

# one substitution and one deletion
hyp = [seg("S1", 0, 2, "good evening everyone"), seg("S2", 2, 4, "thanks")]
assert wer(ref, hyp)["errors"] == 3 and abs(wer(ref, hyp)["wer"] - 0.5) < 1e-9

# DER: hypothesis misses the last second and adds 1 s of speech after the end
hyp = [seg("A", 0, 2), seg("B", 2, 3), seg("B", 4, 5)]
d = der(ref, hyp)
assert abs(d["missed"] - 0.25) < 0.01 and abs(d["false_alarm"] - 0.25) < 0.01 and d["confusion"] == 0
# collar ignores 0.25 s each side of reference boundaries (0, 2, 4)
assert der(ref, hyp, collar=0.25)["ref_speech_s"] < 4

# no timestamps -> no DER
assert der([seg("S1", None, None, "hi")], hyp) is None

# reference loaders
expected = Path(__file__).resolve().parents[1] / "samples" / "team_meeting_expected.txt"
turns = load_segments(expected)
assert [t["speaker"] for t in turns] == ["S1", "S2", "S1", "S2", "S3", "S2", "S3", "S1"], turns
assert turns[4]["text"].startswith("Hi, this is Raj")
with tempfile.NamedTemporaryFile("w", suffix=".rttm", delete=False) as f:
    f.write("SPEAKER meet 1 0.00 2.50 <NA> <NA> spk0 <NA> <NA>\nSPEAKER meet 1 2.50 1.00 <NA> <NA> spk1 <NA> <NA>\n")
r = load_segments(f.name)
assert r[1] == {"speaker": "spk1", "start": 2.5, "end": 3.5, "text": ""}

print("evaluate OK")
