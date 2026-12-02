"""Score a transcript against a reference: WER, cpWER, DER and RTF.

  WER    word error rate on all words, speakers ignored
  cpWER  concatenated minimum-permutation WER: each speaker's words joined, then
         hypothesis speakers matched to reference speakers in the best way.
         Penalises both wrong words and words given to the wrong speaker.
  DER    diarization error rate (missed speech + false alarm + speaker confusion)
         / reference speech time, 10 ms frames, best speaker mapping.
         Needs timestamps in the reference.
  RTF    real-time factor = processing time / audio length (< 1 is faster than real time)

Reference formats
  .json  segments as in schema.json: [{"speaker","start","end","text"}, ...]
  .txt   one turn per line: "S1: text" or "S1 (any note): text" (no times, so no DER)
  .rttm  standard diarization file (speaker times only, so DER only)

Usage
  # transcribe now (times it for RTF), then score
  python eval/evaluate.py --audio samples/team_meeting.wav --ref samples/team_meeting_expected.txt \\
      --hotwords "Acme Corp,DGX Spark,VibeVoice,LiteLLM,Raj" --base-url http://localhost:8000/v1 --model vibevoice
  # score an existing transcript
  python eval/evaluate.py --hyp outputs/meeting.json --ref ref.json
  # add --json to print machine-readable results
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

FRAME = 0.01  # seconds


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
_TXT_TURN = re.compile(r"^\s*(S\d+)\b[^:\n]*:\s*(.+?)\s*$")


def load_segments(path: str | Path) -> list[dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return [{"speaker": str(s["speaker"]), "start": s.get("start"), "end": s.get("end"),
                 "text": s.get("text", "")} for s in json.loads(text)]
    if path.suffix.lower() == ".rttm":
        segs = []
        for line in text.splitlines():
            f = line.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                start, dur = float(f[3]), float(f[4])
                segs.append({"speaker": f[7], "start": start, "end": start + dur, "text": ""})
        return segs
    segs = []
    for line in text.splitlines():
        m = _TXT_TURN.match(line)
        if m:
            segs.append({"speaker": m[1], "start": None, "end": None, "text": m[2]})
    return segs


# --------------------------------------------------------------------------- #
# Text metrics
# --------------------------------------------------------------------------- #
def normalize(text: str) -> list[str]:
    """Lowercase, drop punctuation (keep apostrophes inside words), split on spaces.
    Numbers are not converted, so "30" vs "thirty" counts as an error."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)
    return text.split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


def wer(ref_segs: list[dict], hyp_segs: list[dict]) -> dict:
    ref = [w for s in ref_segs for w in normalize(s["text"])]
    hyp = [w for s in hyp_segs for w in normalize(s["text"])]
    errors = edit_distance(ref, hyp)
    return {"wer": errors / max(len(ref), 1), "errors": errors, "ref_words": len(ref)}


def _by_speaker(segs: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for s in segs:
        out.setdefault(s["speaker"], []).extend(normalize(s["text"]))
    return out


def _best_assignment(cost: list[list[float]]) -> tuple[float, list[tuple[int, int]]]:
    """Minimum-cost one-to-one matching of rows to columns (square matrix).
    Brute force up to 8 speakers, greedy beyond (fine for meetings)."""
    n = len(cost)
    if n <= 8:
        best = min(itertools.permutations(range(n)), key=lambda p: sum(cost[i][p[i]] for i in range(n)))
        return sum(cost[i][best[i]] for i in range(n)), list(enumerate(best))
    pairs, used_r, used_c = [], set(), set()
    for c, i, j in sorted((cost[i][j], i, j) for i in range(n) for j in range(n)):
        if i not in used_r and j not in used_c:
            pairs.append((i, j)); used_r.add(i); used_c.add(j)
    return sum(cost[i][j] for i, j in pairs), pairs


def cpwer(ref_segs: list[dict], hyp_segs: list[dict]) -> dict:
    ref, hyp = _by_speaker(ref_segs), _by_speaker(hyp_segs)
    r_ids, h_ids = list(ref), list(hyp)
    n = max(len(r_ids), len(h_ids))
    r_words = [ref[k] for k in r_ids] + [[]] * (n - len(r_ids))   # pad with empty speakers
    h_words = [hyp[k] for k in h_ids] + [[]] * (n - len(h_ids))
    cost = [[edit_distance(r, h) for h in h_words] for r in r_words]
    errors, pairs = _best_assignment(cost)
    total = sum(len(w) for w in r_words)
    mapping = {h_ids[j]: r_ids[i] for i, j in pairs if i < len(r_ids) and j < len(h_ids)}
    return {"cpwer": errors / max(total, 1), "errors": int(errors), "ref_words": total,
            "speaker_map": mapping, "ref_speakers": len(r_ids), "hyp_speakers": len(h_ids)}


# --------------------------------------------------------------------------- #
# Diarization
# --------------------------------------------------------------------------- #
def _frames(segs: list[dict], n_frames: int) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = {}
    for s in segs:
        row = out.setdefault(s["speaker"], [False] * n_frames)
        for f in range(int(round(s["start"] / FRAME)), min(int(round(s["end"] / FRAME)), n_frames)):
            row[f] = True
    return out


def der(ref_segs: list[dict], hyp_segs: list[dict], collar: float = 0.0) -> dict | None:
    """Frame-based DER with the best one-to-one speaker mapping. Overlaps count.
    collar: seconds around each reference boundary that are not scored (0.25 is common)."""
    if not ref_segs or any(s["start"] is None or s["end"] is None for s in ref_segs):
        return None
    hyp_segs = [s for s in hyp_segs if s["start"] is not None and s["end"] is not None]
    end = max([s["end"] for s in ref_segs] + [s["end"] for s in hyp_segs])
    n = int(round(end / FRAME)) + 1
    ref, hyp = _frames(ref_segs, n), _frames(hyp_segs, n)

    scored = [True] * n
    if collar > 0:
        c = int(round(collar / FRAME))
        for s in ref_segs:
            for b in (int(round(s["start"] / FRAME)), int(round(s["end"] / FRAME))):
                for f in range(max(0, b - c), min(n, b + c)):
                    scored[f] = False

    r_ids, h_ids = list(ref), list(hyp)
    k = max(len(r_ids), len(h_ids))
    overlap = [[0] * k for _ in range(k)]
    for i, r in enumerate(r_ids):
        for j, h in enumerate(h_ids):
            overlap[i][j] = sum(1 for f in range(n) if scored[f] and ref[r][f] and hyp[h][f])
    _, pairs = _best_assignment([[-v for v in row] for row in overlap])
    mapped = {h_ids[j]: r_ids[i] for i, j in pairs if i < len(r_ids) and j < len(h_ids)}

    total = miss = fa = conf = 0
    for f in range(n):
        if not scored[f]:
            continue
        rs = {r for r in r_ids if ref[r][f]}
        hs = {h for h in h_ids if hyp[h][f]}
        nr, nh = len(rs), len(hs)
        correct = sum(1 for h in hs if mapped.get(h) in rs)
        total += nr
        miss += max(0, nr - nh)
        fa += max(0, nh - nr)
        conf += min(nr, nh) - correct
    t = max(total, 1)
    return {"der": (miss + fa + conf) / t, "missed": miss / t, "false_alarm": fa / t,
            "confusion": conf / t, "ref_speech_s": round(total * FRAME, 2), "collar_s": collar,
            "speaker_map": mapped}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def audio_seconds(path: str) -> float:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
    from transcribe import AUDIO_FORMATS, get_duration
    p = Path(path)
    return get_duration(p.read_bytes(), AUDIO_FORMATS.get(p.suffix.lower(), "wav"))


def run_transcription(args) -> tuple[list[dict], float]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
    from transcribe import transcribe
    hotwords = [h.strip() for h in args.hotwords.split(",") if h.strip()]
    t0 = time.time()
    segs = list(transcribe(args.audio, hotwords, args.base_url, args.api_key, args.model))
    return segs, time.time() - t0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", required=True, help="reference transcript (.json, .txt or .rttm)")
    p.add_argument("--hyp", help="hypothesis transcript (.json from transcribe.py --out)")
    p.add_argument("--audio", help="transcribe this file now (timed, gives RTF)")
    p.add_argument("--hotwords", default="")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--save-hyp", help="with --audio: also save the transcript here (.json)")
    p.add_argument("--collar", type=float, default=0.25, help="DER collar in seconds (default 0.25)")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    args = p.parse_args()
    if bool(args.hyp) == bool(args.audio):
        p.error("give exactly one of --hyp or --audio")

    ref = load_segments(args.ref)
    result: dict = {"ref": args.ref}
    if args.audio:
        hyp, seconds = run_transcription(args)
        length = audio_seconds(args.audio)
        result.update(audio=args.audio, audio_s=round(length, 2), processing_s=round(seconds, 2),
                      rtf=round(seconds / max(length, 1e-9), 3))
        if args.save_hyp:
            Path(args.save_hyp).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_hyp).write_text(json.dumps(hyp, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        hyp = load_segments(args.hyp)
        result["hyp"] = args.hyp

    if any(s["text"] for s in ref):
        result["wer"] = wer(ref, hyp)
        result["cpwer"] = cpwer(ref, hyp)
    d = der(ref, hyp, args.collar)
    if d:
        result["der"] = d

    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(f"Reference: {args.ref}  ({len(ref)} turns)")
    if "rtf" in result:
        print(f"RTF    {result['rtf']:.3f}   ({result['processing_s']} s for {result['audio_s']} s of audio)")
    if "wer" in result:
        w, c = result["wer"], result["cpwer"]
        print(f"WER    {w['wer']:.1%}   ({w['errors']} errors / {w['ref_words']} words)")
        print(f"cpWER  {c['cpwer']:.1%}   speakers ref {c['ref_speakers']} / hyp {c['hyp_speakers']}, "
              f"map {c['speaker_map']}")
    if d:
        print(f"DER    {d['der']:.1%}   missed {d['missed']:.1%}, false alarm {d['false_alarm']:.1%}, "
              f"confusion {d['confusion']:.1%} (collar {d['collar_s']} s)")
    else:
        print("DER    n/a (reference has no timestamps)")


if __name__ == "__main__":
    main()
