"""Turn the hand-written dialogues in fixtures/dialogues.yaml into transcript JSON files.

    python3 fixtures/build_fixtures.py            # writes fixtures/transcripts/syn_*.json
    python3 fixtures/build_fixtures.py --check    # fails if the JSON files are out of date

The words are hand-written; only the timing is generated. Each turn lasts as long as its
words take to say at a normal phone pace (about 130 words a minute), with short gaps
between turns, overlaps for interruptions, and explicit hold music or silence. Random
variation is seeded by the call id, so the output is the same on every run.
Stats (talk time, hold time and method) come from call_analytics/stats.py, the same
code the real pipeline uses.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from call_analytics.config import load_config  # noqa: E402
from call_analytics.schemas import transcript_errors  # noqa: E402
from call_analytics.stats import call_stats  # noqa: E402

DIALOGUES = ROOT / "fixtures" / "dialogues.yaml"
OUT_DIR = ROOT / "fixtures" / "transcripts"
PROCESSED_AT = "2026-12-16T00:00:00Z"     # fixed, so rebuilding does not change the files
WORDS_PER_S = {"agent": 2.3, "customer": 2.1}
RING_S = 1.2                              # silence before the agent answers
TAIL_S = 1.5                              # after the last word, before the line closes


def parse_line(raw: str) -> tuple[str, str | float, bool]:
    """'A: text' -> ('agent', text, False); 'C~: text' -> overlap; 'music: 45' -> ('music', 45.0, False)."""
    key, _, value = raw.partition(":")
    key, value = key.strip(), value.strip()
    if key in ("music", "noise", "silence"):
        return key, float(value), False
    overlap = key.endswith("~")
    who = {"A": "agent", "C": "customer"}.get(key.rstrip("~"))
    if who is None or not value:
        raise ValueError(f"Cannot read dialogue line: {raw!r}")
    return who, value, overlap


def build_call(call: dict, cfg) -> dict:
    rng = random.Random(call["call_id"])
    agent_ch = cfg.agent_channel
    speakers = [
        {"id": 0, "role": "agent", "role_source": "channel", "channel": agent_ch},
        {"id": 1, "role": "customer", "role_source": "channel", "channel": 1 - agent_ch},
    ]
    speaker_id = {"agent": 0, "customer": 1}
    segments: list[dict] = []
    cursor = RING_S          # end of the latest sound
    last_speech_start = 0.0

    for raw in call["lines"]:
        kind, value, overlap = parse_line(raw)
        if kind == "silence":
            cursor += value
            continue
        if kind in ("music", "noise"):
            start = cursor + 0.6
            end = start + value
            segments.append({"start": start, "end": end, "speaker": None,
                             "text": "[Music]" if kind == "music" else "[Noise]"})
            cursor = end
            continue
        words = len(value.split())
        duration = max(1.0, words / WORDS_PER_S[kind] * rng.uniform(0.92, 1.08))
        if overlap:      # starts before the other person has finished
            start = max(last_speech_start + 0.5, cursor - rng.uniform(0.6, 1.2))
        else:
            start = cursor + rng.uniform(0.4, 1.4)
        end = start + duration
        segments.append({"start": start, "end": end, "speaker": speaker_id[kind], "text": value})
        last_speech_start = start
        cursor = max(cursor, end)

    for s in segments:
        s["start"], s["end"] = round(s["start"], 2), round(s["end"], 2)
    segments.sort(key=lambda s: s["start"])
    stats = call_stats(segments, speakers, cfg.get("hold.music_tags", ["[Music]"]),
                       cfg.get("hold.silence_threshold_s", 10))
    return {
        "call_id": call["call_id"],
        "synthetic": True,
        "source": {"type": "fixture", "file_name": call["file_name"], "sha256": None},
        "audio": {"duration_s": round(cursor + TAIL_S, 2), "channels": 2, "sample_rate_hz": 8000},
        "processing": {"asr_model": "synthetic-fixture", "transcription_mode": "fixture",
                       "hotwords_version": None, "redaction": None, "processed_at": PROCESSED_AT},
        "speakers": speakers,
        "segments": segments,
        "stats": stats,
        "redactions": {},
    }


def render(doc: dict) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check", action="store_true", help="Only check the files are up to date")
    args = p.parse_args()
    cfg = load_config()
    calls = yaml.safe_load(DIALOGUES.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stale = []
    for call in calls:
        doc = build_call(call, cfg)
        errors = transcript_errors(doc, cfg.get("non_speech_tags"))
        if errors:
            print(f"{call['call_id']}: " + "; ".join(errors), file=sys.stderr)
            return 1
        out = OUT_DIR / f"{call['call_id']}.json"
        text = render(doc)
        if args.check:
            if not out.exists() or out.read_text(encoding="utf-8") != text:
                stale.append(out.name)
            continue
        out.write_text(text, encoding="utf-8")
        st = doc["stats"]
        print(f"{out.name}: {doc['audio']['duration_s'] / 60:4.1f} min, {len(doc['segments']):2d} segments, "
              f"hold {st['hold_time_s']:5.1f} s ({st['hold_method']})")
    if stale:
        print("Out of date, run python3 fixtures/build_fixtures.py: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
