"""Build synthetic stereo call recordings from the demo clips in samples/ (no real calls).

    python fixtures/audio/make_stereo.py [--out data/test_audio]

The files are written to a git-ignored folder (default data/test_audio) and are not committed.
Next to each one goes <file>.synthetic.json; ingest reads it and marks the recording
origin "synthetic_audio", so status and the dashboard can tell it from real calls.
Channel 0 is the agent and channel 1 the customer (the default channels.agent_channel).

Files:
  tm_agent_only.wav      team_meeting.wav on the agent channel, silence on the customer channel
  two_party_hold.wav     agent clip, 15 s with both channels silent (hold), customer clip, agent clip
  two_party_hold_8k.wav  the same at 8 kHz (telephone quality)
  mono_demo.wav          a mono file, to check per_channel refuses it with a clear error
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from call_analytics.audio import resample, speech_intervals  # noqa: E402

SAMPLES = ROOT / "samples"
SR = 16000
HOLD_S = 15.0


def clip(name: str) -> np.ndarray:
    data, sr = sf.read(SAMPLES / name, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    return resample(mono, sr, SR)[0]


def trimmed(x: np.ndarray) -> np.ndarray:
    """The clip without its own leading and trailing quiet, so the only silence in a built call
    is the silence placed on purpose (the hold)."""
    iv = speech_intervals(x, SR, -45)
    return x[int(iv[0][0] * SR): int(iv[-1][1] * SR)] if iv else x


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def stereo(agent: np.ndarray, customer: np.ndarray) -> np.ndarray:
    n = max(len(agent), len(customer))
    return np.stack([np.pad(agent, (0, n - len(agent))), np.pad(customer, (0, n - len(customer)))], axis=1)


def write(out: Path, name: str, data: np.ndarray, sr: int, layout: list[str], sources: list[str]) -> None:
    path = out / name
    sf.write(path, data, sr, subtype="PCM_16")
    meta = {"synthetic_audio": True, "built_by": "fixtures/audio/make_stereo.py", "sources": sources,
            "sample_rate_hz": sr, "channels": 1 if data.ndim == 1 else data.shape[1],
            "duration_s": round(len(data) / sr, 2), "layout": layout}
    path.with_name(path.name + ".synthetic.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{path}  {meta['duration_s']} s  {sr} Hz  {meta['channels']} ch")


def build(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    tm = clip("team_meeting.wav")
    write(out, "tm_agent_only.wav", stereo(tm, silence(len(tm) / SR)), SR,
          ["ch0 (agent): team_meeting.wav", "ch1 (customer): silence"], ["samples/team_meeting.wav"])

    # "aud 3.wav" is not used: it has 16 s of silence inside and at the end, which would add hold time
    a1, c1, a2 = trimmed(clip("audio 1.wav")), trimmed(clip("aud 4.wav")[: 30 * SR]), trimmed(clip("audi 2.wav"))
    gap = silence(0.5)
    hold = silence(HOLD_S)
    agent = np.concatenate([a1, hold, silence(len(c1) / SR), gap, a2])
    customer = np.concatenate([silence(len(a1) / SR), hold, c1, gap, silence(len(a2) / SR)])
    # 3 s of quiet before the first and after the last words: not hold
    agent = np.concatenate([silence(3), agent, silence(3)])
    customer = np.concatenate([silence(3), customer, silence(3)])
    two = stereo(agent, customer)
    layout = ["ch0 (agent): audio 1.wav, then audi 2.wav after the customer",
              f"both channels silent for {HOLD_S:.0f} s after the first agent clip (hold)",
              "ch1 (customer): first 30 s of aud 4.wav after the hold",
              "3 s of silence on both channels at the start and the end (not hold)",
              "each clip trimmed of its own leading and trailing quiet"]
    sources = ["samples/audio 1.wav", "samples/aud 4.wav", "samples/audi 2.wav"]
    write(out, "two_party_hold.wav", two, SR, layout, sources)
    eight = np.stack([resample(two[:, c], SR, 8000)[0] for c in range(2)], axis=1)
    write(out, "two_party_hold_8k.wav", eight, 8000, layout + ["resampled to 8 kHz"], sources)

    write(out, "mono_demo.wav", clip("audio 1.wav"), SR, ["mono: audio 1.wav"], ["samples/audio 1.wav"])
    return sorted(out.glob("*.wav"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "data" / "test_audio")
    build(p.parse_args().out)
