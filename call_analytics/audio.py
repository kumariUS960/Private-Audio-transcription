"""Stereo call audio: read, split into agent and customer channels, mix, measure speech.

Calls are recorded in stereo with the agent on one channel and the customer on the other
(channels.agent_channel in config; confirm with the business). Everything happens in memory:
no split files are written, so no extra copies of call audio exist on disk.
"""
from __future__ import annotations

import io
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .safe import SafeError


class AudioError(SafeError, ValueError):
    """The file cannot be used as call audio (unreadable, wrong channel count, empty)."""


@dataclass
class CallAudio:
    data: np.ndarray        # float32, shape (frames, channels)
    sample_rate: int

    @property
    def channels(self) -> int:
        return self.data.shape[1]

    @property
    def duration_s(self) -> float:
        return self.data.shape[0] / self.sample_rate

    def channel(self, index: int) -> np.ndarray:
        return self.data[:, index]

    def mono_mix(self) -> np.ndarray:
        """Both channels averaged (for transcription_mode: mono_mix)."""
        return self.data.mean(axis=1)


def read_audio(path: str | Path) -> CallAudio:
    """Read with soundfile (wav, flac, ogg, mp3); other formats (m4a) are decoded with ffmpeg."""
    path = Path(path)
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError) as e:
        if not shutil.which("ffmpeg"):
            raise AudioError(f"Cannot read {path.name} (install ffmpeg for this format)") from e
        proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "wav", "-"],
                              capture_output=True)
        if proc.returncode != 0:
            raise AudioError(f"Cannot read {path.name}: ffmpeg could not decode it") from e
        data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
    if data.shape[0] == 0:
        raise AudioError(f"{path.name} has no audio")
    return CallAudio(data, int(sr))


def require_stereo(audio: CallAudio, name: str) -> None:
    if audio.channels != 2:
        raise AudioError(f"{name} has {audio.channels} channel(s); per_channel transcription needs stereo "
                         "(agent and customer on separate channels). Use transcription_mode: mono_mix "
                         "for mono recordings.")


def resample(x: np.ndarray, sr_in: int, sr_out: int | None) -> tuple[np.ndarray, int]:
    """Whole-signal FFT resampling (no extra dependency). sr_out None keeps the rate."""
    if not sr_out or sr_out == sr_in:
        return x, sr_in
    n_out = int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(x)
    keep = n_out // 2 + 1
    spec = spec[:keep] if keep <= len(spec) else np.pad(spec, (0, keep - len(spec)))
    y = np.fft.irfft(spec, n_out) * (n_out / len(x))
    return y.astype(np.float32), sr_out


def to_wav_bytes(x: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1.0, 1.0), sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(rms) if rms > 0 else -200.0


def is_silent(x: np.ndarray, threshold_dbfs: float) -> bool:
    """True when the whole channel stays below the threshold (no speech to transcribe)."""
    return dbfs(x) < threshold_dbfs


def speech_intervals(x: np.ndarray, sample_rate: int, threshold_dbfs: float,
                     frame_s: float = 0.03, min_gap_s: float = 0.3) -> list[tuple[float, float]]:
    """Periods where the channel is louder than the threshold, from 30 ms frame energy.

    A simple energy detector, used only for the both-channels-silent hold fallback; gaps
    shorter than min_gap_s are bridged so pauses between words do not count as silence.
    """
    frame = max(1, int(frame_s * sample_rate))
    n = len(x) // frame
    if n == 0:
        return []
    frames = x[: n * frame].reshape(n, frame).astype(np.float64)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    loud = 20 * np.log10(np.maximum(rms, 1e-10)) >= threshold_dbfs
    out: list[list[float]] = []
    for i in np.flatnonzero(loud):
        start, end = i * frame / sample_rate, (i + 1) * frame / sample_rate
        if out and start - out[-1][1] <= min_gap_s:
            out[-1][1] = end
        else:
            out.append([start, end])
    return [(round(a, 2), round(b, 2)) for a, b in out]
