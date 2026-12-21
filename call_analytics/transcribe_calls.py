"""M2b: transcribe stereo call recordings into one timeline (transcript.schema.json).

transcription_mode (config asr.transcription_mode):
  * per_channel (default): split the stereo file in memory, send each channel to the ASR model
    through the gateway with the existing client (client/transcribe.transcribe_bytes: hotwords,
    loop recovery), give every segment the role of its channel, and merge both channels by
    start time. A channel that is silent throughout is not sent. Needs stereo.
  * mono_mix: mix the channels (or take a mono file as it is) and send one request. Roles are
    unknown; the model's own speaker ids are kept (role_source "model"). Half the ASR work.

Non-speech tags the model writes ([Music], [Noise], ...) get speaker null. Hold time uses the
[Music] tags when there are any, else periods where both channels are silent for longer than
hold.silence_threshold_s, measured from the audio (stats.py; stats.hold_method says which).
The raw transcript goes to paths.raw_transcripts (restricted); `redact` takes it from there.

    python -m call_analytics transcribe [--limit N]
"""
from __future__ import annotations

import importlib.util
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Iterable

from .audio import CallAudio, is_silent, read_audio, require_stereo, resample, speech_intervals, to_wav_bytes
from .config import REPO_ROOT, Config
from .llm import batch_key, gateway_backend
from .safe import logged_stage
from .schemas import number_segments
from .manifest import Manifest
from .schemas import transcript_errors
from .stats import call_stats

log = logging.getLogger("call_analytics")
TAG = re.compile(r"^\[[A-Za-z][A-Za-z ]*\]$")


def load_client():
    """client/transcribe.py (not a package), loaded once."""
    spec = importlib.util.spec_from_file_location("pat_transcribe_client", REPO_ROOT / "client" / "transcribe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# An ASR function takes (wav bytes, hotwords) and returns segments in the client's format:
# {"speaker": "S1", "start": 0.0, "end": 4.2, "text": "..."}.
AsrFn = Callable[[bytes, list[str]], Iterable[dict]]


def gateway_asr(cfg: Config) -> AsrFn:
    """ASR through the gateway with the batch key. Waits on HTTP 429 like the LLM client."""
    client = load_client()
    from openai import RateLimitError
    key, base_url, model = batch_key(cfg), cfg.require("gateway.base_url"), cfg.require("asr.model")
    max_waits = int(cfg.get("asr.max_rate_waits", 10))

    def asr(wav: bytes, hotwords: list[str]) -> list[dict]:
        for wait in range(max_waits + 1):
            try:
                return list(client.transcribe_bytes(wav, "wav", hotwords=hotwords or None,
                                                    base_url=base_url, api_key=key, model=model))
            except RateLimitError as e:
                if wait == max_waits:
                    raise
                resp = getattr(e, "response", None)
                delay = float(resp.headers.get("retry-after", 5)) if resp is not None else 5.0
                log.info("Gateway rate limit on ASR; waiting %.0f s", delay)
                time.sleep(delay)
        return []
    return asr


def model_speaker(label: str | None) -> int | None:
    m = re.match(r"S(\d+)$", label or "")
    return int(m.group(1)) - 1 if m else None


def to_segments(raw: Iterable[dict], speaker: int | None, duration: float, tags: set[str],
                keep_model_speaker: bool = True) -> list[dict]:
    """Client segments -> transcript segments for one speaker (None: use the model's id)."""
    out = []
    for seg in raw:
        text = seg["text"].strip()
        if not text:
            continue
        start = min(max(0.0, float(seg["start"])), duration)
        end = min(max(start, float(seg["end"])), duration)
        is_tag = text in tags or bool(TAG.match(text))
        ms = model_speaker(seg.get("speaker"))
        item = {"start": round(start, 2), "end": round(end, 2),
                "speaker": None if is_tag else (ms if speaker is None else speaker), "text": text}
        if keep_model_speaker and not is_tag:
            item["model_speaker"] = ms
        out.append(item)
    return out


def merge(*channels: list[dict]) -> list[dict]:
    """One timeline: by start time, then end; tags shared by both channels kept once."""
    seen, out = set(), []
    for seg in sorted((s for ch in channels for s in ch), key=lambda s: (s["start"], s["end"])):
        if seg["speaker"] is None:
            key = (seg["text"], seg["start"], seg["end"])
            if key in seen:
                continue
            seen.add(key)
        out.append(seg)
    return out


def transcribe_audio(audio: CallAudio, cfg: Config, asr: AsrFn, mode: str | None = None) -> tuple[list[dict], list[dict], list[str]]:
    """(speakers, segments, notes) for one recording."""
    mode = mode or cfg.get("asr.transcription_mode", "per_channel")
    tags = set(cfg.get("non_speech_tags", []))
    hotwords = cfg.hotwords()
    target_sr = cfg.get("asr.resample_hz")
    silence = float(cfg.get("asr.silent_channel_dbfs", -50))
    notes = []

    def send(x) -> list[dict]:
        y, sr = resample(x, audio.sample_rate, target_sr)
        return list(asr(to_wav_bytes(y, sr), hotwords))

    if mode == "per_channel":
        require_stereo(audio, "recording")
        roles = {cfg.agent_channel: "agent", cfg.customer_channel: "customer"}
        speakers = [{"id": i, "role": roles[ch], "role_source": "channel", "channel": ch}
                    for i, ch in enumerate((cfg.agent_channel, cfg.customer_channel))]
        per_channel = []
        for sp in speakers:
            x = audio.channel(sp["channel"])
            if is_silent(x, silence):
                notes.append(f"{sp['role']} channel {sp['channel']} silent: not sent to ASR")
                per_channel.append([])
                continue
            per_channel.append(to_segments(send(x), sp["id"], audio.duration_s, tags))
        return speakers, merge(*per_channel), notes

    if mode == "mono_mix":
        segs = to_segments(send(audio.mono_mix()), None, audio.duration_s, tags, keep_model_speaker=False)
        ids = sorted({s["speaker"] for s in segs if s["speaker"] is not None}) or [0]
        speakers = [{"id": i, "role": "unknown", "role_source": "model", "channel": None} for i in ids]
        return speakers, merge(segs), notes

    raise ValueError(f"asr.transcription_mode must be per_channel or mono_mix, got {mode!r}")


def build_transcript(row, audio: CallAudio, speakers: list[dict], segments: list[dict], cfg: Config,
                     mode: str, asr_backend: str = "unknown") -> dict:
    hold_cfg = cfg.get("hold", {}) or {}
    th = float(hold_cfg.get("silence_dbfs", -45))
    speech = [iv for c in range(audio.channels) for iv in speech_intervals(audio.channel(c), audio.sample_rate, th)]
    stats = call_stats(segments, speakers, hold_cfg.get("music_tags", ["[Music]"]),
                       float(hold_cfg.get("silence_threshold_s", 10)), speech)
    return {
        "call_id": row["file_id"],
        "synthetic": bool(row["synthetic"]),
        "origin": row["origin"],
        "source": {"type": row["source_type"], "file_name": row["file_name"], "sha256": row["sha256"]},
        "audio": {"duration_s": round(audio.duration_s, 2), "channels": audio.channels,
                  "sample_rate_hz": audio.sample_rate},
        "processing": {"asr_model": cfg.require("asr.model"), "asr_backend": asr_backend, "transcription_mode": mode,
                       "hotwords_version": cfg.get("asr.hotwords_version"), "redaction": None,
                       "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "speakers": speakers,
        "segments": number_segments(segments),
        "stats": stats,
        "redactions": {},
    }


@dataclass
class TranscribeSummary:
    done: int = 0
    failed: int = 0
    notes: int = 0

    def line(self) -> str:
        return f"transcribed {self.done}, failed {self.failed}" + (f" ({self.notes} with notes, see -v)" if self.notes else "")


@logged_stage("transcribe")
def run_transcription(cfg: Config, manifest: Manifest, limit: int | None = None, asr: AsrFn | None = None,
                      workers: int | None = None, asr_backend: str | None = None) -> TranscribeSummary:
    rows = manifest.pending("transcribe", limit)
    s = TranscribeSummary()
    if not rows:
        return s
    if asr is None:
        asr = gateway_asr(cfg)
        asr_backend = asr_backend or gateway_backend(cfg, batch_key(cfg), alias=cfg.require("asr.model"))
    asr_backend = asr_backend or "unknown"              # never guessed
    mode = cfg.get("asr.transcription_mode", "per_channel")
    out_dir = cfg.path("raw_transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = cfg.get("non_speech_tags", [])

    def one(row) -> tuple[bool, int]:
        fid = row["file_id"]
        try:
            audio = read_audio(row["audio_path"])
            speakers, segments, notes = transcribe_audio(audio, cfg, asr, mode)
            for n in notes:
                log.info("%s: %s", fid, n)
            doc = build_transcript(row, audio, speakers, segments, cfg, mode, asr_backend)
            errors = transcript_errors(doc, tags)
            if errors:
                raise ValueError("transcript does not match the schema: " + "; ".join(errors[:3]))
            tmp = out_dir / f"{fid}.json.tmp"
            tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(out_dir / f"{fid}.json")
            manifest.mark_done(fid, "transcribe")
            return True, len(notes)
        except Exception as e:  # bad audio, gateway or network errors: one call must not stop the batch
            manifest.mark_failed(fid, "transcribe", e)
            log.error("Transcription failed for %s (%s): %s", fid, row["file_name"], e)
            return False, 0

    with ThreadPoolExecutor(max_workers=workers or int(cfg.get("asr.workers", 2))) as pool:
        for ok, n_notes in pool.map(one, rows):
            s.done += ok
            s.failed += not ok
            s.notes += bool(n_notes)
    return s
