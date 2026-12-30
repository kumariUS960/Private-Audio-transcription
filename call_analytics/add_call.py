"""Add one call given in the app to "My calls": redact, analyse, store.

"My calls" is its own database, apart from the sample data, so `load-db` never touches it. The unredacted text is
held in memory only; nothing unredacted is written. Test recordings only (project rule), so calls are stored as
synthetic_audio.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from .analyse import analyse_call, analysis_schema, load_rubric
from .classify import load_scenarios
from .config import REPO_ROOT, Config
from .db import connect, load_call, load_scenarios_table
from .llm import LLMClient
from .redact import Redactor
from .schemas import number_segments, transcript_errors
from .stats import call_stats

ORIGIN = "synthetic_audio"


def db_path(cfg: Config) -> Path:
    return cfg.path("analytics_db").with_name("my_calls.sqlite")


def _audio_info(audio: bytes, last_end: float) -> dict:
    try:
        import soundfile as sf
        info = sf.info(io.BytesIO(audio))
        return {"duration_s": round(info.duration, 2), "channels": min(info.channels, 2),
                "sample_rate_hz": info.samplerate}
    except Exception:  # a format soundfile cannot read (m4a): take the length from the transcript
        return {"duration_s": max(last_end, 0.1), "channels": 1, "sample_rate_hz": 16000}


def build_doc(cfg: Config, segments: list[dict], file_name: str, audio: bytes, agent: str,
              asr_model: str) -> dict:
    """A transcript document from the Transcribe page's segments ({"speaker": "S1", start, end, text}).
    agent: the speaker label that is the agent; every other speaker is the customer."""
    labels = list(dict.fromkeys(s["speaker"] for s in segments))
    if not labels:
        raise ValueError("there is no speech in this transcript")
    ids = {label: i for i, label in enumerate(labels)}
    speakers = [{"id": ids[x], "role": "agent" if x == agent else "customer", "role_source": "model",
                 "channel": None} for x in labels]
    turns = [{"start": s["start"], "end": s["end"], "speaker": ids[s["speaker"]], "text": s["text"]}
             for s in sorted(segments, key=lambda s: s["start"]) if s["text"].strip()]
    number_segments(turns)
    digest = hashlib.sha256(audio).hexdigest()
    return {
        "call_id": "call_" + digest[:16], "synthetic": True, "origin": ORIGIN,
        "source": {"type": "local_folder", "file_name": file_name, "sha256": digest},
        "audio": _audio_info(audio, max(s["end"] for s in turns)),
        "processing": {"asr_model": asr_model, "hotwords_version": None, "redaction": None,
                       "processed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "speakers": speakers, "segments": turns,
        "stats": call_stats(turns, speakers, cfg.get("non_speech_tags"),
                            float(cfg.get("hold.silence_threshold_s", 10))),
        "redactions": {},
    }


def stand_in_llm(cfg: Config) -> LLMClient:
    """The keyword-rule mock, run inside this process, for when no text model answers."""
    spec = importlib.util.spec_from_file_location("mock_llm", REPO_ROOT / "gateway" / "mock_llm.py")
    mock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mock)

    def create(**body):
        message = SimpleNamespace(content=mock.respond(body))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return LLMClient(cfg, client=client, backend="mock-llm")


def add_call(cfg: Config, doc: dict, redactor: Redactor | None = None, llm: LLMClient | None = None) -> dict:
    """Redact, analyse and store one transcript. The same call again replaces itself.
    Returns {"call_id", "scenario", "severity", "outcome", "backend", "removed"}."""
    redactor = redactor or Redactor(cfg)
    red, _ = redactor.redact_transcript(doc)
    errors = transcript_errors(red, cfg.get("non_speech_tags"))
    if errors:
        raise ValueError("the transcript is not valid: " + "; ".join(errors[:3]))
    rubric, scenarios = load_rubric(cfg), load_scenarios(cfg)
    schema = analysis_schema(rubric)
    tolerance = float(cfg.get("analysis.quote_start_tolerance_s", 2.0))
    try:
        analysis = analyse_call(red, llm or LLMClient(cfg), rubric, schema, tolerance, scenarios)
    except Exception:  # no gateway, key or text model: use the stand-in, and say so in "backend"
        if llm is not None:
            raise
        analysis = analyse_call(red, stand_in_llm(cfg), rubric, schema, tolerance, scenarios)
    ranks = {level["name"]: i for i, level in enumerate(rubric["levels"])}
    conn = connect(db_path(cfg))
    try:
        with conn:
            load_scenarios_table(conn, scenarios)
            load_call(conn, analysis, red, ORIGIN, ranks)
    finally:
        conn.close()
    worst = min((p["severity"] for p in analysis["problems"]), key=lambda s: ranks.get(s, len(ranks)), default=None)
    return {"call_id": red["call_id"], "scenario": analysis.get("scenario"), "severity": worst,
            "outcome": analysis["resolution"]["outcome"], "backend": analysis["meta"]["backend"],
            "removed": sum(red["redactions"].values())}


def saved_raw_doc(run: Path, file_name: str) -> dict | None:
    """The saved speech model transcript of a sample call, by audio file name."""
    for path in (run / "restricted" / "raw").glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("synthetic") is True and doc["source"]["file_name"] == file_name:
            return doc
    return None


def clear(cfg: Config) -> None:
    """Empty "My calls"."""
    path = db_path(cfg)
    if not path.is_file():
        return
    conn = connect(path)
    try:
        with conn:
            conn.execute("DELETE FROM calls")
    finally:
        conn.close()
