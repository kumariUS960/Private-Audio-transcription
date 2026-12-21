"""JSON schemas for call analytics files, plus checks a JSON schema cannot express."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def schema_errors(doc: dict, name: str) -> list[str]:
    """JSON schema problems as readable strings, [] if the document is valid."""
    validator = Draft202012Validator(load_schema(name))
    return [f"{'/'.join(map(str, e.absolute_path)) or '(root)'}: {e.message}"
            for e in sorted(validator.iter_errors(doc), key=lambda e: list(e.absolute_path))]


def number_segments(segments: list[dict]) -> list[dict]:
    """The same segments with "id" 0, 1, 2... in list order (call after sorting). The public reference
    to a segment is the call id plus this id, and it is kept through redaction."""
    return [{"id": i, **{k: v for k, v in seg.items() if k != "id"}} for i, seg in enumerate(segments)]


def transcript_errors(doc: dict, non_speech_tags: list[str] | None = None) -> list[str]:
    """Schema errors, then consistency checks: time order, speakers, tags, durations."""
    errors = schema_errors(doc, "transcript")
    if errors:
        return errors
    ids = [s["id"] for s in doc["speakers"]]
    if len(set(ids)) != len(ids):
        errors.append("speakers: ids are not unique")
    duration = doc["audio"]["duration_s"]
    tags = set(non_speech_tags or [])
    prev_start = -1.0
    with_id = [("id" in seg) for seg in doc["segments"]]
    if any(with_id) and not all(with_id):
        errors.append("segments: some have an id and some do not")
    for i, seg in enumerate(doc["segments"]):
        where = f"segments/{i}"
        if "id" in seg and seg["id"] != i:
            errors.append(f"{where}: id {seg['id']} should be {i} (ids are 0, 1, 2... in order)")
        if seg["end"] < seg["start"]:
            errors.append(f"{where}: end {seg['end']} is before start {seg['start']}")
        if seg["end"] > duration + 0.01:
            errors.append(f"{where}: ends at {seg['end']} after the audio ends ({duration})")
        if seg["start"] < prev_start:
            errors.append(f"{where}: not sorted by start time")
        prev_start = seg["start"]
        if seg["speaker"] is None:
            if tags and seg["text"] not in tags:
                errors.append(f"{where}: speaker is null but text {seg['text']!r} is not a non-speech tag")
        elif seg["speaker"] not in ids:
            errors.append(f"{where}: speaker {seg['speaker']} is not in speakers")
        elif tags and seg["text"] in tags:
            errors.append(f"{where}: non-speech tag {seg['text']} must have speaker null")
    return errors
