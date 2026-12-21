"""M4: one LLM analysis per redacted call.

Reads ONLY redacted transcripts (paths.transcripts), never the restricted raw folder. For each
call: build the prompt (severity rubric included), ask the model through the gateway for JSON
matching analysis.schema.json, retry bad answers (llm.py), check every evidence quote against
the redacted transcript text, then ask a second time for the scenario (classify.py, M5), and
store the result as paths.analysis/<call_id>.json.
The analysis file is separate from the transcript, so calls can be re-analysed without
transcribing or redacting again:

    python -m call_analytics analyse [--limit N] [--reanalyse]
"""
from __future__ import annotations

import copy
import json
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .config import Config
from .llm import LLMClient, LLMError
from .safe import SafeError, logged_stage, safe_error
from .manifest import Manifest
from .classify import ScenarioList, classify_call, load_scenarios, set_scenario
from .prompts import CLASSIFY_PROMPT_VERSION, PROMPT_VERSION, build_messages
from .schemas import load_schema

log = logging.getLogger("call_analytics")


# ---- settings ---------------------------------------------------------------------
def load_rubric(cfg: Config) -> dict:
    path = cfg.resolve(cfg.get("analysis.severity_file", "config/severity.yaml"))
    rubric = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = [lvl["name"] for lvl in rubric.get("levels", [])]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{path}: needs a list of levels with unique names")
    return rubric


def analysis_schema(rubric: dict) -> dict:
    """analysis.schema.json with the severity levels from the rubric."""
    schema = copy.deepcopy(load_schema("analysis"))
    for key in ("$schema", "$id", "title", "description"):
        schema.pop(key, None)
    schema["properties"]["problems"]["items"]["properties"]["severity"]["enum"] = \
        [lvl["name"] for lvl in rubric["levels"]]
    return schema


def without_sentiment(schema: dict) -> dict:
    """The schema the model gets when the call has no customer speech or unknown roles."""
    s = copy.deepcopy(schema)
    s["properties"].pop("sentiment", None)
    s["required"] = [k for k in s["required"] if k != "sentiment"]
    return s


def speech_status(doc: dict) -> str:
    """customer_present, no_customer_speech (customer channel silent or no customer lines),
    or roles_unknown (mono_mix: nobody is known to be agent or customer)."""
    roles = {s["id"]: s["role"] for s in doc["speakers"]}
    if not any(r in ("agent", "customer") for r in roles.values()):
        return "roles_unknown"
    if not any(roles.get(seg["speaker"]) == "customer" for seg in doc["segments"]):
        return "no_customer_speech"
    return "customer_present"


# ---- evidence checks --------------------------------------------------------------
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def normalise(text: str) -> str:
    """For the loose match: same words, ignoring case, punctuation and spacing."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    text = re.sub(r"[^\w<>' ]+", " ", text)
    return " ".join(text.split())


def find_quote(quote: str, segments: list[dict]) -> tuple[str, dict | None]:
    """("exact" | "normalised" | "not_found", the segment it was found in)."""
    q = quote.strip()
    if not q:
        return "not_found", None
    for seg in segments:
        if q in seg["text"]:
            return "exact", seg
    nq = normalise(q)
    if nq:
        for seg in segments:
            if re.search(r"(?<!\w)" + re.escape(nq) + r"(?!\w)", normalise(seg["text"])):
                return "normalised", seg
    return "not_found", None


def evidence_items(result: dict) -> list[tuple[str, str, float | None, str | None]]:
    """(path, quote, claimed start, role it must come from) for every piece of evidence."""
    items = []
    for i, p in enumerate(result["problems"]):
        items.append((f"problems/{i}/evidence", p["evidence"]["quote"], p["evidence"]["start"], None))
    for i, s in enumerate(result["resolution"]["steps"]):
        items.append((f"resolution/steps/{i}/evidence", s["evidence"]["quote"], s["evidence"]["start"], None))
    if result.get("sentiment"):
        for part in ("start", "middle", "end"):
            items.append((f"sentiment/{part}/evidence", result["sentiment"][part]["evidence"], None, "customer"))
    return items


def check_evidence(result: dict, doc: dict, tolerance_s: float = 2.0) -> list[dict]:
    """Check every quote against the REDACTED transcript the model was given."""
    roles = {s["id"]: s["role"] for s in doc["speakers"]}
    speech = [s for s in doc["segments"] if s["speaker"] is not None]
    seg_id = {id(s): s.get("id", i) for i, s in enumerate(doc["segments"])}      # position for files without ids
    checks = []
    for path, quote, start, role in evidence_items(result):
        pool = [s for s in speech if roles.get(s["speaker"]) == role] if role else speech
        match, seg = find_quote(quote, pool)
        if match == "not_found" and role:           # found, but in the wrong speaker's line?
            other, _ = find_quote(quote, speech)
            if other != "not_found":
                match = "wrong_speaker"
        check = {"path": path, "quote": quote, "match": match}
        if seg is not None:
            check["segment_id"] = seg_id[id(seg)]
            check["segment_start"] = seg["start"]
            check["segment_end"] = seg["end"]
            if start is not None:
                check["start_ok"] = abs(seg["start"] - start) <= tolerance_s
        checks.append(check)
    return checks


def flags_for(result: dict, checks: list[dict]) -> list[str]:
    flags = []
    for c in checks:
        if c["match"] in ("not_found", "wrong_speaker"):
            flags.append(f"quote_{c['match']}: {c['path']}")
        elif c.get("start_ok") is False:
            flags.append(f"quote_start_mismatch: {c['path']}")
    n = len(result["call_reason"].split())
    if not 15 <= n <= 20:
        flags.append(f"call_reason_length: {n} words (want 15 to 20)")
    return flags


# ---- one call -----------------------------------------------------------------------
def analyse_call(doc: dict, llm: LLMClient, rubric: dict, schema: dict, tolerance_s: float = 2.0,
                 scenarios: ScenarioList | None = None) -> dict:
    """Two LLM calls: extraction (fields of analysis.schema.json), then the scenario (M5).

    Without customer speech, or with unknown roles (mono_mix), sentiment is not asked for and
    is stored as null; the call gets a `no_customer_speech` or `roles_unknown` flag instead of
    quote flags for sentiment it could not have."""
    speech = speech_status(doc)
    with_sentiment = speech == "customer_present"
    messages = build_messages(doc, rubric, speech)
    res = llm.complete_json(messages, schema if with_sentiment else without_sentiment(schema), name="call_analysis")
    data = dict(res.data)
    if not with_sentiment:
        data["sentiment"] = None
    checks = check_evidence(data, doc, tolerance_s)
    flags = flags_for(data, checks) + ([] if with_sentiment else [speech])
    result = {
        "call_id": doc["call_id"],
        **data,
        "meta": {
            "synthetic": doc["synthetic"],
            "origin": doc.get("origin", "synthetic_text" if doc["synthetic"] else "real"),
            "speech": speech,
            "model": llm.model,
            "backend": llm.backend,
            "prompt_version": PROMPT_VERSION,
            "classify_prompt_version": CLASSIFY_PROMPT_VERSION,
            "severity_rubric_version": rubric.get("version"),
            "transcript_redaction": doc["processing"].get("redaction"),
            "attempts": res.attempts,
            "temperature": res.temperature,
            "failed_attempts": res.errors,
            "analysed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "evidence_checks": checks,
            "quotes_found": sum(c["match"] in ("exact", "normalised") for c in checks),
            "quotes_total": len(checks),
            "flags": flags,
        },
    }
    if scenarios is not None:
        try:
            scenario, meta = classify_call(doc, llm, scenarios)
        except LLMError as e:
            # keep the extraction; mark the scenario so it is counted apart from Other and retried
            # by `classify`
            log.warning("Scenario failed for %s, stored as %s: %s", doc["call_id"], scenarios.unclassified, e)
            scenario, meta = scenarios.unclassified, {"list_version": scenarios.version, "error": safe_error(e)}
        result = set_scenario(result, scenario, meta)
    return result


# ---- batch stage --------------------------------------------------------------------
@dataclass
class AnalyseSummary:
    done: int = 0
    failed: int = 0
    flagged: int = 0
    in_other: int = 0
    other: str = "Other"
    unclassified: int = 0

    def line(self) -> str:
        share = f"; {self.in_other} of {self.done} in {self.other} ({self.in_other / self.done:.0%})" if self.done else ""
        uncl = f"; {self.unclassified} Unclassified (scenario call failed; rerun classify)" if self.unclassified else ""
        return f"analysed {self.done} ({self.flagged} with flags), failed {self.failed}{share}{uncl}"


@logged_stage("analyse")
def run_analysis(cfg: Config, manifest: Manifest, limit: int | None = None, llm: LLMClient | None = None,
                 reanalyse: bool = False, workers: int | None = None) -> AnalyseSummary:
    if reanalyse:
        n = manifest.requeue("analyse")
        log.info("Re-analysing %d calls", n)
    rows = manifest.pending("analyse", limit)
    s = AnalyseSummary()
    if not rows:
        return s
    rubric = load_rubric(cfg)
    schema = analysis_schema(rubric)
    scenarios = load_scenarios(cfg)
    s.other = scenarios.other
    llm = llm or LLMClient(cfg)
    in_dir, out_dir = cfg.path("transcripts"), cfg.path("analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    tolerance = float(cfg.get("analysis.quote_start_tolerance_s", 2.0))

    def one(row) -> tuple[str, bool, int, str | None]:
        fid = row["file_id"]
        try:
            doc = json.loads((in_dir / f"{fid}.json").read_text(encoding="utf-8"))
            if not doc["processing"].get("redaction"):
                raise SafeError("transcript is not redacted; refusing to analyse it")
            result = analyse_call(doc, llm, rubric, schema, tolerance, scenarios)
            _write(out_dir / f"{fid}.json", result)
            manifest.mark_done(fid, "analyse")
            return fid, True, len(result["meta"]["flags"]), result["scenario"]
        except Exception as e:  # one bad call must not stop the batch
            manifest.mark_failed(fid, "analyse", e)
            log.error("Analysis failed for %s: %s", fid, e)
            return fid, False, 0, None

    with ThreadPoolExecutor(max_workers=workers or int(cfg.get("llm.workers", 2))) as pool:
        for fid, ok, n_flags, scenario in pool.map(one, rows):
            if ok:
                s.done += 1
                s.flagged += bool(n_flags)
                s.in_other += scenario == scenarios.other
                s.unclassified += scenario == scenarios.unclassified
            else:
                s.failed += 1
    return s


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
