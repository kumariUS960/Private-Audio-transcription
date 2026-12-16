"""M5: classify each call into one scenario from config/scenarios.yaml.

The second LLM call per recording (plan decision 5). The model must pick exactly one name:
the options are a JSON-schema `enum`, so a guided-decoding backend (vLLM) cannot answer
anything else, and the answer is validated again here. The named options are shuffled per
call to spread position bias, with a seed from the call id so reruns give the same order;
`Other` stays last as the fallback. Runs inside `analyse` after extraction, and on its own
(`python -m call_analytics classify`) to reclassify analysed calls after the list changes.
"""
from __future__ import annotations

import json
import logging
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import Config
from .llm import LLMClient
from .prompts import build_classify_messages

log = logging.getLogger("call_analytics")


@dataclass
class ScenarioList:
    version: str
    other: str
    items: list[dict]                      # {"name", "description"}, `other` last
    unclassified: str = "Unclassified"     # stored when the scenario call fails; never offered

    @property
    def names(self) -> list[str]:
        return [s["name"] for s in self.items]


def load_scenarios(cfg: Config) -> ScenarioList:
    path = cfg.resolve(cfg.get("analysis.scenarios_file", "config/scenarios.yaml"))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = data.get("scenarios") or []
    other = data.get("other", "Other")
    names = [s.get("name") for s in items]
    if not names or any(not n for n in names) or len(set(names)) != len(names):
        raise ValueError(f"{path}: needs a list of scenarios with unique, non-empty names")
    if names[-1] != other:
        raise ValueError(f"{path}: '{other}' must be the last scenario (the fallback)")
    unclassified = data.get("unclassified", "Unclassified")
    if unclassified in names:
        raise ValueError(f"{path}: '{unclassified}' is the failure marker and cannot be a scenario")
    return ScenarioList(str(data.get("version", "unversioned")), other, items, unclassified)


def option_order(call_id: str, scenarios: ScenarioList) -> list[dict]:
    """Named scenarios shuffled with a per-call seed (repeatable), then `Other`."""
    named = [s for s in scenarios.items if s["name"] != scenarios.other]
    random.Random(f"scenario-order:{call_id}").shuffle(named)
    return named + [s for s in scenarios.items if s["name"] == scenarios.other]


def classify_schema(order: list[dict]) -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["scenario"],
            "properties": {"scenario": {"enum": [s["name"] for s in order]}}}


def classify_call(doc: dict, llm: LLMClient, scenarios: ScenarioList) -> tuple[str, dict]:
    """(scenario name, meta) for one redacted transcript."""
    order = option_order(doc["call_id"], scenarios)
    res = llm.complete_json(build_classify_messages(doc, order), classify_schema(order), name="call_scenario")
    meta = {"list_version": scenarios.version, "backend": llm.backend, "options_order": [s["name"] for s in order],
            "attempts": res.attempts, "temperature": res.temperature, "failed_attempts": res.errors}
    return res.data["scenario"], meta


def set_scenario(analysis: dict, scenario: str, meta: dict) -> dict:
    """Put the scenario right after call_reason (the brief's field order) and its meta in meta."""
    out = {}
    for k, v in analysis.items():
        if k == "scenario":
            continue
        out[k] = v
        if k == "call_reason":
            out["scenario"] = scenario
    out.setdefault("scenario", scenario)
    out.setdefault("meta", {})["scenario"] = meta
    return out


def other_share(scenarios: list[str], other: str = "Other") -> float:
    return sum(s == other for s in scenarios) / len(scenarios) if scenarios else 0.0


@dataclass
class ClassifySummary:
    done: int = 0
    failed: int = 0
    counts: Counter = field(default_factory=Counter)
    other: str = "Other"
    unclassified_label: str = "Unclassified"

    def line(self) -> str:
        n = sum(self.counts.values())
        share = f", {self.counts[self.other]} of {n} in {self.other} ({other_share(list(self.counts.elements()), self.other):.0%})" if n else ""
        return f"classified {self.done}, failed {self.failed} (old scenario kept){share}"


def run_classify(cfg: Config, limit: int | None = None, llm: LLMClient | None = None) -> ClassifySummary:
    """Reclassify every analysed call (files in paths.analysis), e.g. after editing the list."""
    scenarios = load_scenarios(cfg)
    s = ClassifySummary(other=scenarios.other)
    s.unclassified_label = scenarios.unclassified
    files = sorted(cfg.path("analysis").glob("*.json"))[:limit]
    if not files:
        return s
    llm = llm or LLMClient(cfg)
    for path in files:
        try:
            analysis = json.loads(path.read_text(encoding="utf-8"))
            doc = json.loads((cfg.path("transcripts") / path.name).read_text(encoding="utf-8"))
            scenario, meta = classify_call(doc, llm, scenarios)
            _write(path, set_scenario(analysis, scenario, meta))
            s.done += 1
            s.counts[scenario] += 1
        except Exception as e:  # keep going; the old scenario stays in the file
            s.failed += 1
            log.error("Classification failed for %s: %s", path.stem, e)
    return s


def _write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
