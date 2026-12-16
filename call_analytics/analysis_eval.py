"""Compare analysis output with the expected labels of the synthetic calls.

The expected labels live in fixtures/dialogues.yaml (`expected` per call). Only this
evaluation reads them; the model (mock or real) never sees them.

Scored per call that has expected labels:
  * scenario: the scenario picked (M5) == expected scenario
  * outcome:  resolution.outcome == expected outcome
  * severity: the most severe problem found (order from config/severity.yaml) == expected severity
  * mood:     the customer's lowest sentiment score in the call, as a mood:
              -2 angry, -1 frustrated or anxious, 0 calm, +1 or +2 positive
Also reported: the share of calls in Other (over every analysis file, not only labelled
ones), whether the scenario list covers every expected scenario, the share of evidence
quotes found in the transcript, and calls with flags.

With the mock model the scores mean nothing; the command is ready for a real model.

    python -m call_analytics analysis-report
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import REPO_ROOT

DIALOGUES = REPO_ROOT / "fixtures" / "dialogues.yaml"
MOOD_SCORES = {"angry": {-2}, "frustrated": {-1}, "anxious": {-1}, "calm": {0}, "positive": {1, 2}}
FIELDS = ("scenario", "outcome", "severity", "mood")


def mood_matches(expected: str, lowest_score: int) -> bool:
    return lowest_score in MOOD_SCORES.get(expected, set())


@dataclass
class AnalysisReport:
    rows: list[dict] = field(default_factory=list)     # one per scored call
    missing: list[str] = field(default_factory=list)   # expected labels but no analysis file
    quotes_found: int = 0
    quotes_total: int = 0
    flagged: int = 0
    scenarios_seen: list[str] = field(default_factory=list)   # every analysis file, labelled or not
    other: str = "Other"
    unclassified: str = "Unclassified"
    not_in_list: list[str] = field(default_factory=list)      # expected scenarios the list lacks

    @property
    def other_share(self) -> float:
        n = len(self.scenarios_seen)
        return sum(s == self.other for s in self.scenarios_seen) / n if n else 0.0

    def scored(self, name: str) -> list[dict]:
        """Rows where the field could be scored (mood: only calls with sentiment)."""
        return [r for r in self.rows if r[name]["ok"] is not None]

    def accuracy(self, name: str) -> float:
        rows = self.scored(name)
        return sum(r[name]["ok"] for r in rows) / len(rows) if rows else 0.0

    def markdown(self) -> str:
        n = len(self.rows)
        lines = [f"Calls scored: {n}" + (f" (no analysis yet for: {', '.join(self.missing)})" if self.missing else ""),
                 "", "| Field | Correct | Accuracy |", "|---|---|---|"]
        for f in FIELDS:
            rows = self.scored(f)
            skipped = n - len(rows)
            note = f" ({skipped} without sentiment, not scored)" if skipped else ""
            lines.append(f"| {f} | {sum(r[f]['ok'] for r in rows)} / {len(rows)}{note} | {self.accuracy(f):.0%} |")
        share = self.quotes_found / self.quotes_total if self.quotes_total else 0
        n_other = sum(s == self.other for s in self.scenarios_seen)
        n_uncl = sum(s == self.unclassified for s in self.scenarios_seen)
        lines += ["", f"Calls in {self.other}: {n_other} / {len(self.scenarios_seen)} ({self.other_share:.0%})",
                  f"Calls {self.unclassified} (scenario call failed; rerun classify): {n_uncl} / {len(self.scenarios_seen)}",
                  "Expected scenarios missing from the scenario list: " + (", ".join(self.not_in_list) or "none")]
        lines += [f"Evidence quotes found in the transcript: {self.quotes_found} / {self.quotes_total} ({share:.0%})",
                  f"Calls with flags: {self.flagged} / {n}", "",
                  "| Call | Scenario (expected / got) | Outcome | Severity | Mood (expected / lowest score) |",
                  "|---|---|---|---|---|"]
        for r in self.rows:
            cells = [f"{'' if r[f]['ok'] is not False else '**'}{r[f]['expected']} / "
                     f"{'n/a' if r[f]['got'] is None and r[f]['ok'] is None else r[f]['got']}"
                     f"{'' if r[f]['ok'] is not False else '**'}" for f in FIELDS]
            lines.append(f"| {r['call_id']} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


def expected_labels(dialogues: Path = DIALOGUES) -> dict[str, dict]:
    return {d["call_id"]: d["expected"] for d in yaml.safe_load(dialogues.read_text(encoding="utf-8"))}


def missing_scenarios(scenario_names: list[str], dialogues: Path = DIALOGUES) -> list[str]:
    """Expected scenarios in the fixtures that the configured list does not have."""
    return sorted({e["scenario"] for e in expected_labels(dialogues).values()} - set(scenario_names))


def evaluate_analysis(analysis_dir: Path, severity_levels: list[str], scenarios=None,
                      dialogues: Path = DIALOGUES) -> AnalysisReport:
    """`scenarios`: the configured ScenarioList (classify.load_scenarios), for the coverage check."""
    expected = expected_labels(dialogues)
    rank = {name: i for i, name in enumerate(severity_levels)}       # 0 = most severe
    rep = AnalysisReport()
    if scenarios is not None:
        rep.other = scenarios.other
        rep.unclassified = scenarios.unclassified
        rep.not_in_list = missing_scenarios(scenarios.names, dialogues)
    for path in sorted(analysis_dir.glob("*.json")):
        rep.scenarios_seen.append(json.loads(path.read_text(encoding="utf-8")).get("scenario"))
    for call_id, exp in sorted(expected.items()):
        path = analysis_dir / f"{call_id}.json"
        if not path.exists():
            rep.missing.append(call_id)
            continue
        a = json.loads(path.read_text(encoding="utf-8"))
        worst = min((p["severity"] for p in a["problems"]), key=lambda s: rank.get(s, len(rank)))
        sentiment = a.get("sentiment")      # null when the call has no customer speech or unknown roles
        lowest = min(sentiment[k]["score"] for k in ("start", "middle", "end")) if sentiment else None
        got = a.get("scenario")
        rep.rows.append({
            "call_id": call_id,
            "scenario": {"expected": exp["scenario"], "got": got, "ok": got == exp["scenario"]},
            "outcome": {"expected": exp["outcome"], "got": a["resolution"]["outcome"],
                        "ok": a["resolution"]["outcome"] == exp["outcome"]},
            "severity": {"expected": exp["severity"], "got": worst, "ok": worst == exp["severity"]},
            "mood": {"expected": exp["customer_mood"], "got": lowest,
                     "ok": None if lowest is None else mood_matches(exp["customer_mood"], lowest)},
        })
        meta = a.get("meta", {})
        rep.quotes_found += meta.get("quotes_found", 0)
        rep.quotes_total += meta.get("quotes_total", 0)
        rep.flagged += bool(meta.get("flags"))
    return rep
