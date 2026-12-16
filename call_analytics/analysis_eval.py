"""Compare analysis output with the expected labels of the synthetic calls.

The expected labels live in fixtures/dialogues.yaml (`expected` per call). Only this
evaluation reads them; the model (mock or real) never sees them.

Scored per call that has expected labels:
  * outcome:  resolution.outcome == expected outcome
  * severity: the most severe problem found (order from config/severity.yaml) == expected severity
  * mood:     the customer's lowest sentiment score in the call, as a mood:
              -2 angry, -1 frustrated or anxious, 0 calm, +1 or +2 positive
Also reported: share of evidence quotes found in the transcript, and calls with flags.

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
FIELDS = ("outcome", "severity", "mood")


def mood_matches(expected: str, lowest_score: int) -> bool:
    return lowest_score in MOOD_SCORES.get(expected, set())


@dataclass
class AnalysisReport:
    rows: list[dict] = field(default_factory=list)     # one per scored call
    missing: list[str] = field(default_factory=list)   # expected labels but no analysis file
    quotes_found: int = 0
    quotes_total: int = 0
    flagged: int = 0

    def accuracy(self, name: str) -> float:
        return sum(r[name]["ok"] for r in self.rows) / len(self.rows) if self.rows else 0.0

    def markdown(self) -> str:
        n = len(self.rows)
        lines = [f"Calls scored: {n}" + (f" (no analysis yet for: {', '.join(self.missing)})" if self.missing else ""),
                 "", "| Field | Correct | Accuracy |", "|---|---|---|"]
        for f in FIELDS:
            lines.append(f"| {f} | {sum(r[f]['ok'] for r in self.rows)} / {n} | {self.accuracy(f):.0%} |")
        share = self.quotes_found / self.quotes_total if self.quotes_total else 0
        lines += ["", f"Evidence quotes found in the transcript: {self.quotes_found} / {self.quotes_total} ({share:.0%})",
                  f"Calls with flags: {self.flagged} / {n}", "",
                  "| Call | Outcome (expected / got) | Severity | Mood (expected / lowest score) |",
                  "|---|---|---|---|"]
        for r in self.rows:
            cells = [f"{'' if r[f]['ok'] else '**'}{r[f]['expected']} / {r[f]['got']}{'' if r[f]['ok'] else '**'}"
                     for f in FIELDS]
            lines.append(f"| {r['call_id']} | " + " | ".join(cells) + " |")
        return "\n".join(lines)


def evaluate_analysis(analysis_dir: Path, severity_levels: list[str], dialogues: Path = DIALOGUES) -> AnalysisReport:
    expected = {d["call_id"]: d["expected"] for d in yaml.safe_load(dialogues.read_text(encoding="utf-8"))}
    rank = {name: i for i, name in enumerate(severity_levels)}       # 0 = most severe
    rep = AnalysisReport()
    for call_id, exp in sorted(expected.items()):
        path = analysis_dir / f"{call_id}.json"
        if not path.exists():
            rep.missing.append(call_id)
            continue
        a = json.loads(path.read_text(encoding="utf-8"))
        worst = min((p["severity"] for p in a["problems"]), key=lambda s: rank.get(s, len(rank)))
        lowest = min(a["sentiment"][k]["score"] for k in ("start", "middle", "end"))
        rep.rows.append({
            "call_id": call_id,
            "outcome": {"expected": exp["outcome"], "got": a["resolution"]["outcome"],
                        "ok": a["resolution"]["outcome"] == exp["outcome"]},
            "severity": {"expected": exp["severity"], "got": worst, "ok": worst == exp["severity"]},
            "mood": {"expected": exp["customer_mood"], "got": lowest,
                     "ok": mood_matches(exp["customer_mood"], lowest)},
        })
        meta = a.get("meta", {})
        rep.quotes_found += meta.get("quotes_found", 0)
        rep.quotes_total += meta.get("quotes_total", 0)
        rep.flagged += bool(meta.get("flags"))
    return rep
