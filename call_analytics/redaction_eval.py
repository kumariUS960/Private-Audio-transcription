"""Measure redaction against the planted details in fixtures/pii_labels.yaml.

For every labelled detail we find each place it occurs in the raw transcript and check the
redaction covers all of it. Reported per entity type:
  * caught:     fully covered by a redaction (any type)
  * right type: caught, and tagged with the expected type
  * missed:     not covered, or only partly (then part of it would leak)
Redactions that overlap no labelled detail are listed as false positives (over-redaction
hides words the analysis may need).

Over-redaction is also checked directly: fixtures/keep_labels.yaml lists money amounts, dates,
counts and durations, product names and cities that must survive. A phrase is "kept" when no
redaction touches any part of it.

    python -m call_analytics redaction-report [--model en_core_web_sm]
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import REPO_ROOT
from .redact import Redactor

LABELS = REPO_ROOT / "fixtures" / "pii_labels.yaml"
KEEP_LABELS = REPO_ROOT / "fixtures" / "keep_labels.yaml"


@dataclass
class Occurrence:
    call_id: str
    segment: int
    start: int
    end: int
    entity: str
    text: str
    optional: bool


@dataclass
class Report:
    planted: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    caught: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    right_type: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    missed: list[tuple[Occurrence, str]] = field(default_factory=list)       # (occurrence, how)
    wrong_type: list[tuple[Occurrence, str]] = field(default_factory=list)   # (occurrence, tagged as)
    false_positives: list[tuple[str, str, str]] = field(default_factory=list)  # (call, text, entity)

    def recall(self, entity: str | None = None) -> float:
        keys = [entity] if entity else list(self.planted)
        planted = sum(self.planted[k] for k in keys)
        return sum(self.caught[k] for k in keys) / planted if planted else 1.0

    def markdown(self) -> str:
        lines = ["| Entity | Planted | Caught | Recall | Right type |", "|---|---|---|---|---|"]
        for e in sorted(self.planted):
            lines.append(f"| {e} | {self.planted[e]} | {self.caught[e]} | {self.recall(e):.0%} | "
                         f"{self.right_type[e]} |")
        total = sum(self.planted.values())
        lines.append(f"| **All** | {total} | {sum(self.caught.values())} | {self.recall():.0%} | "
                     f"{sum(self.right_type.values())} |")
        lines.append("")
        lines.append(f"Missed ({len(self.missed)}):" if self.missed else "Missed: none")
        lines += [f"- {o.call_id}: {o.entity} \"{o.text}\" ({how})" for o, how in self.missed]
        lines.append(f"Caught with another type ({len(self.wrong_type)}):" if self.wrong_type
                     else "Caught with another type: none")
        lines += [f"- {o.call_id}: \"{o.text}\" expected {o.entity}, tagged {t}" for o, t in self.wrong_type]
        lines.append(f"False positives ({len(self.false_positives)}):" if self.false_positives
                     else "False positives: none")
        lines += [f"- {c}: \"{t}\" as {e}" for c, t, e in self.false_positives]
        return "\n".join(lines)


def occurrences(call_id: str, segments: list[dict], labels: list[list]) -> list[Occurrence]:
    found = []
    for lab in labels:
        entity, text, optional = lab[0], lab[1], len(lab) > 2 and lab[2] == "optional"
        rx = re.compile(r"(?<!\w)" + re.escape(text) + r"(?!\w)")
        for i, seg in enumerate(segments):
            for m in rx.finditer(seg["text"]):
                found.append(Occurrence(call_id, i, m.start(), m.end(), entity, text, optional))
    # an occurrence inside a longer one ("Okafor" in "Daniel Okafor") counts once, as the longer
    return [o for o in found if not any(
        p is not o and p.segment == o.segment and p.start <= o.start and o.end <= p.end
        and (p.end - p.start) > (o.end - o.start) for p in found)]


def evaluate(redactor: Redactor, fixtures_dir: Path, labels_file: Path = LABELS) -> Report:
    labels = yaml.safe_load(labels_file.read_text(encoding="utf-8"))
    rep = Report()
    for call_id, call_labels in sorted(labels.items()):
        doc = json.loads((fixtures_dir / f"{call_id}.json").read_text(encoding="utf-8"))
        _, spans = redactor.redact_transcript(doc)
        occ = occurrences(call_id, doc["segments"], call_labels)
        for o in occ:
            if o.optional:
                continue
            covering = [s for s in spans[o.segment] if s.start < o.end and o.start < s.end]
            rep.planted[o.entity] += 1
            covered = set()
            for s in covering:
                covered.update(range(max(s.start, o.start), min(s.end, o.end)))
            if len(covered) == o.end - o.start:
                rep.caught[o.entity] += 1
                types = {s.entity for s in covering}
                if o.entity in types:
                    rep.right_type[o.entity] += 1
                else:
                    rep.wrong_type.append((o, "/".join(sorted(types))))
            else:
                rep.missed.append((o, "partly redacted" if covering else "not redacted"))
        for i, seg_spans in enumerate(spans):
            for s in seg_spans:
                if not any(o.segment == i and s.start < o.end and o.start < s.end for o in occ):
                    rep.false_positives.append((call_id, doc["segments"][i]["text"][s.start:s.end], s.entity))
    return rep


@dataclass
class KeepReport:
    should_keep: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    kept: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    lost: list[tuple[str, str, str, str]] = field(default_factory=list)   # (where, category, phrase, removed as)

    def markdown(self) -> str:
        lines = ["| Category | Should be kept | Kept |", "|---|---|---|"]
        for c in sorted(self.should_keep):
            lines.append(f"| {c} | {self.should_keep[c]} | {self.kept[c]} |")
        lines.append(f"| **All** | {sum(self.should_keep.values())} | {sum(self.kept.values())} |")
        lines.append("")
        lines.append(f"Redacted but should be kept ({len(self.lost)}):" if self.lost
                     else "Redacted but should be kept: none")
        lines += [f"- {w}: {c} \"{t}\" (removed as {e})" for w, c, t, e in self.lost]
        return "\n".join(lines)


def _check_keep(rep: KeepReport, where: str, text: str, spans, items) -> None:
    for category, phrase in items:
        hits = [m for m in re.finditer(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text)]
        if not hits:
            raise ValueError(f"{where}: keep phrase not found: {phrase!r}")
        for m in hits:
            rep.should_keep[category] += 1
            touching = [s for s in spans if s.start < m.end() and m.start() < s.end]
            if touching:
                rep.lost.append((where, category, phrase, "/".join(sorted({s.entity for s in touching}))))
            else:
                rep.kept[category] += 1


def evaluate_keep(redactor: Redactor, fixtures_dir: Path, keep_file: Path = KEEP_LABELS) -> KeepReport:
    data = yaml.safe_load(keep_file.read_text(encoding="utf-8"))
    rep = KeepReport()
    for call_id, items in sorted((data.get("fixtures") or {}).items()):
        doc = json.loads((fixtures_dir / f"{call_id}.json").read_text(encoding="utf-8"))
        _, spans = redactor.redact_transcript(doc)
        for category, phrase in items:
            found = False
            for i, seg in enumerate(doc["segments"]):
                if phrase in seg["text"]:
                    found = True
                    _check_keep(rep, call_id, seg["text"], spans[i], [(category, phrase)])
            if not found:
                raise ValueError(f"{call_id}: keep phrase not found: {phrase!r}")
    for n, sent in enumerate(data.get("sentences") or [], 1):
        _, spans = redactor.redact_text(sent["text"], sent.get("prev", ""))
        _check_keep(rep, f"sentence {n}", sent["text"], spans, sent["keep"])
    return rep
