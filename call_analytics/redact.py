"""M3: remove personal details from transcripts.

Microsoft Presidio (analyzer + anonymizer) does the work, loaded once per batch:
  * Presidio's own recognisers: names and places (spaCy model), phone numbers (for the
    countries in redaction.phone_regions), emails, card numbers and a few national IDs.
  * Our patterns from config: account, order and ticket numbers, postcodes (UK, Indian PIN,
    US ZIP), street addresses, dates of birth, spoken emails, names after "my name is".
  * Numbers spoken as words ("four five one two", "double oh"), typed by the nearest keyword
    before them, in the same segment or the one before ("account" -> ACCOUNT_ID).
Each finding is replaced by its type in angle brackets, e.g. <PERSON>. Overlapping findings
are merged so no part of a detail is left behind.

Raw transcripts are read from paths.raw_transcripts (restricted) and redacted ones written to
paths.transcripts, with counts per entity type in "redactions". Later stages read only those.

    python -m call_analytics redact
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version

from .config import Config
from .safe import logged_stage
from .manifest import Manifest
from .schemas import transcript_errors

log = logging.getLogger("call_analytics")

# ---- number words, shared by the config patterns ({num_word}, {digit_word}, {ordinal}) ----
UNITS = "one|two|three|four|five|six|seven|eight|nine"
TEENS = "ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
NUM_WORD = rf"(?:(?:{TENS})(?:[ -](?:{UNITS}))?|{TEENS}|{UNITS})\b"
DIGIT_WORD = rf"(?:zero|oh|{UNITS})\b"
UNIT_ORD = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth"
TEEN_ORD = ("tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
            "eighteenth|nineteenth")
ORDINAL = (rf"(?:the )?(?:(?:twenty|thirty)[ -](?:{UNIT_ORD})|twentieth|thirtieth|{TEEN_ORD}|{UNIT_ORD}"
           r"|\d{1,2}(?:st|nd|rd|th))")
PLACEHOLDERS = {"{num_word}": NUM_WORD, "{digit_word}": DIGIT_WORD, "{ordinal}": ORDINAL}

DIGITS = {"zero": 1, "oh": 1, **{u: 1 for u in UNITS.split("|")}}
_TOKEN = rf"(?:(?:double|triple) (?:zero|oh|{UNITS})|zero|oh|{UNITS})"
SPOKEN_RUN = re.compile(rf"(?i)\b(?:plus )?{_TOKEN}(?:[ ,-]+{_TOKEN})*\b")


def spoken_digit_count(run: str) -> int:
    n = 0
    for tok in re.findall(rf"(?i)(double|triple)? ?\b({'|'.join(DIGITS)})\b", run):
        n += {"double": 2, "triple": 3}.get(tok[0].lower(), 1)
    return n


def _word_rx(word: str) -> re.Pattern:
    """A keyword matched as whole words, any case ("pin" does not match "spinning")."""
    return re.compile(r"(?i)(?<!\w)" + re.escape(word) + r"(?!\w)")


@dataclass
class Finding:
    start: int
    end: int
    entity: str
    score: float
    source: str          # "presidio", "pattern", "spoken"


class Redactor:
    """Load once, then redact many transcripts."""

    def __init__(self, cfg: Config, nlp_model: str | None = None) -> None:
        from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_analyzer.predefined_recognizers import PhoneRecognizer
        from presidio_anonymizer import AnonymizerEngine

        # Presidio logs a warning for every recogniser it skips (other languages); not useful here
        logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
        r = cfg.get("redaction") or {}
        self.model = nlp_model or r.get("nlp_model", "en_core_web_lg")
        self.language = r.get("language", "en")
        self.threshold = float(r.get("score_threshold", 0.4))
        self.entities = list(r.get("presidio_entities", ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"]))
        if r.get("redact_place_names", False):
            self.entities.append("LOCATION")
        else:
            self.entities = [e for e in self.entities if e != "LOCATION"]
        self.keep_terms = [re.compile(r"(?i)(?<!\w)" + re.escape(t) + r"(?!\w)") for t in r.get("keep_terms", [])]
        self.never_redact = {str(w).lower() for w in r.get("never_redact", [])}

        nlp = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": self.language, "model_name": self.model}],
            # spaCy labels we do not redact (numbers and dates are handled by our own patterns)
            "ner_model_configuration": {"labels_to_ignore": [
                "CARDINAL", "ORDINAL", "QUANTITY", "MONEY", "PERCENT", "DATE", "TIME", "LANGUAGE",
                "WORK_OF_ART", "LAW", "EVENT", "PRODUCT", "FAC"]},
        }).create_engine()
        registry = RecognizerRegistry(supported_languages=[self.language])
        registry.load_predefined_recognizers(languages=[self.language], nlp_engine=nlp)
        registry.remove_recognizer("PhoneRecognizer")
        registry.add_recognizer(PhoneRecognizer(supported_regions=tuple(r.get("phone_regions", ["GB", "US"])),
                                                supported_language=self.language))
        self.analyzer = AnalyzerEngine(registry=registry, nlp_engine=nlp,
                                       supported_languages=[self.language])
        self.anonymizer = AnonymizerEngine()

        self.patterns = []
        for p in r.get("patterns", []):
            text = p["pattern"]
            for key, value in PLACEHOLDERS.items():
                text = text.replace(key, value)
            context = [_word_rx(w) for w in p.get("context", [])]
            self.patterns.append((p["entity"], float(p.get("score", 0.8)), re.compile(text), context))

        sn = r.get("spoken_numbers") or {}
        self.min_digits = int(sn.get("min_digits", 4))
        self.context_chars = int(sn.get("context_chars", 150))
        self.keywords = {e: [_word_rx(k) for k in ks] for e, ks in (sn.get("entity_keywords") or {}).items()}
        units = sn.get("not_followed_by") or []
        self.unit_after = re.compile(r"(?i)\s*(?:" + "|".join(map(re.escape, units)) + r")\b") if units else None
        self.label = f"presidio-{version('presidio-analyzer')}+{self.model}+call_analytics"

    # ---- finding ---------------------------------------------------------------
    def find(self, text: str, prev_text: str = "") -> list[Finding]:
        found = [Finding(r.start, r.end, r.entity_type, r.score, "presidio")
                 for r in self.analyzer.analyze(text=text, language=self.language, entities=self.entities,
                                                score_threshold=self.threshold)]
        for entity, score, rx, context in self.patterns:
            for m in rx.finditer(text):
                start, end = m.span("v") if "v" in rx.groupindex else m.span()
                if start >= end:
                    continue
                if context and not any(w.search(self._context(text, prev_text, start)) for w in context):
                    continue
                found.append(Finding(start, end, entity, score, "pattern"))
        for m in SPOKEN_RUN.finditer(text):
            if self.unit_after and self.unit_after.match(text, m.end()):
                continue                          # "five, six times", "one nine nine nine rupees"
            if spoken_digit_count(m.group()) >= self.min_digits:
                context = self._context(text, prev_text, m.start())
                entity = ("PHONE_NUMBER" if m.group().lower().startswith("plus ")   # "plus nine one ..."
                          else self._spoken_type(context))
                found.append(Finding(m.start(), m.end(), entity, 0.8, "spoken"))
        keep = [m.span() for rx in self.keep_terms for m in rx.finditer(text)]
        return [f for f in found
                if text[f.start:f.end].lower() not in self.never_redact
                and not any(a <= f.start and f.end <= b for a, b in keep)]

    def _context(self, text: str, prev_text: str, start: int) -> str:
        """The words said just before position `start`: this line, then the line before."""
        return (prev_text + " " + text[:start])[-self.context_chars:]

    def _spoken_type(self, context: str) -> str:
        best, best_pos = "NUMBER_SEQUENCE", -1
        for entity, words in self.keywords.items():
            for w in words:
                pos = max((m.start() for m in w.finditer(context)), default=-1)
                if pos > best_pos:
                    best, best_pos = entity, pos
        return best

    @staticmethod
    def merge(findings: list[Finding]) -> list[Finding]:
        """Overlapping findings become one span covering all of them. The type comes from our
        own patterns before Presidio's general models, then the highest score, then the longest.
        Nothing in an overlap is left unredacted."""
        merged: list[list[Finding]] = []
        for f in sorted(findings, key=lambda f: (f.start, -f.end)):
            if merged and f.start < max(g.end for g in merged[-1]):
                merged[-1].append(f)
            else:
                merged.append([f])
        out = []
        for group in merged:
            best = max(group, key=lambda f: (f.source != "presidio", f.score, f.end - f.start))
            out.append(Finding(min(g.start for g in group), max(g.end for g in group),
                               best.entity, best.score, best.source))
        return out

    # ---- redacting -------------------------------------------------------------
    def redact_text(self, text: str, prev_text: str = "") -> tuple[str, list[Finding]]:
        from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

        spans = self.merge(self.find(text, prev_text))
        if not spans:
            return text, []
        result = self.anonymizer.anonymize(
            text=text,
            analyzer_results=[RecognizerResult(s.entity, s.start, s.end, s.score) for s in spans],
            operators={"DEFAULT": OperatorConfig("replace")})   # replace -> "<ENTITY_TYPE>"
        return result.text, spans

    def redact_transcript(self, doc: dict) -> tuple[dict, list[list[Finding]]]:
        """A redacted copy of the transcript, and the spans found in each segment (raw offsets)."""
        out = json.loads(json.dumps(doc))
        counts: Counter[str] = Counter()
        all_spans: list[list[Finding]] = []
        prev = ""
        for seg in out["segments"]:
            if seg["speaker"] is None:            # [Music] and other tags
                all_spans.append([])
                continue
            raw = seg["text"]
            seg["text"], spans = self.redact_text(raw, prev)
            counts.update(s.entity for s in spans)
            all_spans.append(spans)
            prev = raw
        out["processing"]["redaction"] = self.label
        out["redactions"] = dict(sorted(counts.items()))
        return out, all_spans


# ---- batch stage -------------------------------------------------------------------
@dataclass
class StageSummary:
    done: int = 0
    failed: int = 0

    def line(self) -> str:
        return f"redacted {self.done}, failed {self.failed}"


@logged_stage("redact")
def run_redaction(cfg: Config, manifest: Manifest, limit: int | None = None,
                  redactor: Redactor | None = None) -> StageSummary:
    """Redact every transcript waiting for it (or that failed here before)."""
    rows = manifest.pending("redact", limit)
    s = StageSummary()
    if not rows:
        return s
    redactor = redactor or Redactor(cfg)           # loaded once for the whole batch
    raw_dir, out_dir = cfg.path("raw_transcripts"), cfg.path("transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    tags = cfg.get("non_speech_tags")
    for row in rows:
        fid = row["file_id"]
        try:
            doc = json.loads((raw_dir / f"{fid}.json").read_text(encoding="utf-8"))
            red, _ = redactor.redact_transcript(doc)
            errors = transcript_errors(red, tags)
            if errors:
                raise ValueError("redacted transcript is not valid: " + "; ".join(errors[:3]))
            tmp = out_dir / f"{fid}.json.tmp"
            tmp.write_text(json.dumps(red, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(out_dir / f"{fid}.json")    # never leave a half-written file
            manifest.mark_done(fid, "redact")
            s.done += 1
            log.info("Redacted %s: %s", fid, red["redactions"])
        except Exception as e:  # one bad file must not stop the batch
            manifest.mark_failed(fid, "redact", e)
            s.failed += 1
            log.error("Redaction failed for %s: %s", fid, e)
    return s

