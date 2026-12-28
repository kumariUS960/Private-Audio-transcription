"""Search past calls for lines that answer a question (BM25 keyword search), and measure how well it does.

The same test questions are run on the original scripts, the speech model's transcripts and the redacted
transcripts, to see what transcription errors and redaction cost. No model is called.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

WINDOW = 3          # turns in one searchable passage
MIN_COVERAGE = 0.5  # share of the question's words a passage must contain, or the search says "no evidence"
STOP = frozenset("""a an and any are as at be been because but by call caller can could customer agent did do does
for from get give had has have how i if in is it its me my near no not of on or our says she he should so some
someone than that the their them there they this to up use was way we were what when where which who will with
would you your wants""".split())


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        for end in ("ing", "ed", "s"):          # "dropping"/"drops" and "drop" should match
            if w.endswith(end) and len(w) - len(end) >= 3:
                w = w[: -len(end)]
                break
        if len(w) > 3 and w[-1] == w[-2]:       # "dropp" -> "drop"
            w = w[:-1]
        out.append(w)
    return out


def passages(docs: dict[str, dict]) -> list[dict]:
    """Overlapping runs of spoken turns. docs: call name -> transcript."""
    out = []
    for call, doc in sorted(docs.items()):
        turns = [s["text"] for s in doc["segments"] if s["speaker"] is not None]
        for i in range(max(1, len(turns) - WINDOW + 1)):
            text = " ".join(turns[i:i + WINDOW])
            out.append({"call": call, "text": text, "words": Counter(words(text))})
    return out


class Index:
    def __init__(self, docs: dict[str, dict], k1: float = 1.5, b: float = 0.75):
        self.passages, self.k1, self.b = passages(docs), k1, b
        self.avg = sum(sum(p["words"].values()) for p in self.passages) / max(len(self.passages), 1)
        self.df = Counter(w for p in self.passages for w in p["words"])

    def search(self, question: str, top: int = 5) -> list[dict]:
        """Best passage of each call, best call first. Empty when no passage covers enough of the question."""
        query = set(words(question))
        if not query:
            return []
        best: dict[str, dict] = {}
        n = len(self.passages)
        for p in self.passages:
            size, score = sum(p["words"].values()), 0.0
            for w in query:
                tf = p["words"].get(w, 0)
                if tf:
                    idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5))
                    score += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * size / self.avg))
            if score and score > best.get(p["call"], {}).get("score", 0):
                best[p["call"]] = {"call": p["call"], "text": p["text"], "score": score,
                                   "coverage": len(query & set(p["words"])) / len(query)}
        hits = sorted(best.values(), key=lambda h: -h["score"])
        if not hits or max(h["coverage"] for h in hits[:top]) < MIN_COVERAGE:
            return []
        return hits[:top]


def evaluate(docs: dict[str, dict], questions: list[dict]) -> dict:
    index = Index(docs)
    hit1, recall3, rr, wrongly_refused, refused, unanswerable = [], [], [], 0, 0, 0
    for item in questions:
        found = [h["call"] for h in index.search(item["q"])]
        wanted = set(item["calls"])
        if not wanted:
            unanswerable += 1
            refused += not found
            continue
        wrongly_refused += not found
        hit1.append(bool(found[:1]) and found[0] in wanted)
        recall3.append(len(wanted & set(found[:3])) / len(wanted))
        rr.append(next((1 / i for i, c in enumerate(found, 1) if c in wanted), 0.0))
    mean = lambda v: sum(v) / len(v) if v else 0.0  # noqa: E731
    return {"questions": len(hit1), "hit1": mean(hit1), "recall3": mean(recall3), "mrr": mean(rr),
            "wrongly_refused": wrongly_refused, "refused": refused, "unanswerable": unanswerable}


def from_db(conn, origin: str) -> dict[str, dict]:
    """The redacted transcripts in the analytics database for one origin, keyed by call id."""
    out: dict[str, dict] = {}
    rows = conn.execute("SELECT s.call_id, s.role, s.is_tag, s.text FROM segments s JOIN calls c "
                        "ON c.call_id = s.call_id WHERE c.origin = ? ORDER BY s.call_id, s.idx", (origin,))
    for r in rows:
        segment = {"speaker": None if r["is_tag"] else r["role"], "text": r["text"]}
        out.setdefault(r["call_id"], {"segments": []})["segments"].append(segment)
    return out


def load(folder: Path, names: set[str] | None = None) -> dict[str, dict]:
    """Synthetic transcripts in a folder, keyed by the recording's name ("syn_001")."""
    out = {}
    for path in folder.glob("*.json"):
        doc = json.loads(path.read_text(encoding="utf-8"))
        name = Path(doc["source"]["file_name"]).stem
        if doc.get("synthetic") is True and (names is None or name in names):
            out[name] = doc
    return out
