"""Pick the hotwords for one audio from the company's term list, using a first-pass transcript."""
import re
from difflib import SequenceMatcher
from pathlib import Path

TERMS_FILE = Path(__file__).resolve().parents[1] / "config" / "terms.txt"
MAX_PICKED = 20
FUZZY_MIN_LENGTH = 8   # short words are too alike ("router", "route") to match loosely
FUZZY_RATIO = 0.84


def load_terms(path: Path = TERMS_FILE) -> dict[str, list[str]]:
    """term -> spellings to listen for (the term itself first). No file gives {}."""
    terms: dict[str, list[str]] = {}
    if not path.is_file():
        return terms
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        term, _, others = line.partition(":")
        terms[term.strip()] = [term.strip()] + [o.strip() for o in others.split(",") if o.strip()]
    return terms


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _count(spelling: str, words: list[str]) -> int:
    """How often the spelling is heard: exact, or for long terms nearly right (a misspelt first pass)."""
    target = "".join(_words(spelling))
    size = len(_words(spelling))
    if not target:
        return 0
    found, i = 0, 0
    while i < len(words):
        # one word more or fewer covers "broad band" for "broadband"
        for n in (size, size + 1, size - 1):
            if n < 1 or i + n > len(words):
                continue
            heard = "".join(words[i:i + n])
            if heard == target or (len(target) >= FUZZY_MIN_LENGTH
                                   and SequenceMatcher(None, heard, target).ratio() >= FUZZY_RATIO):
                found, i = found + 1, i + n - 1
                break
        i += 1
    return found


def pick(text: str, terms: dict[str, list[str]], limit: int = MAX_PICKED) -> list[str]:
    """The terms heard in the text, most frequent first."""
    words = _words(text)
    counts = {term: sum(_count(s, words) for s in spellings) for term, spellings in terms.items()}
    return sorted((t for t in counts if counts[t]), key=lambda t: -counts[t])[:limit]
