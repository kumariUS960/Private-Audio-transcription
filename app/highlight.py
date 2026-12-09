"""Mark the user's hotwords in transcript text, for the demo UI.

    highlight_hotwords("Rollout of acme corp.", ["Acme Corp"])
    -> 'Rollout of <mark class="gp-hw">acme corp</mark>.'

The whole text is HTML-escaped; only the <mark> tags are added. Matching ignores
case and extra spaces inside a hotword ("DGX  Spark"), and only whole words count,
so "Raj" does not light up inside "Rajesh". Longer hotwords win over shorter
ones they contain ("Acme Corp" before "Acme").
"""
from __future__ import annotations

import html
import re


def _pattern(hotwords: list[str]) -> re.Pattern | None:
    words = {" ".join(h.split()) for h in hotwords or [] if h and h.strip()}
    if not words:
        return None
    alts = ["\\s+".join(re.escape(part) for part in w.split(" "))
            for w in sorted(words, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(alts) + r")(?!\w)", re.IGNORECASE)


def highlight_hotwords(text: str, hotwords: list[str] | None) -> str:
    pattern = _pattern(hotwords or [])
    if pattern is None:
        return html.escape(text)
    out, pos = [], 0
    for m in pattern.finditer(text):
        out.append(html.escape(text[pos:m.start()]))
        out.append(f'<mark class="gp-hw">{html.escape(m.group())}</mark>')
        pos = m.end()
    out.append(html.escape(text[pos:]))
    return "".join(out)
