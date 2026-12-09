"""Checks for hotword highlighting. Run: python app/test_highlight.py"""
from highlight import highlight_hotwords as hl


def m(s):
    return f'<mark class="gp-hw">{s}</mark>'


assert hl("Rollout of Acme Corp to London.", ["Acme Corp"]) == f"Rollout of {m('Acme Corp')} to London."
assert hl("acme corp and ACME CORP", ["Acme Corp"]) == f"{m('acme corp')} and {m('ACME CORP')}"   # any case
assert hl("the DGX  Spark box", ["DGX Spark"]) == f"the {m('DGX  Spark')} box"                     # extra spaces
assert hl("Raj and Rajesh", ["Raj"]) == f"{m('Raj')} and Rajesh"                                     # whole words
assert hl("Acme's team", ["Acme"]) == f"{m('Acme')}&#x27;s team"
assert hl("Acme Corp, Acme", ["Acme", "Acme Corp"]) == f"{m('Acme Corp')}, {m('Acme')}"              # longest first
assert hl("C++ and Node.js", ["C++", "Node.js"]) == f"{m('C++')} and {m('Node.js')}"                 # regex chars
# text is always escaped, including inside a mark; hotwords cannot inject HTML
assert hl("<b>Acme</b> & co", ["Acme"]) == f"&lt;b&gt;{m('Acme')}&lt;/b&gt; &amp; co"
assert hl("say <script>", ["<script>"]) == f"say {m('&lt;script&gt;')}"
# no hotwords, blank hotwords, no match: plain escaped text
assert hl("a < b", []) == hl("a < b", None) == hl("a < b", ["  ", ""]) == "a &lt; b"
assert hl("nothing here", ["Acme"]) == "nothing here"

print("highlight OK")
