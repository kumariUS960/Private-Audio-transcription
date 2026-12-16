"""Scenario discovery: STUB, not built yet (brief, M5). Run only once 200+ real calls exist.

Plan, following TnT-LLM (Wan et al., 2024, "TnT-LLM: Text Mining at Scale with Large Language
Models"):
1. Summarise: one LLM call per redacted transcript gives a summary of about 20 words of why the
   customer called (the call_reason from analysis can be reused).
2. Generate: take the summaries in random batches of 200. For the first batch the LLM proposes
   a taxonomy (name and one-line description per label); for each later batch it revises the
   current taxonomy (merge, split, rename, add) so it still covers the new summaries.
3. Review: a final pass checks the labels are distinct, cover the calls, and are at a useful
   level of detail; target about 10 labels plus Other.
4. Hand-off: write the proposal next to config/scenarios.yaml for the business to review. It is
   never applied automatically; once accepted, `classify` relabels all calls.
Discovery runs on redacted text only and, like everything else, through the local gateway.
"""
from __future__ import annotations

MIN_CALLS = 200


class NotReady(RuntimeError):
    pass


def discover_scenarios(real_calls: int) -> None:
    if real_calls < MIN_CALLS:
        raise NotReady(f"Scenario discovery needs {MIN_CALLS}+ real analysed calls; found {real_calls}. "
                       "Until then the placeholder list in config/scenarios.yaml is used.")
    raise NotImplementedError("Scenario discovery is planned (see call_analytics/discover.py) but not built yet.")
