"""Readable wording for the call pages.

The keyword-rule stand-in sometimes stores a copied customer line as the summary or the problem. These helpers
replace such text with a short sentence built from the call's topic. Stored data is not changed.
"""

COPIED_SUMMARY = "The customer called because "
COPIED_PROBLEM = "Customer said:"


def summary(scenario: str, call_reason: str | None) -> str:
    if not call_reason:
        return "none"
    if call_reason.startswith(COPIED_SUMMARY):
        return f"The customer called about: {scenario.lower()}."
    return call_reason


def problem(scenario: str, description: str) -> str:
    return scenario if description.startswith(COPIED_PROBLEM) else description
