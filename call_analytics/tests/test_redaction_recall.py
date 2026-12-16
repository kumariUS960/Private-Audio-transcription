"""Every detail planted in the fixtures is redacted (fixtures/pii_labels.yaml)."""
import json

import pytest
import yaml

pytest.importorskip("presidio_analyzer")
spacy = pytest.importorskip("spacy")

from call_analytics.config import REPO_ROOT, load_config  # noqa: E402
from call_analytics.redact import Redactor  # noqa: E402
from call_analytics.redaction_eval import KEEP_LABELS, LABELS, evaluate, evaluate_keep  # noqa: E402

CFG = load_config()
MODELS = [m for m in (CFG.get("redaction.nlp_model"), "en_core_web_sm") if spacy.util.is_package(m)]
FIXTURES = REPO_ROOT / "fixtures" / "transcripts"


def test_labels_match_the_fixtures():
    labels = yaml.safe_load(LABELS.read_text())
    assert sorted(labels) == sorted(p.stem for p in FIXTURES.glob("*.json"))
    for call_id, items in labels.items():
        text = "\n".join(s["text"] for s in json.loads((FIXTURES / f"{call_id}.json").read_text())["segments"])
        for item in items:
            assert item[1] in text, (call_id, item)


@pytest.mark.skipif(not MODELS, reason="no spaCy English model installed")
@pytest.mark.parametrize("model", list(dict.fromkeys(MODELS)))
def test_recall_on_fixtures(model):
    report = evaluate(Redactor(CFG, nlp_model=model), FIXTURES)
    print("\n" + report.markdown())
    assert report.missed == [], report.markdown()
    assert sum(report.right_type.values()) >= sum(report.planted.values()) - 2      # types nearly all right
    assert report.false_positives == [], report.markdown()


@pytest.mark.skipif(not MODELS, reason="no spaCy English model installed")
@pytest.mark.parametrize("model", list(dict.fromkeys(MODELS)))
def test_needed_details_are_kept(model):
    report = evaluate_keep(Redactor(CFG, nlp_model=model), FIXTURES)
    print("\n" + report.markdown())
    assert sum(report.should_keep.values()) >= 90
    assert set(report.should_keep) == {"MONEY", "DATE", "COUNT_DURATION", "PRODUCT", "CITY"}
    assert report.lost == [], report.markdown()


def test_keep_labels_are_not_personal():
    """Nothing in the keep list may also be a planted personal detail."""
    import re
    pii = {item[1] for items in yaml.safe_load(LABELS.read_text()).values() for item in items
           if len(item) < 3}                                    # optional ones (countries) may overlap
    keep = yaml.safe_load(KEEP_LABELS.read_text())
    phrases = [p for items in keep["fixtures"].values() for _, p in items]
    phrases += [p for sent in keep["sentences"] for _, p in sent["keep"]]
    def contains(outer, inner):
        return re.search(r"(?<!\w)" + re.escape(inner) + r"(?!\w)", outer)

    assert not [p for p in phrases if any(contains(p, x) or contains(x, p) for x in pii)]
