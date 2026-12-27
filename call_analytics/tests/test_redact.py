"""Redaction: recognisers, merging, transcripts and the batch stage.

Uses the small spaCy model so the tests run fast; recall with the configured model is
checked in test_redaction_recall.py.
"""
import json

import pytest

pytest.importorskip("presidio_analyzer")
spacy = pytest.importorskip("spacy")
if not spacy.util.is_package("en_core_web_sm"):
    pytest.skip("en_core_web_sm not installed", allow_module_level=True)

from call_analytics.config import REPO_ROOT, load_config  # noqa: E402
from call_analytics.ingest import ingest_fixtures  # noqa: E402
from call_analytics.manifest import Manifest  # noqa: E402
from call_analytics.redact import Finding, Redactor, run_redaction, spoken_digit_count  # noqa: E402
from call_analytics.schemas import transcript_errors  # noqa: E402


@pytest.fixture(scope="module")
def redactor():
    return Redactor(load_config(), nlp_model="en_core_web_sm")


def red(redactor, text, prev=""):
    return redactor.redact_text(text, prev)[0]


@pytest.mark.parametrize("text,expected", [
    # forms the speech model writes on real audio
    ("The order number is Ord419937.", "The order number is <ORDER_ID>."),
    ("The order was ordered 772051.", "The order was ordered <ORDER_ID>."),
    ("Call 07700900000193.", "Call <PHONE_NUMBER>."),
    ("It is O seven seven double O nine double O three one eight.", "It is <PHONE_NUMBER>."),
    ("It is zero seven seven zero zero nine hundred thousand two hundred and fifty six.", "It is <PHONE_NUMBER>."),
    ("We have plus ninety-one ninety-eight thousand seven hundred and sixty-five forty-three thousand two "
     "hundred and ten.", "We have <PHONE_NUMBER>."),
    ("I live at 14 large close.", "I live at <ADDRESS>."),
    ("That is one hundred and sixty-nine pounds.", "That is one hundred and sixty-nine pounds."),
    # ids from config patterns
    ("The order was ORD-583214.", "The order was <ORDER_ID>."),
    ("Your reference is TCK-204417.", "Your reference is <TICKET_ID>."),
    ("It's 30981546.", "It's <ACCOUNT_ID>."),
    # phones: UK, India, US, Canada
    ("Call 07700 900417 please.", "Call <PHONE_NUMBER> please."),
    ("It is +91 98765 43210.", "It is <PHONE_NUMBER>."),
    ("My other one, +1 202-555-0143.", "My other one, <PHONE_NUMBER>."),
    ("Use +1 (416) 555-0182 instead.", "Use <PHONE_NUMBER> instead."),
    # postcodes: UK written and spoken, Indian PIN, US ZIP
    ("The postcode is SW1A 1AA.", "The postcode is <POSTCODE>."),
    ("L S nine, four Q T.", "<POSTCODE>."),
    ("Bengaluru, PIN code 560034.", "Bengaluru, PIN code <POSTCODE>."),     # city kept on its own
    ("Texas, zip 78704.", "Texas, zip <POSTCODE>."),
    # emails, written and spoken
    ("Email is better, jo.bloggs@example.com.", "Email is better, <EMAIL_ADDRESS>."),
    ("It's jo dot bloggs at example dot co dot uk.", "It's <EMAIL_ADDRESS>."),
    # dates of birth and addresses
    ("Born the fourteenth of March, nineteen eighty six.", "Born <DATE_OF_BIRTH>."),
    ("Date of birth, ninth of September, two thousand and one.", "Date of birth, <DATE_OF_BIRTH>."),
    # a full date without "birth" or "born" nearby is an order or delivery date: kept
    ("Ordered on the ninth of September, two thousand and twenty six.",
     "Ordered on the ninth of September, two thousand and twenty six."),
    ("Due on 14/12/2026.", "Due on 14/12/2026."),
    ("I live at twenty two Kestrel Way.", "I live at <ADDRESS>."),
    ("It's 1420 Maple Avenue, Austin, Texas, zip 78704.", "It's <ADDRESS>, zip <POSTCODE>."),
    # card ending, written
    ("The card ending 4417 was charged.", "The card ending <CARD_NUMBER> was charged."),
    # names after the usual lead-ins
    ("Thanks for calling, my name is Priya Raman.", "Thanks for calling, my name is <PERSON>."),
    ("Thank you so much, Jonah.", "Thank you so much, <PERSON>."),
    # found by a spot check on sentences that are not in the fixtures
    ("Hello, I'm Siobhan Ní Bhriain from Leeds.", "Hello, I'm <PERSON> from Leeds."),
    ("The order number is ORD 583214, sorry, O R D 583214.",
     "The order number is <ORDER_ID>, sorry, <ORDER_ID>."),
    ("My account is 4512-7739.", "My account is <ACCOUNT_ID>."),
    ("Date of birth is 03/11/1984.", "Date of birth is <DATE_OF_BIRTH>."),
    # product names from redaction.keep_terms survive even when read as a person
    ("Move me to Unlimited Max, please.", "Move me to Unlimited Max, please."),
    ("You can reach me on 0161 496 0734.", "You can reach me on <PHONE_NUMBER>."),
    ("My email is anil underscore k at example dot in.", "My email is <EMAIL_ADDRESS>."),
    # words that look like names but are not
    ("Email is better.", "Email is better."),
    ("Yes, the Wi-Fi is fine.", "Yes, the Wi-Fi is fine."),
    ("Refund of twelve pounds ninety nine, three to five working days.",
     "Refund of twelve pounds ninety nine, three to five working days."),
])
def test_recognisers(redactor, text, expected):
    assert red(redactor, text) == expected


@pytest.mark.parametrize("text", ["Sorry, Mrs Whitfield.", "Thank you, Mr Okafor.", "Right, Ms Kowalski."])
def test_surname_after_title_is_removed(redactor, text):
    out = red(redactor, text)       # "Mrs <PERSON>" or "<PERSON>": both fine, the surname must go
    assert "<PERSON>" in out and text.split()[-1].rstrip(".") not in out


def test_spoken_digit_count():
    assert spoken_digit_count("oh seven seven double oh, nine double oh, three one eight") == 11
    assert spoken_digit_count("plus nine one, nine eight four five zero") == 7
    assert spoken_digit_count("triple five") == 3


@pytest.mark.parametrize("prev,text,expected", [
    ("Can I take your account number?", "Four five one two, seven seven three nine.", "<ACCOUNT_ID>."),
    ("", "The card ending four four one seven was used.", "The card ending <CARD_NUMBER> was used."),
    ("What's the best mobile number?", "It's oh seven seven double oh, nine double oh, three one eight.",
     "It's <PHONE_NUMBER>."),
    ("", "It's plus nine one, nine eight four five zero, one two three four six.", "It's <PHONE_NUMBER>."),
    ("Read me the code.", "Five, three, nine, one, two, zero.", "<NUMBER_SEQUENCE>."),
    ("", "Five, three, nine, one, two, zero.", "<NUMBER_SEQUENCE>."),           # no keyword
    ("", "The mobile ending three one eight.", "The mobile ending three one eight."),  # under 4 digits
    ("", "Oh, that one is fine.", "Oh, that one is fine."),
    # counts and amounts: a unit word after the run means it is not an identifier
    ("Have you tried the mobile app?", "I tried one, two, three, four times.", "I tried one, two, three, four times."),
    ("What's your mobile bill?", "One nine nine nine rupees.", "One nine nine nine rupees."),
    # keywords match whole words only: "spinning" is not "pin"
    ("The wheel keeps spinning.", "Four five one two.", "<NUMBER_SEQUENCE>."),
])
def test_spoken_numbers_typed_by_nearest_keyword(redactor, prev, text, expected):
    assert red(redactor, text, prev) == expected


def test_nearest_keyword_wins(redactor):
    text = "Account holder here, my mobile is nine eight four five zero."
    assert red(redactor, text) == "Account holder here, my mobile is <PHONE_NUMBER>."


def test_place_names_switch():
    import copy
    cfg = load_config()
    data = copy.deepcopy(cfg.data)
    data["redaction"]["redact_place_names"] = True
    strict = Redactor(type(cfg)(data), nlp_model="en_core_web_sm")
    assert "LOCATION" in strict.entities
    assert red(strict, "I live in Manchester now.") == "I live in <LOCATION> now."


def test_merge_never_leaves_part_of_an_overlap():
    spans = Redactor.merge([Finding(0, 10, "PERSON", 0.85, "presidio"),
                            Finding(5, 20, "ADDRESS", 0.85, "pattern"),
                            Finding(30, 35, "PERSON", 0.5, "presidio")])
    assert [(s.start, s.end, s.entity) for s in spans] == [(0, 20, "ADDRESS"), (30, 35, "PERSON")]


def test_redact_transcript(redactor):
    doc = json.loads((REPO_ROOT / "fixtures" / "transcripts" / "syn_001.json").read_text())
    out, spans = redactor.redact_transcript(doc)
    assert transcript_errors(out, load_config().get("non_speech_tags")) == []
    assert out["processing"]["redaction"].startswith("presidio-")
    assert out["redactions"]["PERSON"] >= 3 and out["redactions"]["ACCOUNT_ID"] == 1
    assert sum(out["redactions"].values()) == sum(len(s) for s in spans)
    text = json.dumps(out)
    for secret in ("Okafor", "45127739", "Larch Close", "daniel.okafor@example.com", "nineteen eighty six"):
        assert secret not in text
    music = [s for s in out["segments"] if s["speaker"] is None]
    assert music and all(s["text"] == "[Music]" for s in music)
    assert [(s["start"], s["end"]) for s in out["segments"]] == [(s["start"], s["end"]) for s in doc["segments"]]
    assert doc["redactions"] == {} and "Okafor" in json.dumps(doc)              # input untouched


def test_redaction_keeps_segment_ids_count_and_times(redactor):
    for path in sorted((REPO_ROOT / "fixtures" / "transcripts").glob("*.json")):
        doc = json.loads(path.read_text())
        out, _ = redactor.redact_transcript(doc)
        assert len(out["segments"]) == len(doc["segments"]) > 0
        assert [s["id"] for s in out["segments"]] == [s["id"] for s in doc["segments"]] == list(range(len(doc["segments"])))
        assert [(s["start"], s["end"]) for s in out["segments"]] == [(s["start"], s["end"]) for s in doc["segments"]]


def test_stage_reads_raw_writes_redacted_and_resumes(make_config, redactor):
    cfg = make_config()
    with Manifest(cfg.path("manifest_db")) as m:
        ingest_fixtures(cfg, m)
        (cfg.path("raw_transcripts") / "syn_003.json").unlink()                  # one input is missing
        s = run_redaction(cfg, m, limit=3, redactor=redactor)
        assert (s.done, s.failed) == (2, 1)
        assert m.get("syn_003")["status"] == "failed" and m.get("syn_003")["failed_stage"] == "redact"
        assert sorted(p.name for p in cfg.path("transcripts").glob("*")) == ["syn_001.json", "syn_002.json"]

        # put the file back: the rerun retries it and carries on with the rest
        (cfg.path("raw_transcripts") / "syn_003.json").write_text(
            (REPO_ROOT / "fixtures" / "transcripts" / "syn_003.json").read_text())
        s = run_redaction(cfg, m, redactor=redactor)
        assert (s.done, s.failed) == (10, 0)
        assert m.counts()["redacted"] == 12
        assert run_redaction(cfg, m, redactor=redactor).done == 0               # nothing left

        out = json.loads((cfg.path("transcripts") / "syn_003.json").read_text())
        assert out["redactions"] and "Castellano" not in json.dumps(out)
        assert "Castellano" in (cfg.path("raw_transcripts") / "syn_003.json").read_text()  # raw kept apart
