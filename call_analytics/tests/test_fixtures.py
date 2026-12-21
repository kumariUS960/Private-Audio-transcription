"""The 12 synthetic transcripts: valid, consistent, varied, and with details to redact."""
import copy
import json
import re
import subprocess
import sys

import pytest
import yaml

from call_analytics.config import REPO_ROOT, load_config
from call_analytics.ingest import ingest_fixtures
from call_analytics.manifest import Manifest
from call_analytics.schemas import transcript_errors
from call_analytics.stats import call_stats

FIXTURES = REPO_ROOT / "fixtures" / "transcripts"
FILES = sorted(FIXTURES.glob("*.json"))                       # the 12 hand-written calls
BULK = sorted((FIXTURES / "bulk").glob("*.json"))             # generated, to fill the dashboard
ALL_DIALOGUES = yaml.safe_load((REPO_ROOT / "fixtures" / "dialogues.yaml").read_text())
DIALOGUES = [d for d in ALL_DIALOGUES if not d.get("bulk")]
CFG = load_config()
TAGS = CFG.get("non_speech_tags")
# Placeholder scenario list from the brief (section 7). M5 moves it to config/scenarios.yaml.
SCENARIOS = {"Billing dispute", "Payment or double charge", "Delivery or order delay", "Refund status",
             "Account access or login", "Plan or product change", "Cancellation request",
             "Technical fault", "Information request", "Complaint about previous service", "Other"}
OUTCOMES = {"resolved_on_call", "escalated", "callback_promised", "unresolved"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def all_text():
    return "\n".join(s["text"] for f in FILES for s in load(f)["segments"])


def test_twelve_fixtures_with_unique_ids():
    assert len(FILES) == 12
    ids = [load(f)["call_id"] for f in FILES]
    assert len(set(ids)) == 12
    assert [f.stem for f in FILES] == ids


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_is_valid(path):
    doc = load(path)
    assert transcript_errors(doc, TAGS) == []
    assert doc["synthetic"] is True
    assert doc["source"]["type"] == "fixture"
    assert doc["processing"]["redaction"] is None and doc["redactions"] == {}   # raw, before M3


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_is_a_realistic_two_channel_call(path):
    doc = load(path)
    assert doc["audio"]["channels"] == 2 and doc["audio"]["sample_rate_hz"] == 8000
    assert 240 <= doc["audio"]["duration_s"] <= 480                     # calls run 4 to 8 minutes
    roles = {s["id"]: s["role"] for s in doc["speakers"]}
    assert sorted(roles.values()) == ["agent", "customer"]
    assert {s["channel"] for s in doc["speakers"]} == {0, 1}
    assert all(s["role_source"] == "channel" for s in doc["speakers"])
    spoken = {roles[s["speaker"]] for s in doc["segments"] if s["speaker"] is not None}
    assert spoken == {"agent", "customer"}
    # stats match the timeline (same code as the pipeline)
    assert doc["stats"] == call_stats(doc["segments"], doc["speakers"], CFG.get("hold.music_tags"),
                                      CFG.get("hold.silence_threshold_s"))


def test_mix_of_call_lengths():
    minutes = sorted(load(f)["audio"]["duration_s"] / 60 for f in FILES)
    assert sum(4 <= m < 6 for m in minutes) >= 8                        # most calls are typical
    assert sum(7 <= m <= 8 for m in minutes) >= 2                       # and some long ones


def test_mix_of_hold_methods_and_interruptions():
    methods = [load(f)["stats"]["hold_method"] for f in FILES]
    assert {"music_tags", "both_silent", "none"} <= set(methods)
    overlaps = 0
    for f in FILES:
        speech = [s for s in load(f)["segments"] if s["speaker"] is not None]
        overlaps += sum(1 for a, b in zip(speech, speech[1:]) if b["start"] < a["end"] and a["speaker"] != b["speaker"])
    assert overlaps >= 8


def test_dialogue_labels_cover_scenarios_and_outcomes():
    assert [d["call_id"] for d in DIALOGUES] == [f.stem for f in FILES]
    scenarios = [d["expected"]["scenario"] for d in DIALOGUES]
    outcomes = [d["expected"]["outcome"] for d in DIALOGUES]
    assert set(scenarios) <= SCENARIOS
    assert len(set(scenarios)) >= 8
    assert set(outcomes) == OUTCOMES
    assert len(scenarios) > len(set(scenarios))                                 # some repeats
    assert sum(d["expected"]["customer_mood"] == "angry" for d in DIALOGUES) >= 2
    # repeats of one scenario with different outcomes
    by_scenario = {}
    for d in DIALOGUES:
        by_scenario.setdefault(d["expected"]["scenario"], set()).add(d["expected"]["outcome"])
    assert sum(len(o) > 1 for o in by_scenario.values()) >= 2


def test_expected_labels_are_not_in_the_transcripts():
    for f in FILES:
        text = f.read_text()
        assert "expected" not in text and "resolved_on_call" not in text


def test_details_for_redaction_are_present():
    text = all_text()
    assert len(re.findall(r"\b07700 900\d{3}\b", text)) >= 5                # UK phone numbers
    assert re.search(r"\+91 \d{5} \d{5}\b", text)                           # Indian phone, written
    assert re.search(r"plus nine one(, [a-z ]+){2}", text)                    # Indian phone, spoken
    assert re.search(r"\+1 \d{3}-555-01\d\d\b", text)                        # US phone
    assert re.search(r"\+1 \(\d{3}\) 555-01\d\d\b", text)                    # Canadian phone
    assert re.search(r"PIN code \d{6}\b", text)                               # Indian PIN code
    assert re.search(r"zip \d{5}\b", text)                                    # US ZIP code
    assert len(re.findall(r"[\w.]+@example\.com", text)) >= 4                # emails
    assert len(re.findall(r"(?<![\w-])\d{8}\b", text)) >= 8                  # account numbers
    assert len(re.findall(r"\bORD-\d{6}\b", text)) >= 4                      # order numbers
    assert len(re.findall(r"\bTCK-\d{6}\b", text)) >= 4                      # ticket numbers
    assert "Daniel Okafor" in text and "Sandra Whitfield" in text            # names
    words = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|double \w+)"
    spoken = re.findall(rf"\b{words}(?:[ ,]+{words}){{5,}}", text, re.IGNORECASE)
    assert spoken, "need at least one number spoken as words"


def test_fixtures_are_up_to_date_with_dialogues():
    r = subprocess.run([sys.executable, str(REPO_ROOT / "fixtures" / "build_fixtures.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_generated_calls_are_valid_and_spread():
    generated = [d for d in ALL_DIALOGUES if d.get("bulk")]
    assert len(BULK) == len(generated) == 90
    assert [d["call_id"] for d in generated] == [f.stem for f in BULK]
    for f in BULK:
        doc = load(f)
        assert transcript_errors(doc, TAGS) == [] and doc["synthetic"] is True
        assert "expected" not in f.read_text(encoding="utf-8") and "resolved_on_call" not in f.read_text(encoding="utf-8")
    by_scenario = {}
    for d in ALL_DIALOGUES:
        by_scenario[d["expected"]["scenario"]] = by_scenario.get(d["expected"]["scenario"], 0) + 1
    assert set(by_scenario) <= SCENARIOS
    assert sum(n >= 5 for s, n in by_scenario.items() if s != "Other") == 10
    for key, values in (("outcome", OUTCOMES), ("severity", {"Critical", "High", "Medium", "Low"})):
        assert {d["expected"][key] for d in generated} == values
    holds = [load(f)["stats"]["hold_time_s"] for f in BULK]
    assert 15 <= sum(h == 0 for h in holds) and sum(h > 120 for h in holds) >= 8


# ---- the validator catches broken transcripts ----------------------------------
GOOD = load(FILES[0])


@pytest.mark.parametrize("breakage,expected", [
    (lambda d: d.pop("stats"), "'stats' is a required property"),
    (lambda d: d.update(synthetic="yes"), "synthetic"),
    (lambda d: d["segments"][0].update(speaker=7), "speaker 7 is not in speakers"),
    (lambda d: d["segments"][0].update(speaker=None), "is not a non-speech tag"),
    (lambda d: d["segments"].reverse(), "not sorted"),
    (lambda d: d["segments"][1].update(end=0.0), "is before start"),
    (lambda d: d["segments"][1].update(id=7), "id 7 should be 1"),
    (lambda d: d["segments"][1].pop("id"), "some have an id and some do not"),
    (lambda d: d["segments"][0].update(id="a"), "id"),
    (lambda d: d["segments"][-1].update(end=99999), "after the audio ends"),
    (lambda d: d["stats"].update(hold_method="guess"), "hold_method"),
    (lambda d: d["speakers"][0].update(role="supervisor"), "role"),
    (lambda d: d.update(agent_name="Priya"), "agent_name"),          # no extra fields, no agent ids
])
def test_validator_rejects(breakage, expected):
    doc = copy.deepcopy(GOOD)
    breakage(doc)
    errors = transcript_errors(doc, TAGS)
    assert any(expected in e for e in errors), errors


def test_segment_ids_are_numbered_in_order_everywhere():
    from call_analytics.schemas import number_segments
    for f in FILES + BULK:
        segs = load(f)["segments"]
        assert [s["id"] for s in segs] == list(range(len(segs))), f.name
        assert list(segs[0]) == ["id", "start", "end", "speaker", "text"]
    plain = [{"start": 1.0, "end": 2.0, "speaker": 0, "text": "a"}, {"start": 3.0, "end": 4.0, "speaker": None, "text": "[Music]"}]
    numbered = number_segments(plain)
    assert [s["id"] for s in numbered] == [0, 1] and "id" not in plain[0]
    assert number_segments(numbered) == numbered                     # renumbering is stable
    old = copy.deepcopy(GOOD)
    for s in old["segments"]:
        s.pop("id", None)
    assert transcript_errors(old, TAGS) == []                        # files without ids stay valid


# ---- --from-fixtures --------------------------------------------------------------
def test_ingest_fixtures(make_config, tmp_path):
    cfg = make_config()
    with Manifest(cfg.path("manifest_db")) as m:
        s = ingest_fixtures(cfg, m)
        assert (s.found, s.added, s.failed) == (12, 12, 0)
        rows = list(m.rows())
        assert {r["file_id"] for r in rows} == {f.stem for f in FILES}
        assert all(r["status"] == "transcribed" and r["synthetic"] == 1 for r in rows)
        assert [r["file_id"] for r in m.pending("redact")] == sorted(f.stem for f in FILES)
        copied = sorted(p.name for p in cfg.path("raw_transcripts").glob("*.json"))
        assert copied == [f.name for f in FILES]
        assert (cfg.path("raw_transcripts") / "syn_001.json").read_text() == FILES[0].read_text()

        s = ingest_fixtures(cfg, m)                                     # rerun
        assert (s.added, s.already) == (0, 12)


def test_ingest_fixtures_rejects_bad_ones(make_config, tmp_path):
    folder = tmp_path / "fx"
    folder.mkdir()
    real = copy.deepcopy(GOOD)
    real["synthetic"] = False
    (folder / "real.json").write_text(json.dumps(real))
    (folder / "broken.json").write_text("{not json")
    cfg = make_config()
    with Manifest(cfg.path("manifest_db")) as m:
        s = ingest_fixtures(cfg, m, folder)
        assert (s.added, s.failed) == (0, 2)
        errors = {e["source_ref"]: e["error"] for e in m.ingest_errors()}
        assert "synthetic" in errors["real.json"] and "JSONDecodeError" in errors["broken.json"]


def test_cli_from_fixtures(make_config, tmp_path, capsys):
    from call_analytics.__main__ import main
    cfg_file = tmp_path / "cfg.yaml"
    cfg_file.write_text(yaml.safe_dump(make_config().data))
    assert main(["ingest", "--from-fixtures", "--config", str(cfg_file)]) == 0
    out = capsys.readouterr().out
    assert "added 12" in out and f"added {len(BULK)}" in out
    assert main(["status", "--config", str(cfg_file)]) == 0
    out = capsys.readouterr().out
    total = 12 + len(BULK)
    assert f"transcribed  {total}" in out and f"synthetic transcripts (fixtures): {total}" in out
