"""M5: scenario list, guided choice, per-call shuffle, reclassification, Other share."""
import json

import pytest
import yaml

from call_analytics.analysis_eval import expected_labels, missing_scenarios
from call_analytics.analyse import run_analysis
from call_analytics.classify import (classify_call, classify_schema, load_scenarios, option_order, other_share,
                                     run_classify, set_scenario)
from call_analytics.config import REPO_ROOT, load_config
from call_analytics.discover import NotReady, discover_scenarios
from call_analytics.llm import LLMClient, LLMError
from call_analytics.prompts import build_classify_messages

from .conftest import FakeClient

CFG = load_config()
SC = load_scenarios(CFG)
DOC = json.loads((REPO_ROOT / "fixtures" / "transcripts" / "syn_002.json").read_text())


def test_placeholder_list_covers_every_expected_scenario():
    assert missing_scenarios(SC.names) == []
    assert {e["scenario"] for e in expected_labels().values()} <= set(SC.names)
    assert SC.names[-1] == "Other" and len(SC.names) == 11
    assert all(s["description"] for s in SC.items)


def test_coverage_check_reports_a_missing_scenario(tmp_path):
    names = [n for n in SC.names if n != "Refund status"]
    assert missing_scenarios(names) == ["Refund status"]


@pytest.mark.parametrize("bad, msg", [
    ({"scenarios": [{"name": "A"}, {"name": "A"}, {"name": "Other"}]}, "unique"),
    ({"scenarios": [{"name": "Other"}, {"name": "A"}]}, "must be the last"),
    ({"scenarios": []}, "needs a list"),
])
def test_bad_scenario_files_are_refused(make_config, tmp_path, bad, msg):
    path = tmp_path / "scenarios.yaml"
    path.write_text(yaml.safe_dump(bad))
    cfg = make_config()
    cfg.data.setdefault("analysis", {})["scenarios_file"] = str(path)
    with pytest.raises(ValueError, match=msg):
        load_scenarios(cfg)


def test_shuffle_is_per_call_repeatable_and_keeps_other_last():
    orders = {cid: [s["name"] for s in option_order(cid, SC)] for cid in (f"syn_{i:03d}" for i in range(1, 13))}
    assert orders["syn_001"] == [s["name"] for s in option_order("syn_001", SC)]        # repeatable
    assert len({tuple(o) for o in orders.values()}) > 6                                 # differs per call
    assert all(o[-1] == "Other" and sorted(o) == sorted(SC.names) for o in orders.values())
    first = {o[0] for o in orders.values()}
    assert len(first) > 3                                     # the first option moves around


def test_prompt_lists_the_options_in_this_calls_order():
    order = option_order(DOC["call_id"], SC)
    text = build_classify_messages(DOC, order)[1]["content"]
    positions = [text.index(f"- {s['name']}: {s['description']}") for s in order]
    assert positions == sorted(positions)
    assert "Choose Other only if no other scenario fits" in text and "=== TRANSCRIPT START ===" in text


def test_schema_allows_only_listed_names():
    order = option_order("x", SC)
    schema = classify_schema(order)
    assert schema["properties"]["scenario"]["enum"] == [s["name"] for s in order]
    assert schema["additionalProperties"] is False


def test_unlisted_answer_is_retried(make_config):
    answers = iter(['{"scenario": "Broadband outage"}', '{"scenario": "Technical fault"}'])
    fake = FakeClient(lambda body: next(answers))
    scenario, meta = classify_call(DOC, LLMClient(make_config(), client=fake), SC)
    assert scenario == "Technical fault" and meta["attempts"] == 2
    assert "is not one of" in meta["failed_attempts"][0]
    assert meta["options_order"] == [s["name"] for s in option_order(DOC["call_id"], SC)]
    assert meta["list_version"] == SC.version


def test_no_valid_answer_fails(make_config):
    with pytest.raises(LLMError):
        classify_call(DOC, LLMClient(make_config(), client=FakeClient(lambda b: '{"scenario": "x"}')), SC)


def test_set_scenario_places_it_after_call_reason():
    out = set_scenario({"call_id": "c", "call_reason": "r", "problems": [], "meta": {"a": 1}}, "Other", {"m": 1})
    assert list(out) == ["call_id", "call_reason", "scenario", "problems", "meta"]
    assert out["meta"] == {"a": 1, "scenario": {"m": 1}}
    again = set_scenario(out, "Refund status", {"m": 2})
    assert again["scenario"] == "Refund status" and list(again) == list(out)


def test_other_share():
    assert other_share(["Other", "Refund status", "Other", "Technical fault"]) == 0.5
    assert other_share([]) == 0.0


def test_reclassify_after_list_change(redacted_fixtures):
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient()))
    before = {p.stem: json.loads(p.read_text()) for p in cfg.path("analysis").glob("*.json")}
    fake = FakeClient()
    s = run_classify(cfg, llm=LLMClient(cfg, client=fake))
    assert (s.done, s.failed) == (12, 0) and len(fake.requests) == 12          # one call each, no extraction
    after = {p.stem: json.loads(p.read_text()) for p in cfg.path("analysis").glob("*.json")}
    for cid, a in after.items():
        assert {k: v for k, v in a.items() if k != "meta"} == {k: v for k, v in before[cid].items() if k != "meta"}
    assert "in Other" in s.line()


def test_reclassify_failure_keeps_old_scenario(redacted_fixtures):
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, limit=1, llm=LLMClient(cfg, client=FakeClient()))
    old = json.loads((cfg.path("analysis") / "syn_001.json").read_text())["scenario"]
    s = run_classify(cfg, llm=LLMClient(cfg, client=FakeClient(lambda b: "nope")))
    assert s.failed == 1
    assert json.loads((cfg.path("analysis") / "syn_001.json").read_text())["scenario"] == old


def test_mock_picks_only_offered_names(mock_llm):
    order = option_order(DOC["call_id"], SC)
    body = {"messages": build_classify_messages(DOC, order),
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": classify_schema(order)}}}
    assert json.loads(mock_llm.respond(body))["scenario"] in SC.names
    small = [{"name": "Weather", "description": "d"}, {"name": "Other", "description": "d"}]
    body = {"messages": build_classify_messages(DOC, small),
            "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": classify_schema(small)}}}
    assert json.loads(mock_llm.respond(body)) == {"scenario": "Other"}          # nothing matches: fallback


def test_discover_is_a_stub():
    with pytest.raises(NotReady, match="200"):
        discover_scenarios(12)
    with pytest.raises(NotImplementedError):
        discover_scenarios(250)


def scenario_fails(mock_llm):
    """Extraction answers normally; every scenario request gets an unlisted name."""
    def answer(body):
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        return '{"scenario": "Weather"}' if "problems" not in props else mock_llm.respond(body)
    return answer


def test_failed_first_classification_is_unclassified(redacted_fixtures, mock_llm):
    cfg, m = redacted_fixtures
    s = run_analysis(cfg, m, limit=2, llm=LLMClient(cfg, client=FakeClient(scenario_fails(mock_llm))), workers=1)
    assert (s.done, s.failed, s.unclassified, s.in_other) == (2, 0, 2, 0)
    assert "2 Unclassified" in s.line()
    a = json.loads((cfg.path("analysis") / "syn_001.json").read_text())
    assert a["scenario"] == "Unclassified" and a["problems"]                  # extraction kept
    assert "5 attempts" in a["meta"]["scenario"]["error"]
    assert m.get("syn_001")["status"] == "analysed"

    from call_analytics.analysis_eval import evaluate_analysis
    rep = evaluate_analysis(cfg.path("analysis"), ["Critical", "High", "Medium", "Low"], SC)
    text = rep.markdown()
    assert "Calls in Other: 0 / 2 (0%)" in text and "Calls Unclassified (scenario call failed; rerun classify): 2 / 2" in text
    assert rep.accuracy("scenario") == 0.0

    s = run_classify(cfg, llm=LLMClient(cfg, client=FakeClient()))                # a later rerun fixes them
    assert s.done == 2
    assert json.loads((cfg.path("analysis") / "syn_001.json").read_text())["scenario"] in SC.names


def test_unclassified_cannot_be_a_scenario(make_config, tmp_path):
    path = tmp_path / "scenarios.yaml"
    path.write_text(yaml.safe_dump({"scenarios": [{"name": "Unclassified"}, {"name": "Other"}]}))
    cfg = make_config()
    cfg.data.setdefault("analysis", {})["scenarios_file"] = str(path)
    with pytest.raises(ValueError, match="failure marker"):
        load_scenarios(cfg)
    assert "Unclassified" not in SC.names and SC.unclassified == "Unclassified"
