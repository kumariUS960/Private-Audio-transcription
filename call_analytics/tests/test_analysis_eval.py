import json

from call_analytics.analysis_eval import evaluate_analysis, mood_matches

LEVELS = ["Critical", "High", "Medium", "Low"]


def write(folder, call_id, outcome, severities, scores, scenario="Other"):
    point = lambda s: {"score": s, "evidence": "x"}
    folder.mkdir(exist_ok=True)
    (folder / f"{call_id}.json").write_text(json.dumps({
        "call_id": call_id,
        "scenario": scenario,
        "problems": [{"description": "d", "severity": s, "evidence": {"quote": "q", "start": 0}} for s in severities],
        "resolution": {"steps": [], "outcome": outcome, "confirmed_with_customer": True},
        "sentiment": dict(zip(("start", "middle", "end"), map(point, scores))),
        "meta": {"quotes_found": 3, "quotes_total": 4, "flags": ["x"]},
    }))


def test_scores_against_expected_labels(tmp_path):
    out = tmp_path / "analysis"
    # syn_001 expects resolved_on_call, Medium, calm; syn_002 escalated, Critical, angry
    write(out, "syn_001", "resolved_on_call", ["Low", "Medium"], [0, 1, 1], "Billing dispute")
    write(out, "syn_002", "unresolved", ["High"], [-2, -1, 0], "Other")
    write(out, "real_001", "unresolved", ["High"], [0, 0, 0], "Other")         # unlabelled: counts for Other share
    rep = evaluate_analysis(out, LEVELS)
    assert [r["call_id"] for r in rep.rows] == ["syn_001", "syn_002"]
    assert rep.accuracy("scenario") == 0.5
    assert rep.other_share == 2 / 3 and len(rep.scenarios_seen) == 3
    assert rep.accuracy("outcome") == 0.5 and rep.accuracy("severity") == 0.5 and rep.accuracy("mood") == 1.0
    assert rep.rows[0]["severity"]["got"] == "Medium"                  # the most severe problem counts
    assert len(rep.missing) == 100 and (rep.quotes_found, rep.quotes_total, rep.flagged) == (6, 8, 2)
    text = rep.markdown()
    assert "| outcome | 1 / 2 | 50% |" in text and "| scenario | 1 / 2 | 50% |" in text
    assert "Calls in Other: 2 / 3 (67%)" in text and "**escalated / unresolved**" in text


def test_mood_mapping():
    assert mood_matches("angry", -2) and not mood_matches("angry", -1)
    assert mood_matches("anxious", -1) and mood_matches("frustrated", -1)
    assert mood_matches("calm", 0) and mood_matches("positive", 2) and not mood_matches("positive", 0)


def test_calls_without_sentiment_are_counted_but_not_scored_for_mood(tmp_path):
    out = tmp_path / "analysis"
    write(out, "syn_001", "resolved_on_call", ["Medium"], [0, 0, 0], "Billing dispute")
    write(out, "syn_002", "escalated", ["Critical"], [0, 0, 0], "Payment or double charge")
    a = json.loads((out / "syn_002.json").read_text())
    a["sentiment"] = None
    (out / "syn_002.json").write_text(json.dumps(a))
    rep = evaluate_analysis(out, LEVELS)
    assert len(rep.rows) == 2 and rep.accuracy("outcome") == 1.0      # counted in totals
    assert len(rep.scored("mood")) == 1 and rep.accuracy("mood") == 1.0
    text = rep.markdown()
    assert "| mood | 1 / 1 (1 without sentiment, not scored) | 100% |" in text
    assert "angry / n/a" in text
