"""M6: analytics database and aggregates, checked against the analysis files by hand."""
import json
import shutil
from collections import defaultdict

import pytest

from call_analytics.analyse import run_analysis
from call_analytics.config import load_config
from call_analytics.aggregates import (Filters, all_aggregates, backends_present, call_detail, calls_by_scenario,
                                       drill_down, hold_time, problem_counts, resolution_definition, resolution_rate,
                                       sentiment_change, severity_mix, summary)
from call_analytics.db import connect, load_db
from call_analytics.llm import LLMClient

from .conftest import FakeClient

LEVELS = ["Critical", "High", "Medium", "Low"]
ALL = Filters(min_group_size=1)


@pytest.fixture
def loaded(redacted_fixtures):
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient(), backend="mock-llm"))
    shutil.rmtree(cfg.path("raw_transcripts"))            # the database never needs the raw folder
    s = load_db(cfg, m)
    assert (s.loaded, s.removed, s.skipped) == (12, 0, [])
    conn = connect(cfg.path("analytics_db"))
    files = {p.stem: json.loads(p.read_text()) for p in cfg.path("analysis").glob("*.json")}
    docs = {p.stem: json.loads(p.read_text()) for p in cfg.path("transcripts").glob("*.json")}
    yield cfg, m, conn, files, docs
    conn.close()


def worst(a):
    return min((p["severity"] for p in a["problems"]), key=LEVELS.index)


def by_scenario(files):
    groups = defaultdict(list)
    for cid, a in files.items():
        groups[a["scenario"]].append(cid)
    return groups


def test_tables_and_row_counts(loaded):
    cfg, m, conn, files, docs = loaded
    count = lambda t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]  # noqa: E731
    assert count("calls") == count("call_analysis") == 12
    assert count("segments") == sum(len(d["segments"]) for d in docs.values())
    assert count("problems") == sum(len(a["problems"]) for a in files.values())
    n_evidence = sum(len(a["problems"]) + len(a["resolution"]["steps"]) + (3 if a["sentiment"] else 0)
                     for a in files.values())
    assert count("evidence") == n_evidence
    assert count("scenarios") == 12                         # 11 from config plus Unclassified
    assert {r[0] for r in conn.execute("SELECT origin FROM calls")} == {"synthetic_text"}


def test_no_agent_identifiers_or_file_names(loaded):
    conn = loaded[2]
    cols = [(t, c[1]) for t in ("calls", "segments", "call_analysis", "scenarios", "problems", "evidence")
            for c in conn.execute(f"PRAGMA table_info({t})")]
    bad = [f"{t}.{c}" for t, c in cols if any(w in c.lower() for w in ("agent_name", "agent_id", "agent_ref",
                                                                         "employee", "file_name", "sha256"))]
    assert bad == []


def test_text_is_redacted(make_config):
    """Real redaction (Presidio, small model) then load: no planted detail reaches the database."""
    import yaml
    from call_analytics.ingest import ingest_fixtures
    from call_analytics.manifest import Manifest
    from call_analytics.redact import Redactor, run_redaction
    cfg = make_config()
    m = Manifest(cfg.path("manifest_db"))
    ingest_fixtures(cfg, m)
    run_redaction(cfg, m, redactor=Redactor(cfg, nlp_model="en_core_web_sm"))
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient()))
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    from call_analytics.config import REPO_ROOT
    planted = [i[1] for items in yaml.safe_load((REPO_ROOT / "fixtures" / "pii_labels.yaml").read_text()).values()
               for i in items if len(i) < 3]
    texts = [r[0] for r in conn.execute("SELECT text FROM segments UNION ALL SELECT quote FROM evidence "
                                        "UNION ALL SELECT call_reason FROM call_analysis")]
    assert len(texts) > 100
    assert not [p for p in planted if any(p in t for t in texts)]
    conn.close()
    m.close()


def test_segment_idx_is_the_transcript_segment_id(loaded):
    cfg, m, conn, files, docs = loaded
    for cid, doc in docs.items():
        rows = conn.execute("SELECT idx, start_s, end_s FROM segments WHERE call_id=? ORDER BY idx", (cid,)).fetchall()
        assert [r["idx"] for r in rows] == [s["id"] for s in doc["segments"]]
        assert [(r["start_s"], r["end_s"]) for r in rows] == [(s["start"], s["end"]) for s in doc["segments"]]


def test_transcripts_without_ids_fall_back_to_position(redacted_fixtures):
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, limit=1, llm=LLMClient(cfg, client=FakeClient(), backend="mock-llm"))
    analysed = next(cfg.path("analysis").glob("*.json")).name
    path = cfg.path("transcripts") / analysed
    doc = json.loads(path.read_text())
    for s in doc["segments"]:
        del s["id"]
    path.write_text(json.dumps(doc))
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    assert [r[0] for r in conn.execute("SELECT idx FROM segments ORDER BY idx")] == list(range(len(doc["segments"])))
    conn.close()


def test_calls_by_scenario(loaded):
    conn, files = loaded[2], loaded[3]
    got = {r["scenario"]: r for r in calls_by_scenario(conn)}
    for sc, ids in by_scenario(files).items():
        assert got[sc]["calls"] == len(ids) and got[sc]["call_ids"] == sorted(ids)
    assert sum(r["calls"] for r in got.values()) == 12
    counts = [r["calls"] for r in calls_by_scenario(conn)]
    assert counts == sorted(counts, reverse=True)


def test_severity_mix(loaded):
    conn, files = loaded[2], loaded[3]
    expected = defaultdict(list)
    for cid, a in files.items():
        expected[(a["scenario"], worst(a))].append(cid)
    got = {(r["scenario"], r["severity"]): r["call_ids"] for r in severity_mix(conn)}
    assert got == {k: sorted(v) for k, v in expected.items()}


def test_resolution_rate(loaded):
    conn, files = loaded[2], loaded[3]
    for r in resolution_rate(conn, ALL):
        ids = by_scenario(files)[r["scenario"]]
        resolved = sorted(c for c in ids if files[c]["resolution"]["outcome"] == "resolved_on_call")
        assert r["resolved_call_ids"] == resolved and r["rate"] == round(len(resolved) / len(ids), 3)


def test_sentiment_change(loaded):
    conn, files = loaded[2], loaded[3]
    for r in sentiment_change(conn, ALL):
        ids = [c for c in by_scenario(files)[r["scenario"]] if files[c]["sentiment"]]
        changes = [files[c]["sentiment"]["end"]["score"] - files[c]["sentiment"]["start"]["score"] for c in ids]
        assert r["call_ids"] == sorted(ids)
        assert r["avg_change"] == round(sum(changes) / len(changes), 2)


def test_hold_time(loaded):
    conn, docs = loaded[2], loaded[4]
    h = hold_time(conn, ALL)
    holds = {c: d["stats"]["hold_time_s"] for c, d in docs.items()}
    assert h["overall"]["avg_hold_time_s"] == round(sum(holds.values()) / 12, 2)
    assert h["overall"]["hold_call_ids"] == sorted(c for c, v in holds.items() if v > 0)
    assert sum(r["calls"] for r in h["by_scenario"]) == 12


def test_every_aggregate_traces_to_its_call_ids(loaded):
    conn = loaded[2]
    agg = all_aggregates(conn, ALL)
    for name in ("calls_by_scenario", "severity_mix", "resolution_rate"):
        for r in agg[name]:
            assert len(r["call_ids"]) == r["calls"]
    for r in agg["sentiment_change"]:
        assert len(r["call_ids"]) == r["n"]
        assert len(r["call_ids"]) + len(r["excluded_call_ids"]) == r["calls"]
    s = agg["summary"]
    assert len(s["calls_analysed"]["call_ids"]) == 12
    # every listed id exists and drill-down returns the same calls as the bar
    for r in agg["severity_mix"]:
        rows = drill_down(conn, Filters(scenario=r["scenario"]), severity=r["severity"])
        assert [x["call_id"] for x in rows] == r["call_ids"]


def test_problem_counts_match_the_analysis_files(loaded):
    cfg, m, conn, files, docs = loaded
    # the mock reports one problem per call: give three calls a second problem of another severity,
    # so a call can sit in two severity groups and n_problems differs from n_calls
    for cid in sorted(files)[:3]:
        a = files[cid]
        extra = json.loads(json.dumps(a["problems"][0]))
        extra["severity"] = "Low" if a["problems"][0]["severity"] != "Low" else "Critical"
        a["problems"].append(extra)
        (cfg.path("analysis") / f"{cid}.json").write_text(json.dumps(a))
    load_db(cfg, m)
    conn.close()
    conn = connect(cfg.path("analytics_db"))
    pc = problem_counts(conn, ALL)
    scenario = {c: a["scenario"] for c, a in files.items()}
    assert sum(len(a["problems"]) > 1 for a in files.values()) == 3

    # computed separately, from the analysis files
    per_scenario = defaultdict(lambda: [0, set()])
    per_severity = defaultdict(lambda: [0, set()])
    for cid, a in files.items():
        for prob in a["problems"]:
            per_scenario[scenario[cid]][0] += 1
            per_scenario[scenario[cid]][1].add(cid)
            per_severity[prob["severity"]][0] += 1
            per_severity[prob["severity"]][1].add(cid)
    assert {r["scenario"]: (r["n_problems"], set(r["call_ids"])) for r in pc["by_scenario"]} == \
        {k: (v[0], v[1]) for k, v in per_scenario.items()}
    assert {r["severity"]: (r["n_problems"], set(r["call_ids"])) for r in pc["by_severity"]} == \
        {k: (v[0], v[1]) for k, v in per_severity.items()}
    for r in pc["by_scenario"] + pc["by_severity"] + pc["by_scenario_severity"]:
        assert r["n_problems"] >= r["n_calls"] == len(r["call_ids"]) > 0

    # the sums agree, and the call counts overlap only where they should
    total_problems = sum(len(a["problems"]) for a in files.values())
    assert conn.execute("SELECT SUM(problem_count) FROM call_analysis").fetchone()[0] == total_problems
    for part in ("by_scenario", "by_severity", "by_scenario_severity"):
        assert sum(r["n_problems"] for r in pc[part]) == pc["total"]["n_problems"] == total_problems
    with_problems = {c for c, a in files.items() if a["problems"]}
    assert pc["total"]["n_calls"] == len(with_problems) == len(pc["total"]["call_ids"])
    assert sum(r["n_calls"] for r in pc["by_scenario"]) == len(with_problems)         # a call has one scenario
    assert sum(r["n_calls"] for r in pc["by_severity"]) >= len(with_problems)         # severities can overlap

    # filters apply, and the result sits in all_aggregates next to the call-level numbers
    name = pc["by_scenario"][0]["scenario"]
    one = problem_counts(conn, Filters(scenario=name, min_group_size=1))
    assert {r["scenario"] for r in one["by_scenario"]} == {name} and one["total"]["n_problems"] == per_scenario[name][0]
    assert all_aggregates(conn, ALL)["problem_counts"]["total"] == pc["total"]


def test_no_aggregate_counts_a_call_twice(loaded):
    cfg, m, conn, files, docs = loaded
    agg = all_aggregates(conn, ALL)
    n_calls = len(files)
    assert sum(r["calls"] for r in agg["calls_by_scenario"]) == n_calls
    assert sum(r["calls"] for r in agg["severity_mix"]) == n_calls                   # each call by its worst problem
    assert sum(r["calls"] for r in agg["resolution_rate"]) == n_calls
    assert sum(r["calls"] for r in agg["sentiment_change"]) == n_calls
    seen = [c for r in agg["calls_by_scenario"] for c in r["call_ids"]]
    assert len(seen) == len(set(seen)) == n_calls
    seen = [c for r in agg["severity_mix"] for c in r["call_ids"]]
    assert len(seen) == len(set(seen)) == n_calls
    for r in walk(agg):
        count = r.get("calls", r.get("n_calls"))
        if count is not None:
            assert len(r["call_ids"]) == count == len(set(r["call_ids"])), r
    assert agg["summary"]["calls_analysed"]["n"] == n_calls


def test_calls_without_sentiment_count_in_totals_not_averages(loaded):
    cfg, m, conn, files, docs = loaded
    cid = "syn_001"
    a = files[cid]
    a["sentiment"] = None
    a["meta"]["speech"] = "no_customer_speech"
    (cfg.path("analysis") / f"{cid}.json").write_text(json.dumps(a))
    conn.close()
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    s = summary(conn)
    assert s["calls_analysed"]["value"] == 12
    assert cid in s["avg_sentiment_change"]["excluded_call_ids"] and cid not in s["avg_sentiment_change"]["call_ids"]
    row = conn.execute("SELECT speech, sentiment_change FROM call_analysis WHERE call_id=?", (cid,)).fetchone()
    assert tuple(row) == ("no_customer_speech", None)
    conn.close()


def test_reload_is_idempotent_and_prunes(loaded):
    cfg, m, conn, files, docs = loaded
    before = json.dumps(all_aggregates(conn), sort_keys=True)
    conn.close()
    assert load_db(cfg, m).loaded == 12
    conn = connect(cfg.path("analytics_db"))
    assert json.dumps(all_aggregates(conn), sort_keys=True) == before
    assert conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0] == sum(len(d["segments"]) for d in docs.values())
    conn.close()
    (cfg.path("analysis") / "syn_012.json").unlink()
    assert load_db(cfg, m).removed == 1
    conn = connect(cfg.path("analytics_db"))
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 11
    assert conn.execute("SELECT COUNT(*) FROM evidence WHERE call_id='syn_012'").fetchone()[0] == 0
    conn.close()


def test_origin_filter(loaded):
    cfg, m, conn, files, docs = loaded
    conn.execute("UPDATE calls SET origin='synthetic_audio' WHERE call_id IN ('syn_001', 'syn_002')")
    conn.commit()
    only = lambda *o: Filters(origins=o)  # noqa: E731
    s = summary(conn, only("synthetic_audio"))
    assert s["calls_analysed"]["call_ids"] == ["syn_001", "syn_002"]
    assert summary(conn, only("real"))["calls_analysed"]["value"] == 0
    assert summary(conn, only("synthetic_text", "synthetic_audio"))["calls_analysed"]["value"] == 12
    assert sum(r["calls"] for r in calls_by_scenario(conn, only("synthetic_text"))) == 10
    with pytest.raises(ValueError, match="unknown origin"):
        only("fake")


def test_skips_unredacted_and_missing_transcripts(loaded):
    cfg, m, conn, files, docs = loaded
    t = cfg.path("transcripts") / "syn_003.json"
    d = json.loads(t.read_text())
    d["processing"]["redaction"] = None
    t.write_text(json.dumps(d))
    (cfg.path("transcripts") / "syn_004.json").unlink()
    s = load_db(cfg, m)
    assert s.loaded == 10 and s.removed == 2 and len(s.skipped) == 2


def test_cli(loaded, capsys):
    from call_analytics.__main__ import main
    cfg = loaded[0]
    import yaml
    path = cfg.path("data_dir").parent / "test_config.yaml"
    path.write_text(yaml.safe_dump(cfg.data))
    assert main(["aggregates", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Calls analysed: 12" in out and "| Scenario | Calls |" in out
    assert main(["aggregates", "--config", str(path), "--json", "--origin", "synthetic_text"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["summary"]["calls_analysed"]["value"] == 12
    assert main(["aggregates", "--config", str(path), "--scenario", "Other"]) == 0
    assert "calls" in capsys.readouterr().out


# ---- small groups -----------------------------------------------------------------
def walk(value):
    """Every result row (dict with a list of call ids) in an aggregates result."""
    if isinstance(value, dict):
        if "call_ids" in value:
            yield value
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)


RATIOS = ("rate", "avg_start", "avg_end", "avg_change", "avg_hold_time_s")


def test_small_groups_give_counts_only_and_every_ratio_has_n(loaded):
    conn = loaded[2]
    agg = all_aggregates(conn)                              # default threshold 5
    assert agg["min_group_size"] == 5
    rows = agg["resolution_rate"] + agg["sentiment_change"] + agg["hold_time"]["by_scenario"]
    assert any(r["n"] < 5 for r in rows)                    # the fixtures have small scenarios
    for r in rows:
        assert "n" in r and r["small_group"] == (r["n"] < 5)
        for key in RATIOS:
            if key in r:
                assert (r[key] is None) == (r["n"] < 5), (r, key)
        assert r["call_ids"] is not None
    for name, card in agg["summary"].items():
        if name.startswith(("share_", "avg_")):
            assert "n" in card and (card["value"] is None) == (card["n"] < 5)


def test_threshold_is_configurable(loaded):
    conn = loaded[2]
    assert all(r["rate"] is not None for r in resolution_rate(conn, ALL))
    none = resolution_rate(conn, Filters(min_group_size=100))
    assert all(r["rate"] is None and r["resolved"] is not None for r in none)
    s = summary(conn, Filters(min_group_size=100))
    assert s["share_critical"]["value"] is None and s["share_critical"]["count"] >= 0
    assert load_config().get("aggregates.min_group_size") == 5


# ---- resolution definition ----------------------------------------------------------
def test_resolution_rate_follows_the_definition(loaded):
    cfg, m, conn, files, docs = loaded
    a = files["syn_001"]
    a["meta"]["speech"] = "no_customer_speech"
    a["sentiment"] = None
    a["resolution"]["outcome"] = "resolved_on_call"
    (cfg.path("analysis") / "syn_001.json").write_text(json.dumps(a))
    conn.close()
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    card = summary(conn, ALL)["share_resolved_on_call"]
    assert card["n"] == 11 and "syn_001" in card["excluded_call_ids"] and "syn_001" not in card["call_ids"]
    expected = sorted(c for c, x in files.items() if c != "syn_001" and x["resolution"]["outcome"] == "resolved_on_call")
    assert card["call_ids"] == expected and card["value"] == round(len(expected) / 11, 3)
    by = {r["scenario"]: r for r in resolution_rate(conn, ALL)}
    r = by[a["scenario"]]
    assert "syn_001" in r["excluded_call_ids"] and r["n"] == r["calls"] - 1
    assert summary(conn, ALL)["calls_analysed"]["value"] == 12          # still counted in totals
    conn.close()
    text = resolution_definition(7)
    for words in ("resolved_on_call", "denominator", "no customer speech", "unknown roles", "Escalated",
                  "callback promised", "unresolved", "7 calls"):
        assert words in text
    assert all_aggregates(connect(cfg.path("analytics_db")))["resolution_definition"] == resolution_definition(5)


# ---- backends -----------------------------------------------------------------------
def test_backend_stored_filtered_and_reported(loaded):
    cfg, m, conn, files, docs = loaded
    assert backends_present(conn) == ["mock-llm"]
    for cid, backend, scen_backend in (("syn_001", "gpt-oss-20b", "gpt-oss-20b"), ("syn_002", "gpt-oss-20b", "mock-llm"),
                                       ("syn_003", None, None)):
        a = files[cid]
        a["meta"]["backend"], a["meta"]["scenario"]["backend"] = backend, scen_backend
        (cfg.path("analysis") / f"{cid}.json").write_text(json.dumps(a))
    conn.close()
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    assert backends_present(conn) == ["gpt-oss-20b", "gpt-oss-20b+mock-llm", "mock-llm", "unknown"]
    f = Filters(backends=("gpt-oss-20b",), min_group_size=1)
    assert summary(conn, f)["calls_analysed"]["call_ids"] == ["syn_001"]
    agg = all_aggregates(conn, f)
    assert agg["backends"] == ["gpt-oss-20b"]
    assert all(r["backends"] == ["gpt-oss-20b"] for r in walk(agg) if "backends" in r)
    assert summary(conn)["backends"] == ["gpt-oss-20b", "gpt-oss-20b+mock-llm", "mock-llm", "unknown"]
    conn.close()


def test_old_database_layout_is_rebuilt(loaded):
    cfg, m, conn, files, docs = loaded
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()
    assert load_db(cfg, m).loaded == 12
    conn = connect(cfg.path("analytics_db"))
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 12
    conn.close()


def test_call_detail(loaded):
    conn, files = loaded[2], loaded[3]
    d = call_detail(conn, "syn_002")
    assert len(d["problems"]) == len(files["syn_002"]["problems"])
    assert {e["kind"] for e in d["evidence"]} >= {"problem", "sentiment"}


def test_evidence_points_at_the_exact_segment(loaded):
    cfg, m, conn, files, docs = loaded
    from call_analytics.analyse import normalise
    rows = conn.execute("SELECT * FROM evidence").fetchall()
    assert rows and any(r["verified"] for r in rows)
    for r in rows:
        assert r["verified"] == (r["match"] in ("exact", "normalised"))
        if not r["verified"]:
            assert (r["segment_id"], r["segment_start"], r["segment_end"]) == (None, None, None)
            continue
        seg = conn.execute("SELECT * FROM segments WHERE call_id=? AND idx=?", (r["call_id"], r["segment_id"])).fetchone()
        assert seg and (seg["start_s"], seg["end_s"]) == (r["segment_start"], r["segment_end"])
        assert r["segment_end"] >= r["segment_start"]
        assert normalise(r["quote"]) in normalise(seg["text"])               # the quote really is in that segment


def test_call_detail_never_returns_an_unverified_quote(loaded):
    cfg, m, conn, files, docs = loaded
    planted = "PLANTED quote nobody said, ask for the manager"
    cid = next(c for c, a in files.items() if a["problems"])
    conn.execute("UPDATE evidence SET quote=?, match='not_found', verified=0, segment_id=NULL, segment_start=NULL, "
                 "segment_end=NULL WHERE call_id=? AND kind='problem' AND ref='0'", (planted, cid))
    conn.execute("UPDATE evidence SET match='wrong_speaker', verified=0 WHERE call_id=? AND kind='resolution_step' "
                 "AND ref='0'", (cid,))
    conn.commit()
    detail = call_detail(conn, cid)
    assert planted not in json.dumps(detail)
    bad = [e for e in detail["evidence"] if not e["verified"]]
    assert len(bad) >= 1 and all(e["quote"] is None and e["segment_id"] is None and e["segment_end"] is None for e in bad)
    good = [e for e in detail["evidence"] if e["verified"]]
    assert good and all(isinstance(e["segment_id"], int) and e["segment_end"] >= e["segment_start"] and e["quote"]
                        for e in good)


def test_old_analysis_without_segment_ids_still_loads_with_the_segment(loaded):
    cfg, m, conn, files, docs = loaded
    for p in cfg.path("analysis").glob("*.json"):
        a = json.loads(p.read_text())
        for c in a["meta"]["evidence_checks"]:
            c.pop("segment_id", None), c.pop("segment_end", None)
        p.write_text(json.dumps(a))
    load_db(cfg, m)
    conn2 = connect(cfg.path("analytics_db"))
    n = conn2.execute("SELECT COUNT(*) FROM evidence WHERE verified=1 AND segment_id IS NOT NULL "
                      "AND segment_end IS NOT NULL").fetchone()[0]
    assert n == conn2.execute("SELECT COUNT(*) FROM evidence WHERE verified=1").fetchone()[0] > 0
    conn2.close()


def test_transcription_backend_stored_filtered_and_reported(loaded):
    cfg, m, conn, files, docs = loaded
    assert all_aggregates(conn)["asr_backends"] == ["fixture"]
    for cid, asr_backend, model in (("syn_001", "mock-vibevoice", "vibevoice-asr"), ("syn_002", "vibevoice", "vibevoice-asr"),
                                    ("syn_003", None, "vibevoice-asr")):
        d = docs[cid]
        d["processing"]["asr_model"] = model
        if asr_backend:
            d["processing"]["asr_backend"] = asr_backend
        (cfg.path("transcripts") / f"{cid}.json").write_text(json.dumps(d))
    conn.close()
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    assert all_aggregates(conn)["asr_backends"] == ["fixture", "mock-vibevoice", "unknown", "vibevoice"]
    f = Filters(asr_backends=("mock-vibevoice",), min_group_size=1)
    agg = all_aggregates(conn, f)
    assert agg["summary"]["calls_analysed"]["call_ids"] == ["syn_001"] and agg["asr_backends"] == ["mock-vibevoice"]
    assert all(r["asr_backends"] == ["mock-vibevoice"] for r in walk(agg) if "asr_backends" in r)
    conn.close()


@pytest.mark.parametrize("origins,extra,warns", [
    (("synthetic_text", "synthetic_audio"), [], True),
    (("synthetic_text", "synthetic_audio"), ["--origin", "synthetic_text"], False),
    (("synthetic_text", "synthetic_audio"), ["--origin", "synthetic_text", "--origin", "synthetic_audio"], False),
    (("synthetic_text",), [], False),
])
def test_cli_warns_when_origins_are_mixed(loaded, capsys, origins, extra, warns):
    import yaml
    from call_analytics.__main__ import main
    cfg, m, conn = loaded[:3]
    if len(origins) > 1:
        conn.execute("UPDATE calls SET origin='synthetic_audio' WHERE call_id='syn_001'")
        conn.commit()
    path = cfg.path("data_dir").parent / "test_config.yaml"
    path.write_text(yaml.safe_dump(cfg.data))
    capsys.readouterr()
    assert main(["aggregates", "--config", str(path), *extra]) == 0
    assert ("origins are mixed" in capsys.readouterr().out) == warns
    assert main(["aggregates", "--config", str(path), "--json", *extra]) == 0
    out = capsys.readouterr()
    json.loads(out.out)
    assert ("origins are mixed" in out.err) == warns
