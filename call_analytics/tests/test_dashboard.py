"""M7: dashboard data loading and filters, and headless runs of the Streamlit page."""
import ast
import json
import re

import pytest
import yaml
from streamlit.testing.v1 import AppTest

from call_analytics import aggregates as ag
from call_analytics import dashboard_data as dd
from call_analytics.analyse import run_analysis
from call_analytics.config import REPO_ROOT, load_config
from call_analytics.db import NoDatabase, connect, connect_readonly, load_db
from call_analytics.llm import LLMClient

from .conftest import FakeClient

APP = str(REPO_ROOT / "app" / "dashboard" / "dashboard.py")


@pytest.fixture
def built(redacted_fixtures):
    """12 synthetic_text fixtures, two of them relabelled synthetic_audio."""
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient(), backend="mock-llm"))
    load_db(cfg, m)
    conn = connect(cfg.path("analytics_db"))
    conn.execute("UPDATE calls SET origin='synthetic_audio' WHERE call_id IN ('syn_001', 'syn_002')")
    conn.commit()
    conn.close()
    return cfg, cfg.path("analytics_db")


def run_app(cfg, monkeypatch, tmp_path, presentation=False, **dashboard):
    cfg.data["dashboard"] = {**cfg.data.get("dashboard", {}), "presentation_mode": presentation, **dashboard}
    path = tmp_path / "dashboard_config.yaml"
    path.write_text(yaml.safe_dump(cfg.data))
    monkeypatch.setenv("CALL_ANALYTICS_CONFIG", str(path))
    at = AppTest.from_file(APP, default_timeout=60)
    at.query_params["page"] = "dashboard"      # with no page the app opens the Overview
    return at.run()


def page_text(at) -> str:
    parts = [el.value for kind in (at.markdown, at.caption, at.text) for el in kind]
    return "\n".join(str(p) for p in parts)


# ---- loading and filters -------------------------------------------------------------
def test_default_origin_is_real_else_most_calls(built):
    cfg, db = built
    assert dd.origin_options(db) == (["synthetic_audio", "synthetic_text"], "synthetic_text")   # 2 vs 10
    conn = connect(db)
    conn.execute("UPDATE calls SET origin='real' WHERE call_id='syn_003'")
    conn.commit()
    conn.close()
    assert dd.origin_options(db) == (["real", "synthetic_audio", "synthetic_text"], "real")


def test_view_never_mixes_origins(built):
    cfg, db = built
    audio = dd.load_view(db, "synthetic_audio")
    text = dd.load_view(db, "synthetic_text")
    a = audio.agg["summary"]["calls_analysed"]["call_ids"]
    b = text.agg["summary"]["calls_analysed"]["call_ids"]
    assert a == ["syn_001", "syn_002"] and len(b) == 10 and not set(a) & set(b)
    for rows in (dd.calls_rows(audio), dd.severity_rows(audio), dd.resolution_rows(audio),
                 dd.sentiment_rows(audio), dd.hold_rows(audio)):
        assert {c for r in rows for c in r["call_ids"]} <= set(a)
    for bad in (None, ""):
        with pytest.raises(ValueError, match="one origin"):
            dd.load_view(db, bad)


def test_scenario_filter_and_drill(built):
    cfg, db = built
    view = dd.load_view(db, "synthetic_text")
    name = view.scenarios[0]
    one = dd.load_view(db, "synthetic_text", name)
    ids = one.agg["summary"]["calls_analysed"]["call_ids"]
    assert ids and [r["scenario"] for r in dd.calls_rows(one)] == [name]
    calls, all_ids = dd.drill(db, "synthetic_text", name)
    assert all_ids == ids and [c["call_id"] for c in calls] == ids
    assert calls[0]["problems"] and calls[0]["evidence"]
    for row in dd.severity_rows(view):
        _, got = dd.drill(db, "synthetic_text", row["scenario"], row["severity"])
        assert got == row["call_ids"]
    _, escalated = dd.drill(db, "synthetic_text", outcome="escalated")
    page, total = dd.drill(db, "synthetic_text", limit=3, offset=3)
    assert len(page) == 3 and len(total) == 10 and set(escalated) <= set(total)


def test_numbers_are_the_aggregates_numbers(built):
    """The dashboard and the CLI share one source: the view is all_aggregates, unchanged."""
    cfg, db = built
    view = dd.load_view(db, "synthetic_text", min_group_size=5)
    conn = connect_readonly(db)
    assert view.agg == ag.all_aggregates(conn, ag.Filters(origins=("synthetic_text",), min_group_size=5))
    conn.close()


def test_small_groups_show_counts_only(built):
    cfg, db = built
    small = dd.load_view(db, "synthetic_audio")                       # 2 calls
    for card in dd.cards(small):
        assert "%" not in card["value"]
    assert dd.cards(small)[2]["value"].startswith("n=") and dd.cards(small)[4]["value"].startswith("n=")
    for rows in (dd.resolution_rows(small), dd.sentiment_rows(small), dd.hold_rows(small)):
        assert all(r["value"] is None and not re.search(r"\d%|\d s\b", r["label"]) for r in rows)
        assert all(re.search(r"n=\d|\d of \d", r["label"]) for r in rows)
    big = dd.load_view(db, "synthetic_text", min_group_size=1)
    assert all(r["value"] is not None for r in dd.resolution_rows(big))
    assert "%" in dd.cards(big)[1]["value"] and "of" in dd.cards(big)[1]["note"]


def test_warning_banner_conditions(built):
    cfg, db = built
    view = dd.load_view(db, "synthetic_text")
    assert len(dd.warning_reasons(view)) == 2                            # synthetic and mock
    view.origin, view.agg["backends"] = "real", ["mock-llm"]
    view.agg["asr_backends"] = ["vibevoice"]
    assert dd.warning_reasons(view) == ["analysis model: mock-llm"]
    view.agg["backends"] = ["gpt-oss-20b"]
    assert dd.warning_reasons(view) == []
    # real analysis of a mock or unknown transcription still warns
    for asr in ("mock-vibevoice", "unknown"):
        view.agg["asr_backends"] = ["vibevoice", asr]
        assert dd.warning_reasons(view) == [f"transcription model: {asr}"]
    view.agg["asr_backends"], view.agg["backends"] = ["vibevoice"], ["unknown"]
    assert dd.warning_reasons(view) == ["analysis model: unknown"]
    view.agg["backends"] = ["gpt-oss-20b"]
    view.origin = "synthetic_audio"
    assert dd.warning_reasons(view)


def test_excluded_from_sentiment(built):
    cfg, db = built
    conn = connect(db)
    conn.execute("UPDATE call_analysis SET sentiment_change=NULL, speech='roles_unknown' WHERE call_id='syn_001'")
    conn.commit()
    conn.close()
    view = dd.load_view(db, "synthetic_audio")
    assert dd.excluded_from_sentiment(view) == [{"call_id": "syn_001", "reason": "speaker roles unknown (mono)"}]


def test_readonly_never_creates_or_changes(tmp_path):
    missing = tmp_path / "none.sqlite"
    with pytest.raises(NoDatabase):
        connect_readonly(missing)
    assert not missing.exists()
    old = tmp_path / "old.sqlite"
    connect(old).close()
    import sqlite3
    with sqlite3.connect(old) as c:
        c.execute("PRAGMA user_version = 1")
    with pytest.raises(NoDatabase, match="layout"):
        connect_readonly(old)
    connect(old).close()
    conn = connect_readonly(old)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("DELETE FROM calls")
    conn.close()


def test_charts_share_one_scenario_order(built):
    cfg, db = built
    view = dd.load_view(db, "synthetic_text")
    order = [r["scenario"] for r in dd.calls_rows(view)]
    for rows in (dd.resolution_rows(view), dd.sentiment_rows(view), dd.hold_rows(view)):
        assert [r["scenario"] for r in rows] == order


# ---- the page itself -----------------------------------------------------------------
def test_page_loads_with_synthetic_data(built, monkeypatch, tmp_path):
    cfg, db = built
    at = run_app(cfg, monkeypatch, tmp_path)
    assert not at.exception
    assert at.radio[0].value == "synthetic_text"
    text = page_text(at)
    assert dd.WARNING in text and "Each call is counted once" in text and "Resolution rate =" in text
    assert "syn_003" in text and "syn_001" not in text                   # one origin only
    assert not re.search(r"\.(wav|mp3|m4a|json)\b", text)                # no file names

    at.radio[0].set_value("synthetic_audio").run()
    assert not at.exception and "syn_001" in page_text(at) and "syn_003" not in page_text(at)
    at.radio[0].set_value("synthetic_text").run()
    name = at.sidebar.selectbox[0].options[1]
    at.sidebar.selectbox[0].set_value(name).run()
    assert not at.exception
    at.selectbox(key="drill_severity").set_value("Critical").run()
    assert not at.exception


def test_page_has_no_banner_for_real_data_and_real_model(built, monkeypatch, tmp_path):
    cfg, db = built
    conn = connect(db)
    conn.execute("UPDATE calls SET origin='real'")
    conn.execute("UPDATE call_analysis SET backend='gpt-oss-20b'")
    conn.execute("UPDATE calls SET asr_backend='vibevoice'")
    conn.commit()
    conn.close()
    at = run_app(cfg, monkeypatch, tmp_path)
    assert not at.exception and dd.WARNING not in page_text(at)


def test_page_warns_for_real_analysis_of_a_mock_transcription(built, monkeypatch, tmp_path):
    cfg, db = built
    conn = connect(db)
    conn.execute("UPDATE calls SET origin='real', asr_backend='mock-vibevoice'")
    conn.execute("UPDATE call_analysis SET backend='gpt-oss-20b'")
    conn.commit()
    conn.close()
    at = run_app(cfg, monkeypatch, tmp_path)
    text = page_text(at)
    assert not at.exception and dd.WARNING in text and "transcription model: mock-vibevoice" in text
    assert "analysis model:" not in text


# ---- nothing loaded from the internet -------------------------------------------------
def imported_files(path):
    """The file and every call_analytics module it imports, directly or not."""
    seen, todo = set(), [path]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ImportFrom):
                continue
            if node.level:                                   # from .x import y / from . import x
                names = [node.module] if node.module else [a.name for a in node.names]
            elif (node.module or "").startswith("call_analytics"):
                names = node.module.split(".")[1:] or [a.name for a in node.names]
            else:
                continue
            todo += [p for n in names if (p := REPO_ROOT / "call_analytics" / f"{n}.py").exists()]
    return seen


ASSET_URL = re.compile(r"""(?:url\(\s*['"]?|@import[^\n]*|(?:src|href)\s*=\s*['"]|['"])(?:https?:)?//(?!127\.0\.0\.1|localhost)""")


def test_dashboard_has_no_external_asset_urls():
    files = imported_files(REPO_ROOT / "app" / "dashboard" / "dashboard.py")
    names = {f.name for f in files}
    assert {"dashboard.py", "dashboard_data.py", "aggregates.py", "db.py", "config.py"} <= names
    for f in files:
        assert not ASSET_URL.search(f.read_text(encoding="utf-8")), f"external URL in {f.name}"
    css = dd.local_css((REPO_ROOT / "app" / "brand.css").read_text(encoding="utf-8"))
    assert not re.search(r"https?://|@import", css) and ".gp-stats" in css
    config = (REPO_ROOT / "app" / "dashboard" / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert not re.search(r"https?://", config)
    assert 'font = "sans-serif"' in config and "gatherUsageStats = false" in config
    # the check itself catches what it is meant to catch
    for bad in ("@import url('https://fonts.example/x.css');", '<img src="//cdn.example/a.png">',
                'x = "https://cdn.example/lib.js"'):
        assert ASSET_URL.search(bad)


def test_demo_style_is_unchanged():
    assert "fonts.googleapis.com" in (REPO_ROOT / "app" / "brand.css").read_text()


@pytest.mark.parametrize("state", ["missing", "empty"])
def test_page_loads_without_data(make_config, monkeypatch, tmp_path, state):
    cfg = make_config()
    if state == "empty":
        connect(cfg.path("analytics_db")).close()
    at = run_app(cfg, monkeypatch, tmp_path)
    assert not at.exception
    assert "load-db" in page_text(at) and not at.radio
    assert cfg.path("analytics_db").exists() == (state == "empty")       # the page never creates it


# ---- presentation mode ----------------------------------------------------------------
def present(cfg, monkeypatch, tmp_path, **dashboard):
    at = run_app(cfg, monkeypatch, tmp_path, presentation=True, **dashboard)
    assert not at.exception
    return at


def test_settings_defaults_and_config(make_config):
    assert dd.settings(load_config()) == dd.Settings(True, "synthetic_text", False)
    with pytest.raises(ValueError, match="default_origin"):
        dd.settings(make_config(**{"dashboard.default_origin": "fake"}))


def test_presentation_has_no_sidebar_banner_or_showing_line(built, monkeypatch, tmp_path):
    cfg, db = built
    at = present(cfg, monkeypatch, tmp_path)
    assert not at.radio and not at.sidebar.selectbox and not at.sidebar.markdown and not at.sidebar.caption
    body = "\n".join(str(m.value) for m in at.main.markdown if "About this data" not in str(m.value))
    assert "Showing:" not in page_text(at) and "gp-warn'" not in body and "class='gp-warn'" not in page_text(at)
    assert "no agent is named or ranked" in page_text(at)
    assert at.selectbox[0].label == "Scenario"                      # in the main area
    assert dd.small_group_rule(5) in [c.value for c in at.caption]


def test_presentation_scenario_filter_and_drill_down(built, monkeypatch, tmp_path):
    cfg, db = built
    at = present(cfg, monkeypatch, tmp_path)
    name = at.selectbox[0].options[1]
    at.selectbox[0].set_value(name).run()
    assert not at.exception
    assert at.selectbox(key="drill_severity").value == "All"


def test_presentation_origin_is_pinned(built, monkeypatch, tmp_path):
    cfg, db = built                                             # 10 synthetic_text, 2 synthetic_audio
    text = page_text(present(cfg, monkeypatch, tmp_path, default_origin="synthetic_text"))
    assert "syn_003" in text and "syn_001" not in text
    text = page_text(present(cfg, monkeypatch, tmp_path, default_origin="synthetic_audio"))
    assert "syn_001" in text and "syn_003" not in text          # even though it has fewer calls
    conn = connect(db)                                          # real data does not change the pin
    conn.execute("UPDATE calls SET origin='real' WHERE call_id='syn_004'")
    conn.commit()
    conn.close()
    text = page_text(present(cfg, monkeypatch, tmp_path, default_origin="synthetic_text"))
    assert "syn_003" in text and "syn_004" not in text
    at = present(cfg, monkeypatch, tmp_path, default_origin="synthetic_audio")
    assert "syn_004" not in page_text(at)


def test_presentation_pinned_origin_without_calls(built, monkeypatch, tmp_path):
    cfg, db = built
    at = present(cfg, monkeypatch, tmp_path, default_origin="real")
    assert "default_origin" in page_text(at) and "syn_0" not in page_text(at)


def demo_pill(at) -> bool:
    return any('<span class="gp-pill">Demo data</span>' in str(m.value) for m in at.markdown)


def test_demo_tag_hidden_by_default_and_shown_when_asked(built, monkeypatch, tmp_path):
    cfg, db = built
    assert not demo_pill(present(cfg, monkeypatch, tmp_path))
    assert demo_pill(present(cfg, monkeypatch, tmp_path, show_demo_tag=True))


def test_demo_tag_not_shown_for_real_data_and_models(built, monkeypatch, tmp_path):
    cfg, db = built
    conn = connect(db)
    conn.execute("UPDATE calls SET origin='real', asr_backend='vibevoice'")
    conn.execute("UPDATE call_analysis SET backend='gpt-oss-20b'")
    conn.commit()
    conn.close()
    at = present(cfg, monkeypatch, tmp_path, show_demo_tag=True, default_origin="real")
    assert not demo_pill(at) and dd.WARNING not in page_text(at)


def test_about_expander_holds_the_warning_and_definitions(built, monkeypatch, tmp_path):
    cfg, db = built
    at = present(cfg, monkeypatch, tmp_path)
    about = at.expander[-1]
    assert about.label == "About this data" and not about.proto.expanded
    text = "\n".join(str(m.value) for m in about.markdown)
    for words in (dd.WARNING, "Synthetic transcripts (fixtures)", "mock-llm", "Transcription backend:",
                  "Resolution rate =", "at least 5 calls"):
        assert words in text
    assert sum(dd.WARNING in str(m.value) for m in at.markdown) == 1      # only there
    assert [e.label for e in at.expander].index("Call ids behind the cards") > 0


def test_unverified_evidence_is_never_shown_as_a_quote(built, monkeypatch, tmp_path):
    cfg, db = built
    planted = "PLANTED quote nobody said"
    conn = connect(db)
    conn.execute("UPDATE evidence SET quote=?, match='not_found', verified=0, segment_id=NULL, segment_start=NULL, "
                 "segment_end=NULL WHERE call_id='syn_003' AND kind='problem' AND ref='0'", (planted,))
    conn.commit()
    conn.close()
    text = page_text(run_app(cfg, monkeypatch, tmp_path))
    assert planted not in text and "problem 1: not verified" in text
    assert re.search(r"problem \d, segment \d+, \d+ s to \d+ s: ", text)         # verified ones link the moment
