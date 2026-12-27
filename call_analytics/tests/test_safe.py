"""Errors and logs carry no transcript or model text, whatever fails and however it fails."""
import json
import logging

import httpx
import openai
import pytest

from call_analytics import __main__ as cli
from call_analytics.analyse import run_analysis
from call_analytics.llm import LLMClient, LLMError
from call_analytics.safe import SafeError, logged_stage, safe_error

from .conftest import FakeClient

# text that is in the redacted-transcript copies the tests use (see fixtures/dialogues.yaml)
PLANTED = ["Priya Raman", "Ravi", "07700 900", "refund", "charged twice"]
SECRET = "ZEBRA-4417 Dana Whitfield 07700 900555 ACCT-12345678"


def req():
    return httpx.Request("POST", "http://gateway/v1/chat/completions")


def stored_errors(m) -> str:
    return " | ".join(r["error"] or "" for r in m.rows())


def assert_clean(text: str, extra=()):
    low = text.lower()
    for bad in [*PLANTED, SECRET, "ZEBRA", "Dana", *extra]:
        assert bad.lower() not in low, f"{bad!r} leaked: {text[:300]}"


def analyse_with(redacted_fixtures, answer, caplog, workers=1):
    cfg, m = redacted_fixtures
    caplog.set_level(logging.INFO, logger="call_analytics")
    llm = LLMClient(cfg, client=FakeClient(answer), sleep=lambda s: None)
    s = run_analysis(cfg, m, limit=3, llm=llm, workers=workers)
    return cfg, m, s


# ---- every failure path -----------------------------------------------------------------
def test_malformed_reply_is_not_stored_or_logged(redacted_fixtures, caplog):
    cfg, m, s = analyse_with(redacted_fixtures, lambda body: f"{SECRET} {body['messages'][-1]['content'][:400]}", caplog)
    assert s.failed == 3
    err = stored_errors(m)
    assert "LLMError" in err and "not JSON" in err
    assert_clean(err + caplog.text)


def test_schema_failure_is_not_stored_or_logged(redacted_fixtures, caplog):
    reply = json.dumps({SECRET: SECRET, "call_reason": SECRET, "problems": [{"description": SECRET}]})
    cfg, m, s = analyse_with(redacted_fixtures, lambda body: reply, caplog)
    assert s.failed == 3
    err = stored_errors(m)
    assert "LLMError" in err and "schema check failed" in err
    assert_clean(err + caplog.text)


def test_gateway_400_that_echoes_the_prompt(redacted_fixtures, caplog):
    def echo(body):
        text = json.dumps(body["messages"])
        assert "Priya" in text or "Ravi" in text or "refund" in text            # the echo does hold transcript text
        return openai.BadRequestError("Error code: 400 - " + text, response=httpx.Response(400, request=req()),
                                      body={"error": {"message": text}})
    cfg, m, s = analyse_with(redacted_fixtures, echo, caplog)
    assert s.failed == 3
    err = stored_errors(m)
    assert "BadRequestError: gateway returned HTTP 400" in err
    assert_clean(err + caplog.text)


def test_gateway_timeout_and_connection_errors(redacted_fixtures, caplog):
    cfg, m, s = analyse_with(redacted_fixtures, lambda body: openai.APITimeoutError(request=req()), caplog)
    assert s.failed == 3 and "APITimeoutError: gateway timed out" in stored_errors(m)
    assert_clean(stored_errors(m) + caplog.text)
    assert safe_error(httpx.ReadTimeout(SECRET)) == "ReadTimeout: request timed out"
    assert safe_error(openai.APIConnectionError(message=SECRET, request=req())) == \
        "APIConnectionError: gateway not reachable"


def test_evidence_mismatch_keeps_the_text_out_of_logs_and_errors(redacted_fixtures, caplog):
    good = {"call_reason": "The customer asked about a bill and the agent explained the charges in detail today",
            "problems": [{"description": "bill", "severity": "Medium",
                          "evidence": {"quote": SECRET, "start": 3.0}}],
            "resolution": {"outcome": "resolved_on_call", "confirmed_with_customer": True, "steps": [
                {"action": "explained", "evidence": {"quote": SECRET + " again", "start": 5.0}}]},
            "agent_behaviours": {}, "sentiment": {k: {"score": 0, "evidence": SECRET} for k in ("start", "middle", "end")}}
    cfg, m, s = analyse_with(redacted_fixtures, lambda body: json.dumps(good) if "call_scenario" not in json.dumps(
        body.get("response_format", {})) else json.dumps({"scenario": "Other"}), caplog)
    flags = [f for p in cfg.path("analysis").glob("*.json") for f in json.loads(p.read_text())["meta"]["flags"]]
    stored = stored_errors(m) + " ".join(flags)
    assert_clean(stored + caplog.text)


# ---- the central rules ------------------------------------------------------------------
def test_unknown_exceptions_are_withheld_and_safe_ones_kept():
    assert safe_error(ValueError(SECRET)) == "ValueError: details withheld"
    assert safe_error(KeyError(SECRET)) == "KeyError: details withheld"
    assert safe_error(SafeError("fixed words")) == "SafeError: fixed words"
    assert safe_error(json.JSONDecodeError(SECRET, SECRET, 0)).startswith("JSONDecodeError: reply is not valid JSON")
    assert SECRET not in safe_error(json.JSONDecodeError(SECRET, SECRET, 0))


def test_log_filter_rewrites_exception_arguments_and_tracebacks(caplog):
    log = logging.getLogger("call_analytics")
    caplog.set_level(logging.INFO, logger="call_analytics")
    try:
        raise ValueError(SECRET)
    except ValueError as e:
        log.error("failed: %s", e)
        log.error("with trace: %s", "x", exc_info=True)
        log.exception("and again")
    assert "ValueError: details withheld" in caplog.text and "Traceback" in caplog.text
    assert_clean(caplog.text)


@pytest.mark.parametrize("verbose", [False, True])
def test_stack_trace_at_verbose_has_no_values(monkeypatch, capsys, caplog, verbose):
    def boom(args, cfg):
        raise ValueError(SECRET)
    monkeypatch.setattr(cli, "cmd_status", boom)
    caplog.set_level(logging.INFO, logger="call_analytics")
    code = cli.main(["status"] + (["-v"] if verbose else []))
    out = capsys.readouterr()
    assert code == 1 and "ValueError: details withheld" in out.err
    assert_clean(out.err + out.out + caplog.text)
    if verbose:
        assert "Traceback" in caplog.text                    # frames only: useful, without values


def test_mark_failed_reduces_exceptions_but_keeps_our_own_text(redacted_fixtures):
    cfg, m = redacted_fixtures
    fid = list(m.rows())[0]["file_id"]
    m.mark_failed(fid, "analyse", ValueError(SECRET))
    assert m.get(fid)["error"] == "ValueError: details withheld"
    m.mark_failed(fid, "analyse", SafeError("transcript is not redacted"))
    assert m.get(fid)["error"] == "SafeError: transcript is not redacted" and m.get(fid)["attempts"] == 2


# ---- one log line per stage ---------------------------------------------------------------
def test_every_stage_logs_one_line_with_counts_and_seconds(redacted_fixtures, caplog):
    cfg, m = redacted_fixtures
    caplog.set_level(logging.INFO, logger="call_analytics")
    run_analysis(cfg, m, limit=2, llm=LLMClient(cfg, client=FakeClient()), workers=1)
    from call_analytics.db import load_db
    from call_analytics.redact import run_redaction
    from call_analytics.transcribe_calls import run_transcription
    run_redaction(cfg, m)
    run_transcription(cfg, m, asr=lambda *a, **k: [])
    load_db(cfg, m)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("stage=")]
    names = [l.split()[0] for l in lines]
    assert sorted(names) == ["stage=analyse", "stage=load-db", "stage=redact", "stage=transcribe"]
    for l in lines:
        keys = [part.split("=")[0] for part in l.split()]
        assert keys == ["stage", "done", "failed", "skipped", "seconds"], l
    assert dict(p.split("=") for p in next(l for l in lines if "analyse" in l).split())["done"] == "2"
    assert_clean(" ".join(lines))


def test_stage_line_for_an_aborted_stage_has_no_message_text(caplog):
    caplog.set_level(logging.INFO, logger="call_analytics")

    @logged_stage("demo")
    def stage():
        raise ValueError(SECRET)
    with pytest.raises(ValueError):
        stage()
    assert "stage=demo aborted" in caplog.text and "details withheld" in caplog.text
    assert_clean(caplog.text)


# ---- failed recordings: status, load-db, dashboard ----------------------------------------
def fail_some(redacted_fixtures):
    """Three recordings failed: two in analyse (one after a retry), one in transcribe."""
    cfg, m = redacted_fixtures
    ids = [r["file_id"] for r in m.rows()]
    m.mark_failed(ids[0], "analyse", ValueError(SECRET))
    m.mark_failed(ids[0], "analyse", openai.BadRequestError("Error code: 400 - " + SECRET, response=httpx.Response(
        400, request=req()), body=None))                                     # a retry: attempts 2
    m.mark_failed(ids[1], "analyse", SafeError("x" * 400))
    m.mark_failed(ids[2], "transcribe", httpx.ReadTimeout(SECRET))
    return cfg, m, ids


def test_status_lists_failed_recordings_with_stage_attempts_and_a_short_safe_error(redacted_fixtures, capsys):
    cfg, m, ids = fail_some(redacted_fixtures)
    m.close()
    assert cli.cmd_status(None, cfg) == 0
    out = capsys.readouterr().out
    assert "failed in analyse: 2" in out and "failed in transcribe: 1" in out
    assert "total        12" in out                                        # failed recordings are in the total
    line = next(l for l in out.splitlines() if ids[0] in l)
    assert "analyse" in line and "attempts=2" in line and "BadRequestError: gateway returned HTTP 400" in line
    assert max(len(l) for l in out.splitlines() if l.startswith("    call_") or l.startswith("    syn_")) < 190
    assert "..." in next(l for l in out.splitlines() if ids[1] in l)       # long errors are cut
    assert_clean(out)


def conn_count(cfg) -> int:
    from call_analytics.db import connect
    conn = connect(cfg.path("analytics_db"))
    try:
        return conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    finally:
        conn.close()


def test_load_db_reports_failures_and_stores_them(redacted_fixtures):
    from call_analytics.aggregates import failed_recordings
    from call_analytics.db import connect, load_db
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient(), backend="mock-llm"))
    cfg, m, ids = fail_some(redacted_fixtures)            # three fail later (e.g. a re-analysis)
    s = load_db(cfg, m)
    assert s.loaded == 9 and s.failed == 3 and s.failed_by_stage == {"analyse": 2, "transcribe": 1}
    assert "3 recordings failed and not included (analyse 2, transcribe 1)" in s.line()
    conn = connect(cfg.path("analytics_db"))
    assert failed_recordings(conn) == {"total": 3, "by_stage": {"analyse": 2, "transcribe": 1}}
    conn.close()
    assert load_db(cfg).failed == 0 and conn_count(cfg) == 12             # without a manifest: nothing failed, all loaded


def test_dashboard_says_how_many_failed(redacted_fixtures, monkeypatch, tmp_path):
    from call_analytics.db import load_db
    from streamlit.testing.v1 import AppTest
    import yaml
    from call_analytics.config import REPO_ROOT
    cfg, m = redacted_fixtures
    run_analysis(cfg, m, llm=LLMClient(cfg, client=FakeClient(), backend="mock-llm"))
    fail_some(redacted_fixtures)
    load_db(cfg, m)

    def text(presentation):
        cfg.data["dashboard"] = {"presentation_mode": presentation}
        path = tmp_path / f"cfg_{presentation}.yaml"
        path.write_text(yaml.safe_dump(cfg.data))
        monkeypatch.setenv("CALL_ANALYTICS_CONFIG", str(path))
        at = AppTest.from_file(str(REPO_ROOT / "app" / "dashboard" / "dashboard.py"), default_timeout=60)
        at.query_params["page"] = "dashboard"
        at.run()
        assert not at.exception
        return "\n".join(str(e.value) for kind in (at.markdown, at.caption) for e in kind)
    pres, normal = text(True), text(False)
    assert "**Failed recordings:** 3 (analyse 2, transcribe 1); they are not in these numbers" in pres
    assert "Failed recordings: 3 (analyse 2, transcribe 1)" in normal
    assert_clean(pres + normal)
