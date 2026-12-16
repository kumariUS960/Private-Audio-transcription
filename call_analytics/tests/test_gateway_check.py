import httpx
import pytest

from call_analytics.gateway_check import check_gateway


def gateway(alias="call-analytics-batch", models=("vibevoice-asr", "call-analytics-llm"), bad_status=401,
            info_status=200):
    seen = []

    def handler(request):
        seen.append(request)
        if request.url.path == "/key/info":
            return httpx.Response(info_status, json={"key": "x", "info": {"key_alias": alias, "models": list(models),
                                                                           "rpm_limit": 300, "tpm_limit": 2000000}})
        return httpx.Response(bad_status, json={"error": "invalid key"})
    return httpx.Client(transport=httpx.MockTransport(handler)), seen


@pytest.fixture
def cfg(make_config, monkeypatch):
    monkeypatch.setenv("CALL_ANALYTICS_API_KEY", "sk-batch")
    monkeypatch.delenv("TRANSCRIBE_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_MASTER_KEY", raising=False)
    return make_config()


def test_all_pass(cfg):
    client, seen = gateway()
    r = check_gateway(cfg, client)
    assert r.ok and all(l.startswith(("PASS", "  ")) for l in r.lines)
    assert seen[0].headers["authorization"] == "Bearer sk-batch" and seen[0].url.path == "/key/info"
    assert seen[1].headers["authorization"].startswith("Bearer sk-invalid-") and seen[1].url.path == "/v1/chat/completions"


def test_demo_key_alias_fails(cfg):
    r = check_gateway(cfg, gateway(alias="local-demo")[0])
    assert not r.ok and any("FAIL" in l and "local-demo" in l for l in r.lines)


def test_missing_model_fails(cfg):
    r = check_gateway(cfg, gateway(models=("vibevoice-asr",))[0])
    assert not r.ok and any("missing: call-analytics-llm" in l for l in r.lines)


def test_gateway_accepting_an_invalid_key_fails(cfg):
    r = check_gateway(cfg, gateway(bad_status=200)[0])
    assert not r.ok and any(l.startswith("FAIL  invalid key refused") for l in r.lines)


def test_unreachable(cfg):
    def boom(request):
        raise httpx.ConnectError("refused")
    r = check_gateway(cfg, httpx.Client(transport=httpx.MockTransport(boom)))
    assert not r.ok and "not reachable" in r.lines[0]
