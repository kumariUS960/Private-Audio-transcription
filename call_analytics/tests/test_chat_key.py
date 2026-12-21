"""M8 prerequisite: the chat has its own alias and its own key, and neither can reach the batch side."""
import sys

import httpx
import pytest
import yaml

from call_analytics.config import REPO_ROOT
from call_analytics.gateway_check import check_chat_gateway
from call_analytics.llm import LLMClient, LLMError, chat_key

from .conftest import FakeClient

GATEWAY = yaml.safe_load((REPO_ROOT / "gateway" / "litellm_config.yaml").read_text())["model_list"]
LIMITS = yaml.safe_load((REPO_ROOT / "gateway" / "key_limits.yaml").read_text())


# ---- gateway config -------------------------------------------------------------------
def test_chat_alias_exists_separately_and_points_at_the_same_mock_for_now():
    by_name = {m["model_name"]: m for m in GATEWAY}
    chat, batch = by_name["call-analytics-chat-llm"], by_name["call-analytics-llm"]
    assert chat is not batch
    assert chat["litellm_params"]["model"] == batch["litellm_params"]["model"]
    assert chat["litellm_params"]["api_base"] == batch["litellm_params"]["api_base"]


def test_config_names_the_chat_alias_apart_from_the_analysis_alias(make_config):
    cfg = make_config()
    assert cfg.require("chat.model") == "call-analytics-chat-llm" != cfg.require("llm.model")
    assert cfg.require("chat.model") in {m["model_name"] for m in GATEWAY}


def test_chat_key_may_use_only_the_chat_alias_and_the_batch_key_is_unchanged():
    chat = LIMITS["call-analytics-chat"]
    assert chat["models"] == ["call-analytics-chat-llm"]
    assert "vibevoice-asr" not in chat["models"] and "call-analytics-llm" not in chat["models"]
    assert chat["rpm"] == 60 and chat["tpm"] == 200000
    assert set(LIMITS["call-analytics-batch"]["models"]) == {"vibevoice-asr", "call-analytics-llm"}
    text = (REPO_ROOT / "gateway" / "key_limits.yaml").read_text()
    comment = text.split("# call-analytics-chat:")[1].split("\ncall-analytics-chat:")[0]
    assert "PLACEHOLDER" in comment and "confirm" in comment                    # flagged to confirm


# ---- the key rules --------------------------------------------------------------------
@pytest.fixture
def cfg(make_config, monkeypatch):
    for name in ("CALL_ANALYTICS_CHAT_API_KEY", "CALL_ANALYTICS_API_KEY", "TRANSCRIBE_API_KEY", "LITELLM_MASTER_KEY"):
        monkeypatch.delenv(name, raising=False)
    return make_config()


def test_chat_key_is_read_from_its_own_variable(cfg, monkeypatch):
    monkeypatch.setenv("CALL_ANALYTICS_CHAT_API_KEY", "sk-chat")
    assert chat_key(cfg) == "sk-chat"


def test_no_chat_key_is_an_error_not_a_fallback(cfg, monkeypatch):
    monkeypatch.setenv("CALL_ANALYTICS_API_KEY", "sk-batch")           # the batch key is there ...
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-master")              # ... and so is the master key
    monkeypatch.setenv("TRANSCRIBE_API_KEY", "sk-demo")
    with pytest.raises(LLMError, match="Set CALL_ANALYTICS_CHAT_API_KEY"):
        chat_key(cfg)


@pytest.mark.parametrize("env,words", [("LITELLM_MASTER_KEY", "master key"), ("TRANSCRIBE_API_KEY", "demo key"),
                                       ("CALL_ANALYTICS_API_KEY", "batch key")])
def test_chat_key_refuses_master_demo_and_batch_keys(cfg, monkeypatch, env, words):
    monkeypatch.setenv(env, "sk-shared")
    monkeypatch.setenv("CALL_ANALYTICS_CHAT_API_KEY", "sk-shared")
    with pytest.raises(LLMError, match=words):
        chat_key(cfg)


def test_chat_client_uses_the_chat_alias(cfg):
    fake = FakeClient(lambda body: '{"x": 1}')
    llm = LLMClient(cfg, client=fake, model=cfg.require("chat.model"))
    llm.complete_json([], {"type": "object"}, "t")
    assert fake.requests[0]["model"] == "call-analytics-chat-llm"
    assert LLMClient(cfg, client=FakeClient()).model == "call-analytics-llm"        # the default is unchanged


# ---- check-gateway: the chat key is refused for the batch alias and for ASR ----------------
def chat_gateway(allowed=("call-analytics-chat-llm",), alias="call-analytics-chat", key_models=None):
    """A gateway that lets the key use only the models in `allowed`, like LiteLLM does."""
    def handler(request):
        if request.url.path == "/key/info":
            return httpx.Response(200, json={"info": {"key_alias": alias, "models": list(key_models or allowed)}})
        model = request.read().decode()
        ok = any(f'"{m}"' in model for m in allowed)
        return httpx.Response(200 if ok else 401, json={})
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def chat_cfg(cfg, monkeypatch):
    monkeypatch.setenv("CALL_ANALYTICS_CHAT_API_KEY", "sk-chat")
    return cfg


def test_check_passes_when_the_chat_key_reaches_only_the_chat_alias(chat_cfg):
    r = check_chat_gateway(chat_cfg, chat_gateway())
    assert r.ok, r.lines
    text = "\n".join(r.lines)
    assert "chat key refused for the batch text model call-analytics-llm" in text
    assert "chat key refused for the ASR model vibevoice-asr" in text
    assert "chat key works for call-analytics-chat-llm" in text


@pytest.mark.parametrize("allowed,fragment", [
    (("call-analytics-chat-llm", "call-analytics-llm"), "refused for the batch text model"),
    (("call-analytics-chat-llm", "vibevoice-asr"), "refused for the ASR model"),
])
def test_check_fails_when_the_chat_key_can_reach_batch_or_asr(chat_cfg, allowed, fragment):
    r = check_chat_gateway(chat_cfg, chat_gateway(allowed=allowed))
    assert not r.ok and any(l.startswith("FAIL") and fragment in l for l in r.lines), r.lines


def test_check_fails_for_the_wrong_alias_or_extra_models(chat_cfg):
    assert not check_chat_gateway(chat_cfg, chat_gateway(alias="call-analytics-batch")).ok
    r = check_chat_gateway(chat_cfg, chat_gateway(key_models=("call-analytics-chat-llm", "vibevoice-asr")))
    assert not r.ok and any("it may use: call-analytics-chat-llm, vibevoice-asr" in l for l in r.lines)
