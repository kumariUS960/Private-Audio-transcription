"""Plan decision 2: every call_analytics job uses one dedicated batch key with its own limits."""
import sys
from types import SimpleNamespace

import pytest
import yaml

from call_analytics.config import REPO_ROOT
from call_analytics.llm import LLMError, batch_key

pytest.importorskip("litellm")
sys.path.insert(0, str(REPO_ROOT / "gateway"))
from rate_limit import SlidingWindowLimiter, load_alias_limits  # noqa: E402

LIMITS = yaml.safe_load((REPO_ROOT / "gateway" / "key_limits.yaml").read_text())


def test_batch_key_is_listed_with_higher_limits_and_both_models():
    batch = LIMITS["call-analytics-batch"]
    assert batch["rpm"] > 30 and batch["tpm"] > 30000
    assert set(batch["models"]) == {"vibevoice-asr", "call-analytics-llm"}


def test_alias_limits_win_and_other_keys_are_unchanged():
    lim = SlidingWindowLimiter(alias_limits=load_alias_limits())
    assert lim.limits_for("call-analytics-batch", 30, 30000) == (LIMITS["call-analytics-batch"]["rpm"],
                                                                LIMITS["call-analytics-batch"]["tpm"])
    assert lim.limits_for("board-meetings", 3, None) == (3, None)       # a demo key keeps its own
    assert lim.limits_for(None, None, None) == (None, None)            # master key: defaults


def test_hook_counts_batch_key_against_its_own_limit():
    import asyncio
    lim = SlidingWindowLimiter(default_rpm=30, alias_limits={"call-analytics-batch": (40, None)})
    batch = SimpleNamespace(api_key="hash-batch", key_alias="call-analytics-batch", rpm_limit=None, tpm_limit=None)
    demo = SimpleNamespace(api_key="hash-demo", key_alias="board-meetings", rpm_limit=None, tpm_limit=None)
    run = lambda k: asyncio.run(lim.async_pre_call_hook(k, None, {}, "completion"))
    for _ in range(40):
        run(batch)
    with pytest.raises(Exception, match="40 requests per minute"):
        run(batch)
    for _ in range(30):
        run(demo)                                   # separate budget, demo default unchanged
    with pytest.raises(Exception, match="30 requests per minute"):
        run(demo)


def test_missing_alias_file_means_no_alias_limits(tmp_path):
    assert load_alias_limits(tmp_path / "none.yaml") == {}


def test_client_needs_the_batch_key(make_config, monkeypatch, caplog):
    cfg = make_config()
    for k in ("CALL_ANALYTICS_API_KEY", "TRANSCRIBE_API_KEY", "LITELLM_MASTER_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(LLMError, match="call-analytics-batch"):
        batch_key(cfg)                                  # no fallback to the master key
    monkeypatch.setenv("LITELLM_MASTER_KEY", "sk-master")
    with pytest.raises(LLMError):
        batch_key(cfg)
    monkeypatch.setenv("TRANSCRIBE_API_KEY", "sk-demo")
    monkeypatch.setenv("CALL_ANALYTICS_API_KEY", "sk-demo")
    with pytest.raises(LLMError, match="demo key"):
        batch_key(cfg)
    monkeypatch.setenv("CALL_ANALYTICS_API_KEY", "sk-master")
    assert batch_key(cfg) == "sk-master" and "master key" in caplog.text
    monkeypatch.setenv("CALL_ANALYTICS_API_KEY", "sk-batch")
    assert batch_key(cfg) == "sk-batch"
