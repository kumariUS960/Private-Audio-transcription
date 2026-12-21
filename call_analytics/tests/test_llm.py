"""Structured output, validation and the retry ladder."""
import httpx
import pytest
from openai import RateLimitError

from call_analytics.llm import LLMClient, LLMError, parse_json

from .conftest import FakeClient

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["n"],
          "properties": {"n": {"type": "integer"}}}


def client_with(make_config, answers, sleeps=None):
    answers = list(answers)
    fake = FakeClient(lambda body: answers.pop(0))
    llm = LLMClient(make_config(), client=fake, sleep=(sleeps.append if sleeps is not None else lambda s: None))
    return llm, fake


def temps(fake):
    return [r["temperature"] for r in fake.requests]


def test_first_answer_good(make_config):
    llm, fake = client_with(make_config, ['{"n": 1}'])
    res = llm.complete_json([{"role": "user", "content": "x"}], SCHEMA, "t")
    assert (res.data, res.attempts, res.temperature, res.errors) == ({"n": 1}, 1, 0.0, [])
    rf = fake.requests[0]["response_format"]
    assert rf["type"] == "json_schema" and rf["json_schema"]["schema"] == SCHEMA and rf["json_schema"]["strict"]
    assert fake.requests[0]["model"] == "call-analytics-llm"


def test_retry_ladder_raises_temperature(make_config):
    llm, fake = client_with(make_config, ["not json", '{"n": "two"}', '{"n": 3, "x": 1}', '```json\n{"n": 4}\n```'])
    res = llm.complete_json([], SCHEMA, "t")
    assert res.data == {"n": 4} and res.attempts == 4
    assert temps(fake) == [0.0, 0.1, 0.2, 0.3]
    assert len(res.errors) == 3 and "not JSON" in res.errors[0] and "at n (type)" in res.errors[1]


def test_fails_after_five_attempts(make_config):
    llm, fake = client_with(make_config, ["bad"] * 9)
    with pytest.raises(LLMError, match="after 5 attempts"):
        llm.complete_json([], SCHEMA, "t")
    assert temps(fake) == [0.0, 0.1, 0.2, 0.3, 0.4]


def test_check_hook_triggers_retry(make_config):
    llm, fake = client_with(make_config, ['{"n": 1}', '{"n": 2}'])
    res = llm.complete_json([], SCHEMA, "t", check=lambda d: [] if d["n"] == 2 else ["n must be 2"])
    assert res.attempts == 2 and "n must be 2" in res.errors[0]


def rate_limited(retry_after="7"):
    resp = httpx.Response(429, headers={"retry-after": retry_after},
                          request=httpx.Request("POST", "http://gateway/v1/chat/completions"))
    return RateLimitError("Rate limit reached", response=resp, body=None)


def test_rate_limit_waits_do_not_use_attempts(make_config):
    sleeps = []
    llm, fake = client_with(make_config, [rate_limited(), rate_limited("3"), "bad", '{"n": 1}'], sleeps)
    res = llm.complete_json([], SCHEMA, "t")
    assert sleeps == [7.0, 3.0]
    assert (res.attempts, res.rate_waits) == (2, 2)
    assert temps(fake) == [0.0, 0.0, 0.0, 0.1]          # waiting does not raise the temperature


def test_too_many_rate_limits_give_up(make_config):
    llm, _ = client_with(make_config, [rate_limited()] * 20)
    with pytest.raises(LLMError, match="rate limited"):
        llm.complete_json([], SCHEMA, "t")


def test_parse_json():
    assert parse_json(' {"a": 1} ') == {"a": 1}
    assert parse_json('```\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json("[1, 2]")


def test_empty_gateway_reply_is_a_failed_attempt(make_config):
    from types import SimpleNamespace
    replies = iter([None, SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"n": 1}'))])])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **b: next(replies))))
    res = LLMClient(make_config(), client=client).complete_json([], SCHEMA, "t")
    assert res.attempts == 2 and "empty reply" in res.errors[0]


def test_backend_comes_from_the_gateway(make_config):
    import httpx
    from call_analytics.llm import gateway_backend
    cfg = make_config()

    def client(status=200, data=None):
        def handler(request):
            assert request.url.path == "/model/info" and request.headers["authorization"] == "Bearer k"
            return httpx.Response(status, json={"data": data or []})
        return httpx.Client(transport=httpx.MockTransport(handler))

    rows = [{"model_name": "call-analytics-llm", "litellm_params": {"model": "openai/mock-llm"}},
            {"model_name": "vibevoice-asr", "litellm_params": {"model": "openai/vibevoice"}}]
    assert gateway_backend(cfg, "k", client(data=rows)) == "mock-llm"
    assert gateway_backend(cfg, "k", client(status=401)) == "unknown"
    assert gateway_backend(cfg, "k", client(data=[])) == "unknown"
    assert LLMClient(cfg, client=object()).backend == "unknown"          # never guessed
