"""Text model calls through the LiteLLM gateway, with structured output and retries.

Every request asks for JSON matching a schema (`response_format` json_schema, which vLLM
enforces with guided decoding). Each answer is parsed and validated; a bad answer is retried
up to llm.max_attempts times in all, raising the temperature by llm.temperature_step each
time (0.0, 0.1, 0.2, ...). After that the call fails and the stage marks it failed.

HTTP 429 from the gateway's rate limiter is not a bad answer: the client waits for
Retry-After and tries again without using up an attempt (at most llm.max_rate_waits waits).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from dotenv import load_dotenv
from jsonschema import Draft202012Validator

from .config import Config
from .safe import SafeError, safe_error

log = logging.getLogger("call_analytics")


class LLMError(SafeError):
    """The model did not give a valid answer within the allowed attempts. The message is fixed
    words only: never any text from the reply or the request (see safe.py)."""


@dataclass
class LLMResult:
    data: dict
    attempts: int
    temperature: float
    errors: list[str] = field(default_factory=list)     # problems with earlier attempts
    rate_waits: int = 0


def parse_json(text: str) -> dict:
    """The JSON object in a reply; tolerates a ```json fence around it."""
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _retry_after(err: Exception, default: float = 5.0) -> float:
    resp = getattr(err, "response", None)
    try:
        return float(resp.headers.get("retry-after", default)) if resp is not None else default
    except (TypeError, ValueError):
        return default


def batch_key(cfg: Config) -> str:
    """The dedicated batch key (plan decision 2). No fallback: a demo key would share the demo's
    limits, so it is refused; the master key works but only with a warning (local runs)."""
    load_dotenv()                      # .env (git-ignored) holds the key on a dev machine
    key_env = cfg.get("gateway.api_key_env", "CALL_ANALYTICS_API_KEY")
    key = os.getenv(key_env)
    if not key:
        raise LLMError(f"Set {key_env} to the batch key: python gateway/create_key.py --alias "
                       "call-analytics-batch (needs the gateway database, see README)")
    if key == os.getenv("TRANSCRIBE_API_KEY"):
        raise LLMError(f"{key_env} is the demo key (TRANSCRIBE_API_KEY). Use the call-analytics-batch key.")
    if key == os.getenv("LITELLM_MASTER_KEY"):
        log.warning("%s is the gateway master key: it shares the default limits. Fine for a local "
                    "test; use the call-analytics-batch key for real batches.", key_env)
    return key


def chat_key(cfg: Config) -> str:
    """The chat key (alias call-analytics-chat), from its own env var and nowhere else. It is never the
    batch key, the demo key or the master key, and there is no fallback: a missing key is an error.
    A person using the chat can then not run up the batch budget, and the master key is never used here."""
    load_dotenv()
    key_env = cfg.get("gateway.chat_api_key_env", "CALL_ANALYTICS_CHAT_API_KEY")
    key = os.getenv(key_env)
    if not key:
        raise LLMError(f"Set {key_env} to the chat key: python gateway/create_key.py --alias call-analytics-chat "
                       "(needs the gateway database, see README)")
    for env, what in (("TRANSCRIBE_API_KEY", "the demo key"), ("LITELLM_MASTER_KEY", "the gateway master key"),
                      (cfg.get("gateway.api_key_env", "CALL_ANALYTICS_API_KEY"), "the batch key")):
        if env and key == os.getenv(env):
            raise LLMError(f"{key_env} is {what} ({env}). Use the call-analytics-chat key.")
    return key


def gateway_backend(cfg: Config, key: str, http=None, alias: str | None = None) -> str:
    """The model behind a gateway alias (default llm.model), as the gateway reports it
    (GET /model/info): the entry's model_info.backend label if it has one (the mock ASR does),
    else the model name, e.g. "mock-llm". "unknown" if it cannot be read; never guessed from
    config."""
    import httpx
    base = cfg.require("gateway.base_url").rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    alias = alias or cfg.require("llm.model")
    try:
        resp = (http or httpx).get(f"{root}/model/info", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        resp.raise_for_status()
        names = sorted({(m.get("model_info") or {}).get("backend") or m["litellm_params"]["model"].split("/", 1)[-1]
                        for m in resp.json()["data"] if m["model_name"] == alias})
    except (httpx.HTTPError, KeyError, ValueError) as e:
        log.warning("Could not ask the gateway which model is behind %s: %s", alias, e)
        return "unknown"
    return "+".join(names) or "unknown"


class LLMClient:
    def __init__(self, cfg: Config, client=None, sleep: Callable[[float], None] = time.sleep,
                 backend: str | None = None, model: str | None = None,
                 key_getter: Callable[[Config], str] | None = None) -> None:
        """Defaults to the analysis model with the batch key. The chat passes model=chat.model and
        key_getter=chat_key, so it uses its own alias and its own key."""
        self.model = model or cfg.require("llm.model")
        self.max_attempts = int(cfg.get("llm.max_attempts", 5))
        self.temperature = float(cfg.get("llm.temperature", 0.0))
        self.step = float(cfg.get("llm.temperature_step", 0.1))
        self.max_tokens = int(cfg.get("llm.max_tokens", 4096))
        self.max_rate_waits = int(cfg.get("llm.max_rate_waits", 10))
        self.sleep = sleep
        self.backend = backend or "unknown"
        if client is None:
            from openai import OpenAI
            load_dotenv()
            api_key = (key_getter or batch_key)(cfg)
            self.backend = backend or gateway_backend(cfg, api_key, alias=self.model)
            client = OpenAI(base_url=cfg.require("gateway.base_url"), api_key=api_key,
                            timeout=float(cfg.get("llm.timeout_s", 300)), max_retries=0)
        self.client = client

    def complete_json(self, messages: list[dict], schema: dict, name: str,
                      check: Callable[[dict], list[str]] | None = None) -> LLMResult:
        """Ask for JSON matching schema; check(data) may add errors that also trigger a retry."""
        from openai import RateLimitError

        validator = Draft202012Validator(schema)
        errors: list[str] = []
        waits = 0
        attempt = 0
        while attempt < self.max_attempts:
            temperature = round(self.temperature + self.step * attempt, 2)
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=temperature, max_tokens=self.max_tokens,
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": name, "schema": schema, "strict": True}})
            except RateLimitError as e:
                waits += 1
                if waits > self.max_rate_waits:
                    raise LLMError(f"rate limited {waits} times in a row; giving up for now") from e
                wait = _retry_after(e)
                log.info("Gateway rate limit; waiting %.0f s", wait)
                self.sleep(wait)
                continue                                   # not counted as an attempt
            attempt += 1
            choices = getattr(resp, "choices", None)
            if not choices:                # e.g. LiteLLM passes a backend 4xx on as a 200 "null"
                errors.append(f"attempt {attempt} (temperature {temperature}): empty reply from the gateway")
                continue
            text = choices[0].message.content or ""
            try:
                data = parse_json(text)
            except ValueError as e:
                errors.append(f"attempt {attempt} (temperature {temperature}): not JSON ({safe_error(e)})")
                continue
            problems = [safe_error(err).split(": ", 1)[1]          # the path and the rule, never the value
                        for err in validator.iter_errors(data)]
            if not problems and check:
                problems = check(data)
            if problems:
                errors.append(f"attempt {attempt} (temperature {temperature}): " + "; ".join(problems[:5]))
                continue
            return LLMResult(data, attempt, temperature, errors, waits)
        raise LLMError(f"no valid answer after {self.max_attempts} attempts: " + " | ".join(errors[-3:]))
