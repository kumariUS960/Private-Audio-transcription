"""Check that call_analytics talks to the gateway with the dedicated batch key.

    python -m call_analytics check-gateway

1. Asks the gateway about the configured key (GET /key/info with that key): its alias must be
   gateway.batch_key_alias (call-analytics-batch) and it must be allowed both the ASR and the
   LLM model. A demo key or the master key fails here.
2. Sends one chat request with a deliberately invalid key; the gateway must refuse it (401).
   This shows the gateway checks keys, so requests that succeed were made with a real key.

Where to see the batch key in use after a normal run: the gateway's spend log, table
"LiteLLM_SpendLogs" in its Postgres database, one row per request with the key's hash
(join "LiteLLM_VerificationToken" on token for the alias). "startTime" is stored in UTC.
The rate limiter's counters (gateway/rate_limit.py) live in the gateway process only.
"""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field

import httpx

from .config import Config
from .llm import batch_key


@dataclass
class CheckResult:
    lines: list[str] = field(default_factory=list)
    ok: bool = True

    def add(self, passed: bool, text: str) -> None:
        self.ok &= passed
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {text}")


def check_gateway(cfg: Config, client: httpx.Client | None = None) -> CheckResult:
    base = cfg.require("gateway.base_url").rstrip("/")
    root = base[:-3] if base.endswith("/v1") else base
    alias = cfg.get("gateway.batch_key_alias", "call-analytics-batch")
    models = [cfg.require("asr.model"), cfg.require("llm.model")]
    key = batch_key(cfg)
    client = client or httpx.Client(timeout=30)
    r = CheckResult()

    try:
        resp = client.get(f"{root}/key/info", headers={"Authorization": f"Bearer {key}"})
    except httpx.HTTPError as e:
        r.add(False, f"gateway not reachable at {root}: {e}")
        return r
    if resp.status_code != 200:
        r.add(False, f"key info refused ({resp.status_code}); is the gateway running with its database?")
    else:
        info = resp.json().get("info", {})
        got_alias = info.get("key_alias")
        r.add(got_alias == alias, f"configured key is '{got_alias}' (want '{alias}')")
        allowed = info.get("models") or []
        missing = [m for m in models if allowed and m not in allowed]
        r.add(not missing, f"key may use {', '.join(models)}" + (f" (missing: {', '.join(missing)})" if missing else ""))
        r.lines.append(f"      key limits: rpm {info.get('rpm_limit')}, tpm {info.get('tpm_limit')} "
                       "(gateway/key_limits.yaml takes priority in the rate limiter)")

    bad = "sk-invalid-" + secrets.token_hex(8)
    resp = client.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {bad}"},
                       json={"model": cfg.require("llm.model"), "max_tokens": 1,
                             "messages": [{"role": "user", "content": "key check"}]})
    r.add(resp.status_code in (401, 403), f"invalid key refused by the gateway (HTTP {resp.status_code})")
    return r
