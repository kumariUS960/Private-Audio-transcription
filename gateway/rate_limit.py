"""Per-key rate limiting for the LiteLLM gateway: requests and tokens per minute.

Why our own: LiteLLM 1.77's built-in limiter did not hold the limit in our tests
(2026-12-02, docs/runbook.md). With a 3 RPM key and 5 rapid requests it let 2 to 5
through depending on the run, with or without Redis. This hook is exact for one
gateway process, which is how the PoC runs.

How it works
  * 60-second sliding window per virtual key.
  * Limits, first match wins: the key's alias in gateway/key_limits.yaml (the call
    analytics batch key), then the key's own `rpm_limit` / `tpm_limit` (set by
    gateway/create_key.py), then the case-study defaults RATE_LIMIT_RPM=30,
    RATE_LIMIT_TPM=30000 (env vars). The master key has no alias and gets the defaults.
    KEY_LIMITS_FILE points at another alias file; a missing file means no alias limits.
  * Requests are counted when they start; tokens are counted when a call finishes
    (from the usage LiteLLM reports). A request is refused while the last minute's
    tokens are already at the limit.
  * Refusals are HTTP 429 with a Retry-After header.

Enabled in litellm_config.yaml:  litellm_settings: callbacks: rate_limit.limiter
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger

WINDOW = 60.0
KEY_LIMITS_FILE = Path(os.getenv("KEY_LIMITS_FILE", Path(__file__).with_name("key_limits.yaml")))


def load_alias_limits(path: Path = KEY_LIMITS_FILE) -> dict[str, tuple[int | None, int | None]]:
    """{alias: (rpm, tpm)} from gateway/key_limits.yaml; empty if the file is missing."""
    if not Path(path).exists():
        return {}
    import yaml
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return {alias: (v.get("rpm"), v.get("tpm")) for alias, v in data.items()}


class SlidingWindowLimiter(CustomLogger):
    def __init__(self, default_rpm: int | None = None, default_tpm: int | None = None,
                 clock=time.monotonic, alias_limits: dict | None = None) -> None:
        super().__init__()
        self.alias_limits = load_alias_limits() if alias_limits is None else alias_limits
        self.default_rpm = default_rpm or int(os.getenv("RATE_LIMIT_RPM", "30"))
        self.default_tpm = default_tpm or int(os.getenv("RATE_LIMIT_TPM", "30000"))
        self.clock = clock
        self.requests: dict[str, deque[float]] = defaultdict(deque)
        self.tokens: dict[str, deque[tuple[float, int]]] = defaultdict(deque)

    # ---- bookkeeping -------------------------------------------------------
    def _trim(self, key: str, now: float) -> None:
        r, t = self.requests[key], self.tokens[key]
        while r and now - r[0] >= WINDOW:
            r.popleft()
        while t and now - t[0][0] >= WINDOW:
            t.popleft()

    def check(self, key: str, rpm: int | None, tpm: int | None) -> None:
        """Count one request for key, or raise 429 if it would go over a limit."""
        rpm, tpm = rpm or self.default_rpm, tpm or self.default_tpm
        now = self.clock()
        self._trim(key, now)
        r, t = self.requests[key], self.tokens[key]
        if len(r) >= rpm:
            self._refuse(f"{rpm} requests per minute", r[0] + WINDOW - now)
        used = sum(n for _, n in t)
        if used >= tpm:
            self._refuse(f"{tpm} tokens per minute ({used} used)", t[0][0] + WINDOW - now)
        r.append(now)

    def limits_for(self, alias: str | None, rpm: int | None, tpm: int | None) -> tuple[int | None, int | None]:
        """The alias file wins over the key's own limits; None falls back to the defaults."""
        a_rpm, a_tpm = self.alias_limits.get(alias or "", (None, None))
        return a_rpm or rpm, a_tpm or tpm

    def add_tokens(self, key: str, n: int) -> None:
        if n > 0:
            self.tokens[key].append((self.clock(), n))

    @staticmethod
    def _refuse(what: str, retry_after: float) -> None:
        wait = max(1, int(retry_after + 0.999))
        raise HTTPException(status_code=429, headers={"Retry-After": str(wait)},
                            detail=f"Rate limit reached: {what} for this key. Retry in {wait} s.")

    # ---- LiteLLM hooks -----------------------------------------------------
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        key = user_api_key_dict.api_key or "anonymous"
        rpm, tpm = self.limits_for(getattr(user_api_key_dict, "key_alias", None),
                                   user_api_key_dict.rpm_limit, user_api_key_dict.tpm_limit)
        self.check(key, rpm, tpm)
        return data

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        meta = (kwargs.get("litellm_params") or {}).get("metadata") or {}
        key = meta.get("user_api_key_hash") or meta.get("user_api_key") or "anonymous"
        slo = kwargs.get("standard_logging_object") or {}
        n = slo.get("total_tokens")
        if n is None:
            usage = getattr(response_obj, "usage", None)
            n = getattr(usage, "total_tokens", 0) if usage else 0
        self.add_tokens(key, int(n or 0))


limiter = SlidingWindowLimiter()
