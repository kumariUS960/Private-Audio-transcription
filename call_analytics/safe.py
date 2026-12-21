"""One place that decides what an error or a log line may say.

Why: errors from the model, the gateway and the validators can quote the text they were given,
and that text is the redacted transcript. A model reply can repeat it, and a gateway 400 can echo
the whole request. Nothing like that may reach a log line, a stack trace or manifest.error.

The rule: an error is stored and logged as its type plus a short fixed message.
  * `SafeError` (and subclasses such as LLMError): its own message is kept, because the code that
    raises it builds the message from fixed words only.
  * known library errors: a fixed message from the type and the HTTP status, never the body.
  * anything else: the type and "details withheld".

How it is applied, all here:
  * `safe_error(exc)` is what `Manifest.mark_failed` stores.
  * `SafeLogFilter` sits on the "call_analytics" logger. It rewrites exception arguments of log
    calls and replaces any traceback text by frames only (no exception message).
  * `setup_logging()` quietens the libraries that log request bodies when set to debug.
  * `logged_stage` writes the one stage line, with counts and seconds and nothing else.
"""
from __future__ import annotations

import functools
import json
import logging
import re
import time
import traceback

log = logging.getLogger("call_analytics")

MAX_LEN = 240
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,40}$")


class SafeError(RuntimeError):
    """An error whose message is fixed text written in our code, safe to store and log."""


def _path(parts) -> str:
    """A schema path such as problems/0/severity; names that are not plain identifiers become ?."""
    out = [str(p) if isinstance(p, int) or _NAME.match(str(p)) else "?" for p in parts]
    return "/".join(out) or "(root)"


def safe_error(exc: BaseException) -> str:
    """Type plus a short fixed message for any exception. Never includes values."""
    name = type(exc).__name__
    if isinstance(exc, SafeError):
        return f"{name}: {str(exc)[:MAX_LEN]}"
    if isinstance(exc, json.JSONDecodeError):
        return f"{name}: reply is not valid JSON (line {exc.lineno}, column {exc.colno})"
    try:
        import jsonschema
        if isinstance(exc, jsonschema.ValidationError):
            return f"{name}: schema check failed at {_path(exc.absolute_path)} ({exc.validator})"
    except ImportError:                                   # pragma: no cover
        pass
    try:
        import openai
        if isinstance(exc, openai.APIStatusError):
            return f"{name}: gateway returned HTTP {exc.status_code}"
        if isinstance(exc, openai.APITimeoutError):
            return f"{name}: gateway timed out"
        if isinstance(exc, openai.APIConnectionError):
            return f"{name}: gateway not reachable"
        if isinstance(exc, openai.OpenAIError):
            return f"{name}: gateway call failed"
    except ImportError:                                   # pragma: no cover
        pass
    try:
        import httpx
        if isinstance(exc, httpx.HTTPStatusError):
            return f"{name}: HTTP {exc.response.status_code}"
        if isinstance(exc, httpx.TimeoutException):
            return f"{name}: request timed out"
        if isinstance(exc, httpx.HTTPError):
            return f"{name}: request failed"
    except ImportError:                                   # pragma: no cover
        pass
    return f"{name}: details withheld"


def safe_traceback(exc: BaseException) -> str:
    """The frames of a traceback, then safe_error. No exception message, no local values."""
    frames = "".join(traceback.format_tb(exc.__traceback__))
    return f"Traceback (most recent call last):\n{frames}{safe_error(exc)}"


class SafeLogFilter(logging.Filter):
    """Applied to the call_analytics logger, so every record passes through it."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(safe_error(a) if isinstance(a, BaseException) else a for a in record.args)
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = safe_traceback(record.exc_info[1])
            record.exc_info = None
        return True


def setup_logging(verbose: bool = False, stream=None) -> None:
    import sys
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING,
                        format="%(levelname)s %(message)s", stream=stream or sys.stderr)
    for noisy in ("openai", "httpx", "httpcore"):         # their debug logs include request bodies
        logging.getLogger(noisy).setLevel(logging.WARNING)


if not any(isinstance(f, SafeLogFilter) for f in log.filters):
    log.addFilter(SafeLogFilter())


# ---- one line per stage ---------------------------------------------------------------
def stage_line(stage: str, done: int, failed: int, skipped: int, seconds: float) -> str:
    return f"stage={stage} done={done} failed={failed} skipped={skipped} seconds={seconds:.1f}"


def logged_stage(stage: str):
    """Decorator: time the stage and log its counts at INFO, the same way for every stage.
    The result needs `done` (or `loaded`) and may have `failed` and `skipped` (a count or a list)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.monotonic()
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                log.error("stage=%s aborted seconds=%.1f: %s", stage, time.monotonic() - t0, e)
                raise
            skipped = getattr(result, "skipped", 0)
            log.info(stage_line(stage, getattr(result, "done", getattr(result, "loaded", 0)),
                                getattr(result, "failed", 0),
                                len(skipped) if isinstance(skipped, (list, tuple, set)) else int(skipped),
                                time.monotonic() - t0))
            return result
        return wrapper
    return deco
