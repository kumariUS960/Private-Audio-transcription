"""Checks for the gateway rate limiter. Run: python gateway/test_rate_limit.py (needs litellm)."""
from fastapi import HTTPException

from rate_limit import SlidingWindowLimiter

now = [1000.0]
lim = SlidingWindowLimiter(default_rpm=3, default_tpm=100, clock=lambda: now[0])


def refused(key, rpm=None, tpm=None):
    try:
        lim.check(key, rpm, tpm)
        return None
    except HTTPException as e:
        assert e.status_code == 429
        return e


# requests per minute, sliding window
for _ in range(3):
    assert refused("a") is None
e = refused("a")
assert e and e.headers["Retry-After"] == "60" and "3 requests per minute" in e.detail
assert refused("b") is None                      # other keys are separate
now[0] += 30
assert refused("a")                              # still inside the window
assert refused("a").headers["Retry-After"] == "30"
now[0] += 30.01
assert refused("a") is None                      # oldest request left the window

# per-key limit overrides the default
assert all(refused("c", rpm=5) is None for _ in range(5)) and refused("c", rpm=5)

# tokens per minute: counted after calls finish
assert refused("d") is None
lim.add_tokens("d", 60)
assert refused("d") is None                      # 60 < 100
lim.add_tokens("d", 50)
e = refused("d")
assert e and "100 tokens per minute (110 used)" in e.detail
now[0] += 61
assert refused("d") is None

print("rate limit OK")
