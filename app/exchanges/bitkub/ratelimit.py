"""Per-endpoint token-bucket rate limiting.

Limits are taken from the official documentation. Exceeding a limit earns a
30-second block and an HTTP 429, which for a trading bot means a window where it
cannot manage an open position — so the client throttles itself well below the
published ceiling rather than discovering the limit empirically.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

# Documented ceilings, requests per second, per user.
DOCUMENTED_LIMITS: dict[str, float] = {
    "/api/v3/market/ticker": 100,
    "/api/v3/market/depth": 10,
    "/api/v3/market/symbols": 100,
    "/api/v3/market/trades": 100,
    "/api/v3/market/bids": 100,
    "/api/v3/market/asks": 100,
    "/api/v3/market/order-info": 100,
    "/api/v3/market/my-open-orders": 150,
    "/api/v3/market/my-order-history": 100,
    "/api/v3/market/place-bid": 150,
    "/api/v3/market/place-ask": 150,
    "/api/v3/market/cancel-order": 200,
    "/api/v3/servertime": 200,
    "/api/status": 100,
    "/api/v4/wallet/balances": 20,
    "/api/v4/wallet/assets": 20,
    "/tradingview/history": 100,
}

# Fraction of the documented ceiling we allow ourselves.
SAFETY_FACTOR = 0.25
DEFAULT_RATE = 5.0


@dataclass
class _Bucket:
    rate: float
    capacity: float
    tokens: float
    updated_at: float = field(default_factory=time.monotonic)


class RateLimiter:
    """Async token bucket keyed by endpoint path."""

    def __init__(self, *, safety_factor: float = SAFETY_FACTOR) -> None:
        self._buckets: dict[str, _Bucket] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._safety_factor = safety_factor
        self._usage: dict[str, int] = {}

    def _bucket(self, path: str) -> _Bucket:
        bucket = self._buckets.get(path)
        if bucket is None:
            documented = DOCUMENTED_LIMITS.get(path, DEFAULT_RATE / self._safety_factor)
            rate = max(1.0, documented * self._safety_factor)
            bucket = _Bucket(rate=rate, capacity=max(1.0, rate), tokens=max(1.0, rate))
            self._buckets[path] = bucket
        return bucket

    async def acquire(self, path: str) -> None:
        lock = self._locks.setdefault(path, asyncio.Lock())
        async with lock:
            bucket = self._bucket(path)
            while True:
                now = time.monotonic()
                elapsed = now - bucket.updated_at
                bucket.tokens = min(bucket.capacity, bucket.tokens + elapsed * bucket.rate)
                bucket.updated_at = now
                if bucket.tokens >= 1.0:
                    bucket.tokens -= 1.0
                    self._usage[path] = self._usage.get(path, 0) + 1
                    return
                await asyncio.sleep((1.0 - bucket.tokens) / bucket.rate)

    def usage_snapshot(self) -> dict[str, dict[str, float]]:
        """Non-sensitive view for the /api/system dashboard panel."""
        return {
            path: {
                "requests": self._usage.get(path, 0),
                "effective_rate_per_sec": round(self._bucket(path).rate, 2),
                "documented_limit_per_sec": DOCUMENTED_LIMITS.get(path, DEFAULT_RATE / self._safety_factor),
                "tokens_available": round(self._bucket(path).tokens, 2),
            }
            for path in sorted(set(self._usage) | set(self._buckets))
        }
