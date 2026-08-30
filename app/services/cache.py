"""Redis: distributed locks, idempotency keys and short-lived market cache.

Redis is never authoritative for anything involving money — PostgreSQL is. What
Redis *is* authoritative for is mutual exclusion, and that has a direct safety
consequence:

    If a required lock cannot be acquired, the order is refused.

A Redis outage therefore degrades the bot to "reads and reports, does not
trade", which is the correct failure direction. It never degrades to "trades
without concurrency control".
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import settings
from app.core.errors import LockUnavailableError
from app.core.logging import get_logger

logger = get_logger(__name__)

LOCK_PREFIX = "bitkub-bot:lock:"
IDEMPOTENCY_PREFIX = "bitkub-bot:idem:"
CACHE_PREFIX = "bitkub-bot:cache:"

DEFAULT_LOCK_TIMEOUT = 30.0
DEFAULT_LOCK_WAIT = 5.0
IDEMPOTENCY_TTL_SECONDS = 3600


class CacheService:
    """Thin async wrapper. One instance per process."""

    def __init__(self, url: str | None = None) -> None:
        self._url = url or settings.redis_url
        self._client: aioredis.Redis | None = None
        self._lock = asyncio.Lock()
        self._healthy = False

    async def connect(self) -> None:
        async with self._lock:
            if self._client is None:
                self._client = aioredis.from_url(
                    self._url,
                    encoding="utf-8",
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                    health_check_interval=30,
                )
        await self.ping()

    async def aclose(self) -> None:
        if self._client is not None:
            with contextlib.suppress(Exception):
                await self._client.aclose()
            self._client = None
            self._healthy = False

    @property
    def healthy(self) -> bool:
        return self._healthy

    async def ping(self) -> bool:
        try:
            if self._client is None:
                await self.connect()
            assert self._client is not None
            await self._client.ping()
            self._healthy = True
        except (RedisError, OSError, AssertionError) as exc:
            self._healthy = False
            logger.warning("redis.unavailable", extra={"error_type": type(exc).__name__})
        return self._healthy

    # -- locks ---------------------------------------------------------------

    @contextlib.asynccontextmanager
    async def lock(  # noqa: ASYNC109 - mirrors redis-py's lock() signature
        self,
        name: str,
        *,
        timeout: float = DEFAULT_LOCK_TIMEOUT,
        wait: float = DEFAULT_LOCK_WAIT,
        required: bool = True,
    ) -> AsyncIterator[bool]:
        """Acquire a distributed lock.

        ``required=True`` (the default for anything that places an order) raises
        :class:`LockUnavailableError` when the lock cannot be taken *or* when
        Redis itself is unreachable. ``required=False`` is for best-effort
        coordination of non-financial work such as candle backfill.
        """
        key = f"{LOCK_PREFIX}{name}"
        if self._client is None:
            await self.connect()

        if not self._healthy or self._client is None:
            if required:
                raise LockUnavailableError(
                    "Redis is unavailable, so the required trading lock cannot be acquired. "
                    "Refusing to trade.",
                    details={"lock": name},
                )
            yield False
            return

        redis_lock = self._client.lock(key, timeout=timeout, blocking_timeout=wait, thread_local=False)
        acquired = False
        try:
            acquired = await redis_lock.acquire()
        except (RedisError, OSError) as exc:
            if required:
                raise LockUnavailableError(
                    f"Could not acquire trading lock '{name}' ({type(exc).__name__}). Refusing to trade.",
                    details={"lock": name},
                ) from exc
            acquired = False

        if not acquired:
            if required:
                raise LockUnavailableError(
                    f"Trading lock '{name}' is held by another worker. Refusing to trade concurrently.",
                    details={"lock": name},
                )
            yield False
            return

        try:
            yield True
        finally:
            with contextlib.suppress(Exception):
                await redis_lock.release()

    # -- idempotency ---------------------------------------------------------

    async def claim_idempotency_key(self, key: str, *, ttl: int = IDEMPOTENCY_TTL_SECONDS) -> bool:
        """Return True if this caller is the first to claim ``key``.

        Redis provides the fast path. The unique constraint on
        ``orders.idempotency_key`` is the durable backstop, so a Redis flush
        cannot produce a duplicate order.
        """
        if self._client is None:
            await self.connect()
        if not self._healthy or self._client is None:
            # Unknown claim state: let the database constraint decide.
            return True
        try:
            return bool(await self._client.set(f"{IDEMPOTENCY_PREFIX}{key}", "1", nx=True, ex=ttl))
        except (RedisError, OSError) as exc:
            logger.warning("redis.idempotency_failed", extra={"error_type": type(exc).__name__})
            return True

    async def release_idempotency_key(self, key: str) -> None:
        if self._client is None or not self._healthy:
            return
        with contextlib.suppress(RedisError, OSError):
            await self._client.delete(f"{IDEMPOTENCY_PREFIX}{key}")

    # -- cache ---------------------------------------------------------------

    async def set_json(self, key: str, value: Any, *, ttl: int = 60) -> None:
        if self._client is None or not self._healthy:
            return
        import json

        with contextlib.suppress(RedisError, OSError, TypeError):
            await self._client.set(f"{CACHE_PREFIX}{key}", json.dumps(value, default=str), ex=ttl)

    async def get_json(self, key: str) -> Any | None:
        if self._client is None or not self._healthy:
            return None
        import json

        try:
            raw = await self._client.get(f"{CACHE_PREFIX}{key}")
        except (RedisError, OSError):
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except ValueError:
            return None

    async def info(self) -> dict[str, Any]:
        """Non-sensitive health summary for /api/health."""
        ok = await self.ping()
        return {"connected": ok, "url_scheme": self._url.split("://", 1)[0]}


cache = CacheService()
