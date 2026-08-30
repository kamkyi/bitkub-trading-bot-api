"""Shared HTTP transport for every Bitkub endpoint.

Responsibilities kept in one place so the public/account/trading clients stay
readable: connection reuse, timeouts, retry with backoff, rate limiting,
envelope unwrapping and error-code translation.

Retries are only ever applied to requests that are safe to repeat. Order
placement is explicitly excluded — a timed-out ``place-bid`` may well have been
accepted by the exchange, and retrying it would double the position. Those
requests fail closed and reconciliation resolves the ambiguity.
"""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime
from typing import Any

import httpx

from app.core.config import settings
from app.core.errors import (
    ExchangeAuthError,
    ExchangeRateLimitError,
    ExchangeResponseError,
    ExchangeUnavailableError,
)
from app.core.logging import get_logger
from app.exchanges.bitkub import auth
from app.exchanges.bitkub.errors import raise_for_code
from app.exchanges.bitkub.ratelimit import RateLimiter

logger = get_logger(__name__)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class BitkubHTTPClient:
    """Thin async transport. One instance is shared for the process lifetime."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_secret: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        rate_limiter: RateLimiter | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (base_url or settings.bitkub_rest_base_url).rstrip("/")
        self._api_key = api_key if api_key is not None else settings.bitkub_api_key.get_secret_value()
        self._api_secret = (
            api_secret if api_secret is not None else settings.bitkub_api_secret.get_secret_value()
        )
        self._timeout = timeout or settings.bitkub_request_timeout_seconds
        self._max_retries = max_retries if max_retries is not None else settings.bitkub_max_retries
        self._limiter = rate_limiter or RateLimiter()
        self._client = client
        self._client_lock = asyncio.Lock()
        self._server_time_offset_ms: int = 0

    # -- lifecycle -----------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            async with self._client_lock:
                if self._client is None:
                    self._client = httpx.AsyncClient(
                        base_url=self.base_url,
                        timeout=httpx.Timeout(self._timeout),
                        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                        headers={"User-Agent": "bitkub-trading-bot/0.1 (+capital-protection-first)"},
                    )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def has_credentials(self) -> bool:
        return bool(self._api_key and self._api_secret)

    @property
    def rate_limiter(self) -> RateLimiter:
        return self._limiter

    # -- envelope handling ---------------------------------------------------

    @staticmethod
    def _unwrap(path: str, payload: Any) -> Any:
        """Normalise the three envelope shapes Bitkub uses.

        * v3: ``{"error": 0, "result": ...}``
        * v4: ``{"code": "0", "message": "success", "data": ...}``
        * bare list (``/api/v3/market/ticker``) or bare scalar (``/servertime``)
        """
        if isinstance(payload, dict):
            if "error" in payload:
                try:
                    code = int(payload["error"])
                except (TypeError, ValueError) as exc:
                    raise ExchangeResponseError(
                        f"Bitkub {path} returned a non-numeric error field", details={"path": path}
                    ) from exc
                raise_for_code(code, endpoint=path, payload=payload.get("result"))
                return payload.get("result")
            if "code" in payload and "data" in payload:
                try:
                    code = int(payload["code"])
                except (TypeError, ValueError):
                    code = 90
                if code != 0:
                    raise ExchangeResponseError(
                        f"Bitkub {path} failed: {payload.get('message', 'unknown')} (code {code})",
                        details={"path": path, "code": code},
                    )
                return payload["data"]
        return payload

    # -- request -------------------------------------------------------------

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
        signed: bool = False,
        retry: bool = True,
    ) -> Any:
        await self._limiter.acquire(path)
        client = await self._get_client()

        attempts = self._max_retries if retry else 1
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            headers: dict[str, str] = {"Accept": "application/json"}
            query_string = auth.encode_query(params)
            content: str | None = auth.encode_body(payload)

            if signed:
                if not self.has_credentials:
                    raise ExchangeAuthError(
                        "Bitkub API credentials are not configured; private endpoints are unavailable.",
                        details={"path": path},
                    )
                signed_req = auth.build_signed_request(
                    api_key=self._api_key,
                    api_secret=self._api_secret,
                    timestamp_ms=self.timestamp_ms(),
                    method=method,
                    path=path,
                    params=params,
                    payload=payload,
                )
                headers = signed_req.headers
                query_string = signed_req.query_string
                content = signed_req.body
            elif content is not None:
                headers["Content-Type"] = "application/json"

            url = f"{path}{query_string}"
            try:
                response = await client.request(method.upper(), url, headers=headers, content=content)
            except httpx.TimeoutException as exc:
                last_exc = ExchangeUnavailableError(
                    f"Bitkub {path} timed out after {self._timeout}s", details={"path": path}
                )
                logger.warning("bitkub.timeout", extra={"path": path, "attempt": attempt})
                if not retry or attempt == attempts:
                    raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = ExchangeUnavailableError(
                    f"Bitkub {path} transport error: {type(exc).__name__}", details={"path": path}
                )
                logger.warning(
                    "bitkub.transport_error",
                    extra={"path": path, "attempt": attempt, "error_type": type(exc).__name__},
                )
                if not retry or attempt == attempts:
                    raise last_exc from exc
            else:
                if response.status_code == 429:
                    last_exc = ExchangeRateLimitError(
                        f"Bitkub rate limit hit on {path}", details={"path": path}
                    )
                    logger.warning("bitkub.rate_limited", extra={"path": path, "attempt": attempt})
                    if not retry or attempt == attempts:
                        raise last_exc
                elif response.status_code in RETRYABLE_STATUS:
                    last_exc = ExchangeUnavailableError(
                        f"Bitkub {path} returned HTTP {response.status_code}",
                        details={"path": path, "status": response.status_code},
                    )
                    if not retry or attempt == attempts:
                        raise last_exc
                elif response.status_code >= 400:
                    raise ExchangeResponseError(
                        f"Bitkub {path} returned HTTP {response.status_code}",
                        details={"path": path, "status": response.status_code},
                    )
                else:
                    try:
                        body = response.json()
                    except ValueError as exc:
                        raise ExchangeResponseError(
                            f"Bitkub {path} returned a malformed (non-JSON) body",
                            details={"path": path, "status": response.status_code},
                        ) from exc
                    return self._unwrap(path, body)

            # Exponential backoff with jitter before the next attempt.
            await asyncio.sleep(min(8.0, 0.4 * (2 ** (attempt - 1))) * (0.7 + random.random() * 0.6))

        assert last_exc is not None  # loop always sets it before exhausting
        raise last_exc

    # -- timestamps ----------------------------------------------------------

    def timestamp_ms(self) -> int:
        """Local clock corrected by the last observed exchange offset.

        Bitkub rejects requests with an invalid timestamp (error code 8), and a
        drifting VPS clock would otherwise take the bot offline mid-position.
        """
        return int(datetime.now(UTC).timestamp() * 1000) + self._server_time_offset_ms

    async def sync_server_time(self) -> int:
        """Fetch server time and record the offset. Returns the drift in ms."""
        local_before = int(datetime.now(UTC).timestamp() * 1000)
        raw = await self.request("GET", "/api/v3/servertime")
        server_ms = int(raw)
        local_after = int(datetime.now(UTC).timestamp() * 1000)
        midpoint = (local_before + local_after) // 2
        self._server_time_offset_ms = server_ms - midpoint
        if abs(self._server_time_offset_ms) > 5000:
            logger.warning(
                "bitkub.clock_drift",
                extra={"offset_ms": self._server_time_offset_ms},
            )
        return self._server_time_offset_ms

    @property
    def clock_offset_ms(self) -> int:
        return self._server_time_offset_ms
