"""Bitkub WebSocket consumer for real-time ticker and trade streams.

Per the official documentation the endpoint is::

    wss://api.bitkub.com/websocket-api/<streamName>[,<streamName>...]

with stream names of the form ``<serviceName>.<serviceType>.<symbol>``, e.g.
``market.ticker.thb_btc``. Symbols in stream names use the QUOTE_BASE lowercase
ordering (see ``symbols.py``).

The websocket is a *latency optimisation only*. Every trading decision still
validates freshness against stored candles, so a dead socket degrades the bot to
REST polling rather than causing it to trade on stale prices.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import random
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import websockets

from app.core.config import settings
from app.core.logging import get_logger
from app.exchanges.base import Ticker
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.public import to_decimal

logger = get_logger(__name__)

TickerCallback = Callable[[Ticker], Awaitable[None]]

MAX_BACKOFF_SECONDS = 60.0
# Match the default position protection interval so the dashboard does not
# present a stale WebSocket price as fresh. Quiet books may need REST fallback.
SILENT_AFTER_SECONDS = 10


class BitkubWebSocketClient:
    """Reconnecting consumer with exponential backoff and jitter."""

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        base_url: str | None = None,
        on_ticker: TickerCallback | None = None,
    ) -> None:
        self._symbols = [sym.normalize(s) for s in symbols]
        self._base_url = (base_url or settings.bitkub_ws_base_url).rstrip("/")
        self._on_ticker = on_ticker
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._connected = False
        self._last_message_at: datetime | None = None
        self._reconnects = 0
        self._latest: dict[str, Ticker] = {}
        self._messages = 0
        self._tickers_applied = 0
        self._ignored = 0
        self._parse_failures = 0

    # -- introspection -------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def latest(self) -> dict[str, Ticker]:
        return dict(self._latest)

    def status(self) -> dict[str, Any]:
        now = datetime.now(UTC)
        silent = [
            s for s in self._symbols
            if s not in self._latest
            or (now - self._latest[s].fetched_at).total_seconds() > SILENT_AFTER_SECONDS
        ]
        last_ticker = max((t.fetched_at for t in self._latest.values()), default=None)
        return {
            "enabled": settings.bitkub_enable_websocket,
            "connected": self._connected,
            # Connected is not enough: prices must actually be arriving and parsing.
            "receiving": self._connected and last_ticker is not None
            and (now - last_ticker).total_seconds() <= SILENT_AFTER_SECONDS,
            "symbols": self._symbols,
            "reconnects": self._reconnects,
            "last_message_at": self._last_message_at.isoformat() if self._last_message_at else None,
            "last_ticker_at": last_ticker.isoformat() if last_ticker else None,
            "messages_received": self._messages,
            "tickers_applied": self._tickers_applied,
            "ignored_messages": self._ignored,
            "parse_failures": self._parse_failures,
            # Bitkub only pushes a ticker when that market's book changes, so a quiet
            # symbol is normal; its price then comes from the REST refresh.
            "silent_symbols": silent,
            "frozen_symbols": sorted(s for s, t in self._latest.items() if t.is_frozen),
        }

    def stream_url(self) -> str:
        streams = ",".join(f"market.ticker.{sym.to_websocket_stream_symbol(s)}" for s in self._symbols)
        return f"{self._base_url}/{streams}"

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        if not settings.bitkub_enable_websocket:
            logger.info("bitkub.ws_disabled")
            return
        if not self._symbols:
            logger.info("bitkub.ws_no_symbols")
            return
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name="bitkub-websocket")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._connected = False

    async def update_symbols(self, symbols: Iterable[str]) -> None:
        """Resubscribe when the watchlist changes."""
        new = [sym.normalize(s) for s in symbols]
        if new == self._symbols:
            return
        self._symbols = new
        if self._task is not None:
            await self.stop()
            await self.start()

    # -- internals -----------------------------------------------------------

    async def _run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            url = self.stream_url()
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=256) as ws:
                    self._connected = True
                    if attempt:
                        self._reconnects += 1
                    attempt = 0
                    logger.info("bitkub.ws_connected", extra={"symbol_count": len(self._symbols)})
                    async for raw in ws:
                        if self._stop.is_set():
                            break
                        await self._handle_message(raw)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - any failure means reconnect
                logger.warning(
                    "bitkub.ws_error",
                    extra={"error_type": type(exc).__name__, "attempt": attempt},
                )
            finally:
                self._connected = False

            if self._stop.is_set():
                break
            attempt += 1
            delay = min(MAX_BACKOFF_SECONDS, 1.5 * (2 ** min(attempt, 6)))
            await asyncio.sleep(delay * (0.7 + random.random() * 0.6))

    async def _handle_message(self, raw: str | bytes) -> None:
        self._messages += 1
        try:
            message = json.loads(raw)
        except (ValueError, TypeError):
            self._parse_failures += 1
            logger.debug("bitkub.ws_malformed_message")
            return
        if not isinstance(message, dict):
            self._parse_failures += 1
            return

        self._last_message_at = datetime.now(UTC)
        stream = message.get("stream")
        if not isinstance(stream, str) or not stream.lower().startswith("market.ticker."):
            self._ignored += 1
            return

        symbol = _ticker_symbol(stream)
        if symbol is None or symbol not in self._symbols:
            self._ignored += 1
            return

        last = to_decimal(message.get("last"))
        if last is None or last <= 0:
            self._parse_failures += 1
            return

        ticker = Ticker(
            symbol=symbol,
            last=last,
            highest_bid=to_decimal(message.get("highestBid") or message.get("highest_bid")),
            lowest_ask=to_decimal(message.get("lowestAsk") or message.get("lowest_ask")),
            percent_change_24h=to_decimal(message.get("percentChange") or message.get("percent_change")),
            base_volume_24h=to_decimal(message.get("baseVolume") or message.get("base_volume")),
            quote_volume_24h=to_decimal(message.get("quoteVolume") or message.get("quote_volume")),
            high_24h=to_decimal(message.get("high24hr") or message.get("high_24_hr")),
            low_24h=to_decimal(message.get("low24hr") or message.get("low_24_hr")),
            fetched_at=self._last_message_at,
            is_frozen=_flag(message.get("isFrozen")),
        )
        # The client's own view never lets a missing flag clear a freeze. The
        # consumer gets the raw observation (None = not reported) so it can tell
        # a real exchange report from a carried-over value.
        previous = self._latest.get(symbol)
        shown = ticker
        if ticker.is_frozen is None and previous is not None and previous.is_frozen is True:
            shown = replace(ticker, is_frozen=True)
        self._latest[symbol] = shown
        self._tickers_applied += 1
        if self._on_ticker is not None:
            try:
                await self._on_ticker(ticker)
            except Exception:  # noqa: BLE001 - a bad consumer must not kill the socket
                logger.exception("bitkub.ws_callback_failed", extra={"symbol": symbol})


def _ticker_symbol(stream: str) -> str | None:
    """Canonical symbol of a ticker message.

    Real payloads carry no ``sym`` field (verified 2026-09-27); the symbol is the
    last part of the stream name, e.g. ``market.ticker.thb_btc`` -> ``BTC_THB``.
    """
    parts = stream.split(".")
    if len(parts) != 3 or parts[0].lower() != "market" or parts[1].lower() != "ticker":
        return None
    value = parts[2]
    halves = value.split("_")
    if len(halves) != 2 or not all(part.isascii() and part.isalnum() for part in halves):
        return None
    try:
        symbol = sym.normalize(value)
        # The subscribed stream is QUOTE_BASE; do not silently accept a
        # malformed stream, even if an unrelated legacy sym field is present.
        return symbol if sym.to_websocket_stream_symbol(symbol) == value.lower() else None
    except ValueError:
        return None


def _flag(value: Any) -> bool | None:
    """Bitkub documents 0 as active; any positive integer is frozen."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value >= 0:
        return value != 0
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        return int(value) != 0
    return None


__all__ = ["BitkubWebSocketClient", "Decimal"]
