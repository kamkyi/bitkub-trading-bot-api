"""Bitkub public market data. Requires no credentials — paper mode runs on this."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from app.core.enums import Timeframe
from app.core.errors import ExchangeResponseError
from app.core.logging import get_logger
from app.exchanges.base import (
    OHLCV,
    ExchangeMarketDataClient,
    ExchangeStatus,
    MarketInfo,
    OrderBook,
    OrderBookLevel,
    Ticker,
)
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.client import BitkubHTTPClient

logger = get_logger(__name__)


def to_decimal(value: Any, default: Decimal | None = None) -> Decimal | None:
    """Parse a Bitkub numeric field. Bitkub mixes strings and floats freely."""
    if value is None or value == "":
        return default
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return default


class BitkubMarketDataClient(ExchangeMarketDataClient):
    name = "bitkub"

    def __init__(self, http: BitkubHTTPClient | None = None) -> None:
        self._http = http or BitkubHTTPClient()

    @property
    def http(self) -> BitkubHTTPClient:
        return self._http

    async def aclose(self) -> None:
        await self._http.aclose()

    # -- status --------------------------------------------------------------

    async def get_status(self) -> ExchangeStatus:
        """Reachability probe, reported on the dashboard's System page.

        This is DIAGNOSTIC ONLY. It is never a trading gate: whether a trade may
        proceed is decided by market-data staleness and the risk checks, not by
        this. It therefore must never raise, and must never be interpreted as
        authorisation.

        ``/api/status`` is the richest signal — it reports per-subsystem health —
        but it has been observed to hang for far longer than its own timeout
        while the rest of the API answers normally. Treating that as "exchange
        unreachable" would be wrong and alarming when market data is visibly
        flowing, so a ``/api/v3/servertime`` round trip is used as the fallback
        liveness signal, and the degradation is reported rather than hidden.
        """
        subsystem_detail: str | None = None
        entries: list[Any] = []
        try:
            raw = await self._http.request("GET", "/api/status", retry=False)
            entries = raw if isinstance(raw, list) else []
        except Exception as exc:  # noqa: BLE001 - status must never raise upward
            subsystem_detail = f"subsystem report unavailable ({type(exc).__name__})"

        problems = [
            f"{e.get('name', '?')}: {e.get('message') or e.get('status')}"
            for e in entries
            if isinstance(e, dict) and str(e.get("status", "")).lower() != "ok"
        ]

        # Liveness: can we complete any round trip at all?
        server_time: datetime | None = None
        clock_error: str | None = None
        try:
            ms = int(await self._http.request("GET", "/api/v3/servertime", retry=False))
            server_time = datetime.fromtimestamp(ms / 1000, tz=UTC)
        except Exception as exc:  # noqa: BLE001
            clock_error = f"{type(exc).__name__}: {exc}"

        if problems:
            return ExchangeStatus(ok=False, detail="; ".join(problems), server_time=server_time)
        if server_time is None:
            return ExchangeStatus(
                ok=False,
                detail=f"no response from the exchange ({clock_error})",
                server_time=None,
            )
        return ExchangeStatus(
            ok=True,
            detail="ok" if subsystem_detail is None else f"reachable; {subsystem_detail}",
            server_time=server_time,
        )

    # -- markets -------------------------------------------------------------

    async def get_markets(self) -> list[MarketInfo]:
        """GET /api/v3/market/symbols."""
        raw = await self._http.request("GET", "/api/v3/market/symbols")
        if not isinstance(raw, list):
            raise ExchangeResponseError("Bitkub market/symbols returned an unexpected shape")

        markets: list[MarketInfo] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            raw_symbol = entry.get("symbol")
            if not raw_symbol:
                continue
            try:
                symbol = sym.normalize(str(raw_symbol))
            except ValueError:
                logger.debug("bitkub.unparseable_symbol", extra={"raw_symbol": raw_symbol})
                continue
            base, quote = sym.split(symbol)
            markets.append(
                MarketInfo(
                    symbol=symbol,
                    base_asset=str(entry.get("base_asset") or base).upper(),
                    quote_asset=str(entry.get("quote_asset") or quote).upper(),
                    status=str(entry.get("status") or "unknown"),
                    price_step=to_decimal(entry.get("price_step")),
                    quantity_step=to_decimal(entry.get("quantity_step")),
                    raw=entry,
                )
            )
        return markets

    # -- tickers -------------------------------------------------------------

    async def get_tickers(self, symbols: list[str] | None = None) -> dict[str, Ticker]:
        """GET /api/v3/market/ticker — returns a bare JSON array.

        Fetching all tickers in one request costs one rate-limit token instead of
        one per symbol, so ``symbols`` filters client-side by default.
        """
        raw = await self._http.request("GET", "/api/v3/market/ticker")
        if not isinstance(raw, list):
            raise ExchangeResponseError("Bitkub market/ticker returned an unexpected shape")

        wanted = {sym.normalize(s) for s in symbols} if symbols else None
        fetched_at = datetime.now(UTC)
        out: dict[str, Ticker] = {}
        for entry in raw:
            if not isinstance(entry, dict) or not entry.get("symbol"):
                continue
            try:
                symbol = sym.normalize(str(entry["symbol"]))
            except ValueError:
                continue
            if wanted is not None and symbol not in wanted:
                continue
            last = to_decimal(entry.get("last"))
            if last is None:
                continue
            out[symbol] = Ticker(
                symbol=symbol,
                last=last,
                highest_bid=to_decimal(entry.get("highest_bid")),
                lowest_ask=to_decimal(entry.get("lowest_ask")),
                percent_change_24h=to_decimal(entry.get("percent_change")),
                base_volume_24h=to_decimal(entry.get("base_volume")),
                quote_volume_24h=to_decimal(entry.get("quote_volume")),
                high_24h=to_decimal(entry.get("high_24_hr")),
                low_24h=to_decimal(entry.get("low_24_hr")),
                fetched_at=fetched_at,
            )
        return out

    async def get_ticker(self, symbol: str) -> Ticker | None:
        tickers = await self.get_tickers([symbol])
        return tickers.get(sym.normalize(symbol))

    # -- order book ----------------------------------------------------------

    async def get_orderbook(self, symbol: str, limit: int = 20) -> OrderBook:
        """GET /api/v3/market/depth — result is ``{"bids": [[p, s]], "asks": [[p, s]]}``."""
        canonical = sym.normalize(symbol)
        raw = await self._http.request(
            "GET", "/api/v3/market/depth", params={"sym": sym.to_rest_v3(canonical), "lmt": limit}
        )
        if not isinstance(raw, dict):
            raise ExchangeResponseError(f"Bitkub depth for {canonical} returned an unexpected shape")

        def levels(rows: Any, descending: bool) -> list[OrderBookLevel]:
            parsed: list[OrderBookLevel] = []
            for row in rows or []:
                if not isinstance(row, (list, tuple)) or len(row) < 2:
                    continue
                price = to_decimal(row[0])
                size = to_decimal(row[1])
                if price is None or size is None or price <= 0 or size <= 0:
                    continue
                parsed.append(OrderBookLevel(price=price, size=size))
            parsed.sort(key=lambda lv: lv.price, reverse=descending)
            return parsed

        return OrderBook(
            symbol=canonical,
            bids=levels(raw.get("bids"), descending=True),
            asks=levels(raw.get("asks"), descending=False),
            fetched_at=datetime.now(UTC),
        )

    # -- candles -------------------------------------------------------------

    async def get_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 400,
    ) -> list[OHLCV]:
        """GET /tradingview/history — the documented OHLCV source.

        Returns ``{"s": "ok", "t": [...], "o": [...], ...}`` with parallel arrays,
        or ``{"s": "no_data"}``. Out-of-order and duplicate timestamps are
        normalised here so the storage layer never sees them.
        """
        canonical = sym.normalize(symbol)
        end = end or datetime.now(UTC)
        if start is None:
            span = timeframe.seconds * max(1, limit)
            start = datetime.fromtimestamp(end.timestamp() - span, tz=UTC)

        raw = await self._http.request(
            "GET",
            "/tradingview/history",
            params={
                "symbol": sym.to_tradingview(canonical),
                "resolution": timeframe.bitkub_resolution,
                "from": int(start.timestamp()),
                "to": int(end.timestamp()),
            },
        )
        if not isinstance(raw, dict):
            raise ExchangeResponseError(f"tradingview/history for {canonical} returned an unexpected shape")

        status = str(raw.get("s", "")).lower()
        if status == "no_data":
            return []
        if status != "ok":
            raise ExchangeResponseError(
                f"tradingview/history for {canonical} returned status {status!r}",
                details={"symbol": canonical, "timeframe": timeframe.value},
            )

        times = raw.get("t") or []
        opens, highs, lows, closes, volumes = (
            raw.get("o") or [],
            raw.get("h") or [],
            raw.get("l") or [],
            raw.get("c") or [],
            raw.get("v") or [],
        )
        n = min(len(times), len(opens), len(highs), len(lows), len(closes))
        if n == 0:
            return []

        now_ts = datetime.now(UTC).timestamp()
        by_time: dict[int, OHLCV] = {}
        for i in range(n):
            try:
                ts = int(times[i])
            except (TypeError, ValueError):
                continue
            o, h, low_v, c = (
                to_decimal(opens[i]),
                to_decimal(highs[i]),
                to_decimal(lows[i]),
                to_decimal(closes[i]),
            )
            if None in (o, h, low_v, c):
                continue
            volume = to_decimal(volumes[i], Decimal("0")) if i < len(volumes) else Decimal("0")
            # The bar covering "now" is still forming and must not be treated as final.
            is_closed = (ts + timeframe.seconds) <= now_ts
            by_time[ts] = OHLCV(
                open_time=datetime.fromtimestamp(ts, tz=UTC),
                open=o,  # type: ignore[arg-type]
                high=h,  # type: ignore[arg-type]
                low=low_v,  # type: ignore[arg-type]
                close=c,  # type: ignore[arg-type]
                volume=volume or Decimal("0"),
                is_closed=is_closed,
            )
        return [by_time[ts] for ts in sorted(by_time)]
