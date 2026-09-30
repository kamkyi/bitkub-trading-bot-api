"""Market data orchestration: catalogue, tickers, candle backfill, freshness.

The freshness contract is the single most important thing in this module.
:meth:`MarketDataService.assess_freshness` is consulted before any trading
decision, and stale data is a hard rejection — never a warning the caller may
choose to ignore.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import Timeframe
from app.core.errors import StaleMarketDataError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Market
from app.db.session import run_db, run_sync
from app.exchanges.base import OrderBook, Ticker
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.public import BitkubMarketDataClient
from app.services import candle_store, market_rules

logger = get_logger(__name__)

# Timeframes the scanner keeps warm for every watchlist symbol.
STRATEGY_TIMEFRAMES: tuple[Timeframe, ...] = (Timeframe.H1, Timeframe.M15, Timeframe.M5)
ALL_TIMEFRAMES: tuple[Timeframe, ...] = tuple(Timeframe)


@dataclass(frozen=True, slots=True)
class FreshnessReport:
    symbol: str
    fresh: bool
    reasons: list[str]
    candle_age_seconds: int | None
    ticker_age_seconds: int | None
    max_age_seconds: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "fresh": self.fresh,
            "reasons": self.reasons,
            "candle_age_seconds": self.candle_age_seconds,
            "ticker_age_seconds": self.ticker_age_seconds,
            "max_age_seconds": self.max_age_seconds,
        }


class MarketDataService:
    def __init__(self, client: BitkubMarketDataClient | None = None) -> None:
        self._client = client or BitkubMarketDataClient()
        self._tickers: dict[str, Ticker] = {}
        # REST tickers omit isFrozen, so their newer price timestamps must not
        # make an old WebSocket freeze look recently observed.
        self._frozen_observed_at: dict[str, datetime] = {}
        self._tickers_fetched_at: datetime | None = None
        self._orderbooks: dict[str, OrderBook] = {}
        self._last_error: str | None = None

    @property
    def client(self) -> BitkubMarketDataClient:
        return self._client

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- catalogue -----------------------------------------------------------

    async def refresh_markets(self) -> int:
        """Pull the exchange symbol catalogue into the ``markets`` table."""
        requested_at = datetime.now(UTC)
        markets = await self._client.get_markets()

        # A complete, newer symbols response can reconcile a frozen ticker.
        # Unknown/missing fields never clear a freeze, and a WS update received
        # during the request remains authoritative.
        for info in markets:
            current = self._tickers.get(info.symbol)
            observed_at = self._frozen_observed_at.get(info.symbol)
            if current is None or (observed_at is not None and observed_at > requested_at):
                continue
            raw = info.raw
            if not isinstance(raw, dict):
                continue
            buy, sell = raw.get("freeze_buy"), raw.get("freeze_sell")
            if not isinstance(buy, bool) or not isinstance(sell, bool):
                continue
            status = info.status.lower()
            if (status == "active" and not buy and not sell
                    and (observed_at is None
                         or (requested_at - observed_at).total_seconds() > 120)):
                self._tickers[info.symbol] = replace(current, is_frozen=False)
            elif status != "active" or buy or sell:
                self._tickers[info.symbol] = replace(current, is_frozen=True)

        def _persist(session: Session) -> int:
            existing = {
                m.symbol: m for m in session.execute(select(Market)).scalars().all()
            }
            for info in markets:
                row = existing.get(info.symbol)
                if row is None:
                    row = Market(symbol=info.symbol, exchange="bitkub",
                                 base_asset=info.base_asset, quote_asset=info.quote_asset)
                    session.add(row)
                row.base_asset = info.base_asset
                row.quote_asset = info.quote_asset
                row.status = info.status
                row.price_step = info.price_step
                row.quantity_step = info.quantity_step
                row.raw = info.raw
                # Bitkub reports the minimum order value per market (THB).
                row.min_order_thb = market_rules.parse(info.symbol, info.raw).min_quote_thb
            return len(markets)

        written = await run_db(_persist)
        logger.info("market_data.markets_refreshed", extra={"count": written})
        return written

    # -- tickers -------------------------------------------------------------

    async def refresh_tickers(self, symbols: list[str] | None = None) -> dict[str, Ticker]:
        """One request refreshes every ticker; cheaper than per-symbol calls."""
        requested_at = datetime.now(UTC)
        tickers = await self._client.get_tickers()
        # REST does not report the frozen flag; keep the last websocket value so a
        # REST refresh cannot silently clear a frozen market.
        for symbol, ticker in tickers.items():
            previous = self._tickers.get(symbol)
            if previous is not None and previous.fetched_at > requested_at:
                tickers[symbol] = previous
                continue
            if ticker.is_frozen is None and previous is not None and previous.is_frozen is not None:
                tickers[symbol] = replace(ticker, is_frozen=previous.is_frozen)
        self._tickers.update(tickers)
        self._tickers_fetched_at = datetime.now(UTC)

        wanted = {sym.normalize(s) for s in symbols} if symbols else None
        relevant = {
            k: v for k, v in tickers.items() if wanted is None or k in wanted
        }

        def _persist(session: Session) -> None:
            rows = {
                m.symbol: m
                for m in session.execute(
                    select(Market).where(Market.symbol.in_(list(relevant)))
                ).scalars().all()
            }
            for symbol, ticker in relevant.items():
                row = rows.get(symbol)
                if row is None:
                    base, quote = sym.split(symbol)
                    row = Market(symbol=symbol, base_asset=base, quote_asset=quote, status="unknown")
                    session.add(row)
                row.last_price = ticker.last
                row.percent_change_24h = ticker.percent_change_24h
                row.quote_volume_24h = ticker.quote_volume_24h
                row.highest_bid = ticker.highest_bid
                row.lowest_ask = ticker.lowest_ask
                row.ticker_updated_at = ticker.fetched_at

        if relevant:
            await run_db(_persist)
        return tickers

    def get_cached_ticker(self, symbol: str) -> Ticker | None:
        return self._tickers.get(sym.normalize(symbol))

    def apply_ws_ticker(self, ticker: Ticker) -> None:
        """Called by the websocket consumer; keeps the in-memory view hot.

        ``is_frozen=None`` means the message did not report the flag: the cached
        value is kept (a freeze is never cleared by silence) but it does not
        count as a new observation for the unfreeze window.
        """
        if ticker.is_frozen is not None:
            self._frozen_observed_at[ticker.symbol] = ticker.fetched_at
        else:
            previous = self._tickers.get(ticker.symbol)
            if previous is not None and previous.is_frozen is not None:
                ticker = replace(ticker, is_frozen=previous.is_frozen)
        self._tickers[ticker.symbol] = ticker
        self._tickers_fetched_at = ticker.fetched_at

    def frozen_symbols(self) -> list[str]:
        """Symbols currently treated as frozen (entries blocked)."""
        return sorted(s for s, t in self._tickers.items() if t.is_frozen)

    def stale_symbols(self, symbols: list[str], max_age_seconds: int) -> list[str]:
        """Symbols whose cached price is missing or older than ``max_age_seconds``."""
        now = datetime.now(UTC)
        stale = []
        for symbol in symbols:
            ticker = self._tickers.get(sym.normalize(symbol))
            if ticker is None or (now - ticker.fetched_at).total_seconds() > max_age_seconds:
                stale.append(symbol)
        return stale

    # -- order book ----------------------------------------------------------

    async def get_orderbook(self, symbol: str, limit: int = 20, *, max_age_seconds: int = 10) -> OrderBook:
        canonical = sym.normalize(symbol)
        cached = self._orderbooks.get(canonical)
        if cached is not None:
            age = (datetime.now(UTC) - cached.fetched_at).total_seconds()
            if age <= max_age_seconds:
                return cached
        book = await self._client.get_orderbook(canonical, limit=limit)
        self._orderbooks[canonical] = book
        return book

    # -- candles -------------------------------------------------------------

    async def backfill(
        self,
        symbol: str,
        timeframe: Timeframe,
        *,
        limit: int = 400,
        force_full: bool = False,
    ) -> int:
        """Fetch and persist candles, resuming from the newest stored bar.

        Always re-fetches a small overlap so the previously-open bar is replaced
        by its final closed values rather than being left half-formed.
        """
        canonical = sym.normalize(symbol)

        def _latest(session: Session) -> datetime | None:
            return candle_store.latest_open_time(session, canonical, timeframe)

        latest = None if force_full else await run_db(_latest)

        end = datetime.now(UTC)
        if latest is None:
            start = end - timedelta(seconds=timeframe.seconds * limit)
        else:
            overlap = timeframe.seconds * 3
            start = latest - timedelta(seconds=overlap)
            # Cap a long gap so one very stale symbol cannot request a huge range.
            earliest = end - timedelta(seconds=timeframe.seconds * limit)
            start = max(start, earliest)

        candles = await self._client.get_candles(
            canonical, timeframe, start=start, end=end, limit=limit
        )
        if not candles:
            return 0

        def _persist(session: Session) -> int:
            return candle_store.upsert_candles(session, canonical, timeframe, candles)

        written = await run_db(_persist)
        logger.debug(
            "market_data.backfilled",
            extra={"symbol": canonical, "timeframe": timeframe.value, "candles": written},
        )
        return written

    async def backfill_all(
        self,
        symbols: list[str],
        timeframes: tuple[Timeframe, ...] = STRATEGY_TIMEFRAMES,
        *,
        limit: int = 400,
        concurrency: int = 4,
    ) -> dict[str, int]:
        """Backfill many series with bounded concurrency (rate limits still apply)."""
        semaphore = asyncio.Semaphore(concurrency)
        results: dict[str, int] = {}

        async def one(symbol: str, timeframe: Timeframe) -> None:
            async with semaphore:
                key = f"{symbol}:{timeframe.value}"
                try:
                    results[key] = await self.backfill(symbol, timeframe, limit=limit)
                except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop the scan
                    results[key] = -1
                    self._last_error = f"{key}: {type(exc).__name__}: {exc}"
                    logger.warning(
                        "market_data.backfill_failed",
                        extra={"symbol": symbol, "timeframe": timeframe.value,
                               "error_type": type(exc).__name__},
                    )

        await asyncio.gather(*(one(s, tf) for s in symbols for tf in timeframes))
        return results

    # -- freshness -----------------------------------------------------------

    def assess_freshness(
        self,
        session: Session,
        symbol: str,
        *,
        max_age_seconds: int,
        timeframe: Timeframe = Timeframe.M5,
        require_ticker: bool = True,
    ) -> FreshnessReport:
        """Decide whether this symbol's data is recent enough to trade on."""
        canonical = sym.normalize(symbol)
        now = datetime.now(UTC)
        reasons: list[str] = []

        latest = candle_store.latest_close(session, canonical, timeframe)
        candle_age: int | None = None
        if latest is None:
            reasons.append(f"No {timeframe.value} candles stored for {canonical}.")
        else:
            _, open_time = latest
            # Age is measured from the bar's close, not its open.
            candle_age = max(0, int((now - open_time).total_seconds()) - timeframe.seconds)
            if candle_age > max_age_seconds:
                reasons.append(
                    f"Latest {timeframe.value} candle is {candle_age}s old "
                    f"(limit {max_age_seconds}s)."
                )

        ticker = self._tickers.get(canonical)
        ticker_age: int | None = None
        if ticker is None:
            if require_ticker:
                reasons.append(f"No ticker available for {canonical}.")
        else:
            ticker_age = int((now - ticker.fetched_at).total_seconds())
            if require_ticker and ticker_age > max_age_seconds:
                reasons.append(f"Ticker is {ticker_age}s old (limit {max_age_seconds}s).")

        return FreshnessReport(
            symbol=canonical,
            fresh=not reasons,
            reasons=reasons,
            candle_age_seconds=candle_age,
            ticker_age_seconds=ticker_age,
            max_age_seconds=max_age_seconds,
        )

    def require_fresh(
        self, session: Session, symbol: str, *, max_age_seconds: int, timeframe: Timeframe = Timeframe.M5
    ) -> FreshnessReport:
        report = self.assess_freshness(
            session, symbol, max_age_seconds=max_age_seconds, timeframe=timeframe
        )
        if not report.fresh:
            raise StaleMarketDataError(
                f"Market data for {report.symbol} is stale: " + " ".join(report.reasons),
                details=report.to_dict(),
            )
        return report

    # -- reference price -----------------------------------------------------

    def reference_price(self, session: Session, symbol: str) -> Decimal | None:
        """Best available current price: live ticker first, newest candle second."""
        canonical = sym.normalize(symbol)
        ticker = self._tickers.get(canonical)
        if ticker is not None:
            return ticker.last
        latest = candle_store.latest_close(session, canonical, Timeframe.M5)
        return latest[0] if latest else None

    # -- health --------------------------------------------------------------

    async def health(self) -> dict[str, Any]:
        status = await self._client.get_status()
        return {
            "exchange_reachable": status.ok,
            "exchange_detail": status.detail,
            "exchange_server_time": status.server_time.isoformat() if status.server_time else None,
            "clock_offset_ms": self._client.http.clock_offset_ms,
            "tickers_cached": len(self._tickers),
            "tickers_fetched_at": self._tickers_fetched_at.isoformat() if self._tickers_fetched_at else None,
            "last_error": self._last_error,
        }

    def snapshot(self) -> dict[str, Any]:
        """Synchronous, non-blocking view used by /api/health."""
        age = (
            int((datetime.now(UTC) - self._tickers_fetched_at).total_seconds())
            if self._tickers_fetched_at
            else None
        )
        return {
            "tickers_cached": len(self._tickers),
            "tickers_age_seconds": age,
            "last_error": self._last_error,
        }


market_data_service = MarketDataService()


def touch_market_updated(symbol: str) -> None:  # pragma: no cover - convenience
    def _touch(session: Session) -> None:
        row = session.execute(select(Market).where(Market.symbol == symbol)).scalars().first()
        if row is not None:
            row.ticker_updated_at = utcnow()

    run_sync(_touch)
