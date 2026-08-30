"""Market scanner: candles in, explained signals out.

Builds a :class:`MarketContext` per watchlist symbol and runs the configured
strategy over it. Every result is persisted — including WAIT — because "why did
the bot not trade this?" is as important a question as "why did it?".
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import OrderSide, Timeframe
from app.core.logging import get_logger
from app.db.models import Signal, StrategyRun, WatchlistItem
from app.db.session import run_db
from app.exchanges.bitkub import symbols as sym
from app.indicators.engine import IndicatorSnapshot, indicator_engine
from app.schemas.trading_settings import TradingSettings
from app.services import candle_store, watchlist_service
from app.services.market_data import STRATEGY_TIMEFRAMES, MarketDataService
from app.services.strategy import registry as strategy_registry
from app.services.strategy.base import MarketContext, MarketRegime, StrategySignal

logger = get_logger(__name__)

REGIME_SYMBOL = "BTC_THB"


@dataclass(slots=True)
class ScanResult:
    run_id: int | None
    signals: list[tuple[StrategySignal, int]]  # (signal, persisted signal id)
    regime: MarketRegime
    errors: dict[str, str]
    scanned: int

    @property
    def candidates(self) -> list[tuple[StrategySignal, int]]:
        return [(s, i) for s, i in self.signals if s.is_candidate]


class MarketScanner:
    def __init__(self, market_data: MarketDataService) -> None:
        self._market_data = market_data

    # -- regime --------------------------------------------------------------

    def compute_regime(self, session: Session) -> MarketRegime:
        """Derive the market backdrop from BTC's 1h structure.

        THB-quoted altcoins are heavily correlated with BTC, so treating several
        simultaneous alt signals as independent bets would understate real risk.
        """
        frame = candle_store.load_frame(session, REGIME_SYMBOL, Timeframe.H1, limit=250)
        if frame.empty or len(frame) < 60:
            return MarketRegime(
                label="UNKNOWN",
                detail="Not enough BTC_THB 1h history to establish a market regime.",
            )
        snapshot = indicator_engine.compute(frame, Timeframe.H1)
        above_ema50 = (
            snapshot.last_close is not None
            and snapshot.ema50 is not None
            and snapshot.last_close > snapshot.ema50
        )
        momentum = snapshot.momentum_pct_10

        if above_ema50 and (momentum or 0) > 0.2:
            label, detail = "BULLISH", (
                f"BTC is above its 1h EMA50 with {momentum:.2f}% momentum over 10 bars."
            )
        elif not above_ema50 and (momentum or 0) < -0.2:
            label, detail = "BEARISH", (
                f"BTC is below its 1h EMA50 with {momentum:.2f}% momentum over 10 bars."
            )
        else:
            label, detail = "NEUTRAL", (
                f"BTC is {'above' if above_ema50 else 'below'} its 1h EMA50 with "
                f"{(momentum or 0):.2f}% momentum — no clear direction."
            )
        return MarketRegime(
            label=label,
            btc_above_ema50_1h=above_ema50,
            btc_momentum_pct=momentum,
            detail=detail,
        )

    # -- context -------------------------------------------------------------

    def build_context(
        self,
        session: Session,
        symbol: str,
        settings: TradingSettings,
        regime: MarketRegime,
        *,
        orderbook_liquidity: Decimal | None = None,
    ) -> MarketContext:
        snapshots: dict[Timeframe, IndicatorSnapshot] = {}
        for timeframe in STRATEGY_TIMEFRAMES:
            frame = candle_store.load_frame(session, symbol, timeframe, limit=400)
            if frame.empty:
                continue
            snapshots[timeframe] = indicator_engine.compute(frame, timeframe)

        freshness = self._market_data.assess_freshness(
            session,
            symbol,
            max_age_seconds=settings.market_data_max_age_seconds,
            timeframe=Timeframe.M5,
        )
        ticker = self._market_data.get_cached_ticker(symbol)
        price = ticker.last if ticker else self._market_data.reference_price(session, symbol)

        return MarketContext(
            symbol=symbol,
            evaluated_at=datetime.now(UTC),
            snapshots=snapshots,
            settings=settings,
            last_price=price,
            spread_pct=ticker.spread_pct if ticker else None,
            quote_volume_24h=ticker.quote_volume_24h if ticker else None,
            percent_change_24h=ticker.percent_change_24h if ticker else None,
            orderbook_liquidity_thb=orderbook_liquidity,
            data_age_seconds=freshness.candle_age_seconds,
            data_fresh=freshness.fresh,
            regime=regime,
        )

    # -- scanning ------------------------------------------------------------

    async def scan(
        self, settings: TradingSettings, mode: str, *, fetch_orderbooks: bool = True
    ) -> ScanResult:
        started = datetime.now(UTC)

        def _prepare(session: Session) -> tuple[int, list[dict[str, Any]], MarketRegime]:
            run = StrategyRun(mode=mode, status="running")
            session.add(run)
            session.flush()
            items = watchlist_service.list_items(session, active_only=True)
            payload = [
                {
                    "symbol": i.symbol,
                    "strategy_name": i.strategy_name or settings.selected_strategy,
                    "min_score_override": i.min_score_override,
                    "max_position_thb_override": i.max_position_thb_override,
                }
                for i in items
            ]
            return run.id, payload, self.compute_regime(session)

        run_id, items, regime = await run_db(_prepare)

        # Order-book depth is the only per-symbol network call in a scan, so it
        # is bounded and best-effort: failure downgrades quality, never crashes.
        liquidity: dict[str, Decimal] = {}
        if fetch_orderbooks and items:
            liquidity = await self._fetch_liquidity([i["symbol"] for i in items])

        def _evaluate(session: Session) -> tuple[list[tuple[StrategySignal, int]], dict[str, str]]:
            results: list[tuple[StrategySignal, int]] = []
            errors: dict[str, str] = {}
            for item in items:
                symbol = item["symbol"]
                try:
                    strategy = strategy_registry.get(item["strategy_name"])
                    context = self.build_context(
                        session, symbol, settings, regime,
                        orderbook_liquidity=liquidity.get(symbol),
                    )
                    signal = strategy.evaluate(context)
                    if item["min_score_override"] is not None:
                        # Re-band using the per-market threshold.
                        override = int(item["min_score_override"])
                        signal.decision = (
                            type(signal.decision).BUY_CANDIDATE
                            if signal.score >= override
                            else strategy.decide(signal.score, settings)
                        )
                    signal_id = self._persist_signal(session, run_id, signal, mode, context)
                    results.append((signal, signal_id))
                except Exception as exc:  # noqa: BLE001 - one symbol must not stop the scan
                    errors[symbol] = f"{type(exc).__name__}: {exc}"
                    logger.exception("scanner.symbol_failed", extra={"symbol": symbol})

            run = session.get(StrategyRun, run_id)
            if run is not None:
                run.finished_at = datetime.now(UTC)
                run.status = "completed" if not errors else "completed_with_errors"
                run.markets_scanned = len(items)
                run.signals_generated = len(results)
                run.candidates = sum(1 for s, _ in results if s.is_candidate)
                run.duration_ms = int((datetime.now(UTC) - started).total_seconds() * 1000)
                run.notes = {"errors": errors, "regime": regime.label} if errors else {"regime": regime.label}
            return results, errors

        signals, errors = await run_db(_evaluate)
        logger.info(
            "scanner.completed",
            extra={
                "run_id": run_id,
                "scanned": len(items),
                "candidates": sum(1 for s, _ in signals if s.is_candidate),
                "errors": len(errors),
                "regime": regime.label,
            },
        )
        return ScanResult(
            run_id=run_id, signals=signals, regime=regime, errors=errors, scanned=len(items)
        )

    async def _fetch_liquidity(self, symbols: list[str]) -> dict[str, Decimal]:
        semaphore = asyncio.Semaphore(3)
        out: dict[str, Decimal] = {}

        async def one(symbol: str) -> None:
            async with semaphore:
                try:
                    book = await self._market_data.get_orderbook(symbol, limit=20)
                    out[symbol] = book.quote_liquidity(OrderSide.BUY, depth=10)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "scanner.orderbook_failed",
                        extra={"symbol": symbol, "error_type": type(exc).__name__},
                    )

        await asyncio.gather(*(one(s) for s in symbols))
        return out

    @staticmethod
    def _persist_signal(
        session: Session, run_id: int, signal: StrategySignal, mode: str, context: MarketContext
    ) -> int:
        row = Signal(
            run_id=run_id,
            symbol=signal.symbol,
            strategy=signal.strategy,
            mode=mode,
            score=signal.score,
            decision=signal.decision.value,
            price=signal.price,
            atr=signal.atr,
            suggested_stop=signal.suggested_stop,
            suggested_take_profit=signal.suggested_take_profit,
            reward_risk=signal.reward_risk,
            spread_pct=signal.spread_pct,
            volatility_pct=signal.volatility_pct,
            reasons=signal.reasons,
            risks=signal.risks,
            components=signal.components,
            indicators=signal.indicators,
            data_age_seconds=signal.data_age_seconds,
        )
        session.add(row)
        session.flush()
        return row.id


def latest_signals(session: Session, limit: int = 50, symbol: str | None = None) -> list[Signal]:
    from sqlalchemy import select

    stmt = select(Signal).order_by(Signal.created_at.desc()).limit(min(limit, 500))
    if symbol:
        stmt = stmt.where(Signal.symbol == sym.normalize(symbol))
    return list(session.execute(stmt).scalars().all())


def latest_signal_per_symbol(session: Session) -> list[Signal]:
    """One newest signal per watchlist symbol — what the scanner page shows."""
    from sqlalchemy import select

    symbols = [
        i.symbol for i in session.execute(select(WatchlistItem)).scalars().all()
    ]
    out: list[Signal] = []
    for symbol in symbols:
        row = session.execute(
            select(Signal).where(Signal.symbol == symbol).order_by(Signal.created_at.desc()).limit(1)
        ).scalars().first()
        if row is not None:
            out.append(row)
    out.sort(key=lambda s: s.score, reverse=True)
    return out


def signal_to_dict(signal: Signal) -> dict[str, Any]:
    return {
        "id": signal.id,
        "created_at": signal.created_at.isoformat(),
        "symbol": signal.symbol,
        "strategy": signal.strategy,
        "mode": signal.mode,
        "score": signal.score,
        "signal": signal.decision,
        "price": str(signal.price) if signal.price is not None else None,
        "atr": str(signal.atr) if signal.atr is not None else None,
        "suggested_stop": str(signal.suggested_stop) if signal.suggested_stop is not None else None,
        "suggested_take_profit": (
            str(signal.suggested_take_profit) if signal.suggested_take_profit is not None else None
        ),
        "reward_risk": str(signal.reward_risk) if signal.reward_risk is not None else None,
        "spread_pct": str(signal.spread_pct) if signal.spread_pct is not None else None,
        "volatility_pct": str(signal.volatility_pct) if signal.volatility_pct is not None else None,
        "reasons": signal.reasons,
        "risks": signal.risks,
        "components": signal.components,
        "indicators": signal.indicators,
        "data_age_seconds": signal.data_age_seconds,
        "acted_on": signal.acted_on,
        "rejection_reason": signal.rejection_reason,
    }
