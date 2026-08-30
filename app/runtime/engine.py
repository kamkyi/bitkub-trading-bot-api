"""The trading engine: a supervised background loop, not a request handler.

Design rules this file exists to enforce:

* The loop runs as a FastAPI lifespan task. No request handler ever blocks.
* Bot state is read from the database every tick. Pausing takes effect on the
  next tick regardless of which process handled the API call.
* Market data keeps flowing in every state. What a PAUSED or EMERGENCY_STOP
  state withholds is the authority to open new risk — the dashboard stays live.
* Exits are evaluated before entries. Protecting open capital outranks
  deploying new capital.
* Any exception inside a tick is contained: it is logged, recorded on the
  runtime state, and the loop continues. Repeated failures move the bot to
  ERROR, which stops new orders.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import (
    AuditEvent,
    ExitReason,
    OrderSide,
    Severity,
    Timeframe,
    TradingMode,
)
from app.core.errors import (
    DuplicateOrderError,
    LiveTradingNotAllowedError,
    LockUnavailableError,
    TradingError,
)
from app.core.logging import get_logger
from app.db.models import Signal
from app.db.session import run_db
from app.exchanges.bitkub.websocket import BitkubWebSocketClient
from app.schemas.trading_settings import TradingSettings
from app.services import (
    audit,
    bot_state,
    candle_store,
    pnl,
    reconciliation,
    settings_service,
    watchlist_service,
)
from app.services.allocation import capital_allocation_advisor
from app.services.cache import cache
from app.services.execution.factory import build_executor, effective_mode
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel
from app.services.market_data import STRATEGY_TIMEFRAMES, MarketDataService, market_data_service
from app.services.order_manager import OrderManager, count_open_positions, open_positions
from app.services.position_manager import position_manager
from app.services.position_sizing import size_position
from app.services.risk_manager import (
    MarketQuality,
    PortfolioSnapshot,
    TradeProposal,
    audit_decision,
    risk_manager,
)
from app.services.scanner import MarketScanner

logger = get_logger(__name__)

MAX_CONSECUTIVE_TICK_FAILURES = 5
MARKET_REFRESH_INTERVAL_SECONDS = 3600


class TradingEngine:
    def __init__(self, market_data: MarketDataService | None = None) -> None:
        self._market_data = market_data or market_data_service
        self._scanner = MarketScanner(self._market_data)
        self._executor = build_executor(self._market_data)
        self._mode = effective_mode()
        self._ws: BitkubWebSocketClient | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._tick_failures = 0
        self._last_tick_at: datetime | None = None
        self._last_markets_refresh: datetime | None = None
        self._last_scan_summary: dict[str, Any] = {}
        self._booted = False

    # -- properties ----------------------------------------------------------

    @property
    def mode(self) -> TradingMode:
        return self._mode

    @property
    def market_data(self) -> MarketDataService:
        return self._market_data

    @property
    def scanner(self) -> MarketScanner:
        return self._scanner

    @property
    def executor(self):  # noqa: ANN201
        return self._executor

    def order_manager(self, settings: TradingSettings) -> OrderManager:
        fee_model = FeeModel(
            fee_rate=settings.trading_fee_rate, slippage_rate=settings.estimated_slippage_rate
        )
        executor = self._executor
        if hasattr(executor, "with_fee_model"):
            executor = executor.with_fee_model(fee_model)
        return OrderManager(executor, self._mode)

    def status(self) -> dict[str, Any]:
        return {
            "mode": self._mode.value,
            "loop_running": self._task is not None and not self._task.done(),
            "last_tick_at": self._last_tick_at.isoformat() if self._last_tick_at else None,
            "consecutive_failures": self._tick_failures,
            "last_scan": self._last_scan_summary,
            "websocket": self._ws.status() if self._ws else {"enabled": False},
            "executor": type(self._executor).__name__,
        }

    # -- lifecycle -----------------------------------------------------------

    async def boot(self) -> None:
        """One-time startup work: settings, wallet, watchlist, reconciliation."""
        if self._booted:
            return
        self._booted = True

        def _bootstrap(session: Session) -> dict[str, Any]:
            settings_service.ensure_initialised(session)
            cfg = settings_service.load(session)
            watchlist_service.seed_defaults(session)
            if self._mode is TradingMode.PAPER:
                PaperOrderExecutionService.ensure_wallet(session, cfg.paper_initial_balance_thb)
            state = bot_state.on_process_start(session)
            return {"state": state.state, "symbols": watchlist_service.active_symbols(session)}

        info = await run_db(_bootstrap)
        logger.info(
            "engine.boot",
            extra={"mode": self._mode.value, "state": info["state"], "symbols": len(info["symbols"])},
        )

        await cache.ping()

        # Prime market data before anything else so the dashboard is useful and
        # freshness checks have something to measure against.
        with contextlib.suppress(Exception):
            await self._market_data.refresh_markets()
            self._last_markets_refresh = datetime.now(UTC)
        with contextlib.suppress(Exception):
            await self._market_data.refresh_tickers()
        symbols = info["symbols"]
        if symbols:
            with contextlib.suppress(Exception):
                await self._market_data.backfill_all(symbols + ["BTC_THB"], STRATEGY_TIMEFRAMES)

        await self._start_websocket(symbols)

        # Reconcile before any order can be placed.
        try:
            report = await reconciliation.reconcile(self._executor, self._mode)
            if not report.get("ok"):
                logger.error("engine.reconciliation_blocked", extra={"reason": report.get("blocked_reason")})
        except Exception:  # noqa: BLE001
            logger.exception("engine.reconciliation_failed")

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._loop(), name="trading-engine")
        logger.info("engine.loop_started")

    async def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            await self._ws.stop()
            self._ws = None
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        with contextlib.suppress(Exception):
            await self._market_data.aclose()
        logger.info("engine.stopped")

    async def _start_websocket(self, symbols: list[str]) -> None:
        if not env.bitkub_enable_websocket or not symbols:
            return

        async def on_ticker(ticker) -> None:  # noqa: ANN001
            self._market_data.apply_ws_ticker(ticker)

        self._ws = BitkubWebSocketClient(symbols, on_ticker=on_ticker)
        await self._ws.start()

    # -- main loop -----------------------------------------------------------

    async def _loop(self) -> None:
        while not self._stop.is_set():
            interval = env.scan_interval_seconds
            try:
                interval = await self._tick()
                self._tick_failures = 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - a bad tick must not kill the loop
                self._tick_failures += 1
                logger.exception("engine.tick_failed", extra={"failures": self._tick_failures})
                await run_db(
                    lambda s, e=exc: bot_state.set_error(
                        s, error=f"{type(e).__name__}: {e}", actor="system:engine"
                    )
                    if self._tick_failures >= MAX_CONSECUTIVE_TICK_FAILURES
                    else None
                )
            self._last_tick_at = datetime.now(UTC)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=max(5, interval))
            except TimeoutError:
                continue

    async def _tick(self) -> int:
        """One full cycle. Returns the number of seconds to sleep afterwards."""

        def _read(session: Session) -> dict[str, Any]:
            cfg = settings_service.load(session)
            state = bot_state.get_state(session)
            items = watchlist_service.list_items(session, active_only=True)
            return {
                "settings": cfg,
                "state": state.state,
                "accepts_new_orders": state.accepts_new_orders,
                "emergency_stop": state.emergency_stop,
                "reconciliation_required": state.reconciliation_required,
                "symbols": [i.symbol for i in items],
                "overrides": {
                    i.symbol: {
                        "min_score": i.min_score_override,
                        "max_position": i.max_position_thb_override,
                    }
                    for i in items
                },
            }

        snapshot = await run_db(_read)
        settings: TradingSettings = snapshot["settings"]
        symbols: list[str] = snapshot["symbols"]

        # --- 1. market data always refreshes, in every bot state -------------
        now = datetime.now(UTC)
        if (
            self._last_markets_refresh is None
            or (now - self._last_markets_refresh).total_seconds() > MARKET_REFRESH_INTERVAL_SECONDS
        ):
            with contextlib.suppress(Exception):
                await self._market_data.refresh_markets()
                self._last_markets_refresh = now

        await self._market_data.refresh_tickers()
        if symbols:
            await self._market_data.backfill_all(
                list({*symbols, "BTC_THB"}), STRATEGY_TIMEFRAMES, limit=env.candle_backfill_limit
            )
            if self._ws is not None:
                await self._ws.update_symbols(symbols)

        # --- 2. manage open positions BEFORE considering new ones ------------
        exits = await self._manage_positions(settings)

        # --- 3. scan ---------------------------------------------------------
        scan = await self._scanner.scan(settings, self._mode.value)
        self._last_scan_summary = {
            "run_id": scan.run_id,
            "scanned": scan.scanned,
            "candidates": len(scan.candidates),
            "regime": scan.regime.label,
            "errors": len(scan.errors),
            "at": now.isoformat(),
        }

        # --- 4. allocation advice + entries ----------------------------------
        entries: list[dict[str, Any]] = []
        if snapshot["accepts_new_orders"] and settings.trading_enabled:
            entries = await self._consider_entries(settings, scan, snapshot["overrides"])
        elif scan.candidates:
            logger.info(
                "engine.entries_withheld",
                extra={
                    "state": snapshot["state"],
                    "emergency_stop": snapshot["emergency_stop"],
                    "reconciliation_required": snapshot["reconciliation_required"],
                    "trading_enabled": settings.trading_enabled,
                    "candidates": len(scan.candidates),
                },
            )

        def _finish(session: Session) -> None:
            bot_state.heartbeat(session, scanned=True)
            if scan.run_id is not None:
                from app.db.models import StrategyRun

                run = session.get(StrategyRun, scan.run_id)
                if run is not None:
                    run.orders_placed = len(entries)

        await run_db(_finish)

        logger.info(
            "engine.tick",
            extra={
                "mode": self._mode.value,
                "state": snapshot["state"],
                "symbols": len(symbols),
                "candidates": len(scan.candidates),
                "entries": len(entries),
                "exits": len(exits),
            },
        )
        return settings.scan_interval_seconds

    # -- positions -----------------------------------------------------------

    async def _manage_positions(self, settings: TradingSettings) -> list[dict[str, Any]]:
        """Mark open positions, ratchet stops and execute any triggered exits."""

        def _evaluate(session: Session) -> list[dict[str, Any]]:
            intents: list[dict[str, Any]] = []
            for position in open_positions(session, self._mode):
                price = self._market_data.reference_price(session, position.symbol)
                if price is None or price <= 0:
                    logger.warning(
                        "engine.no_price_for_position",
                        extra={"symbol": position.symbol, "position_id": position.id},
                    )
                    continue
                atr = self._latest_atr(session, position.symbol)
                _changes, intent = position_manager.refresh(session, position, price, settings, atr)
                if intent is not None:
                    intents.append(intent.to_dict() | {"price": str(price)})
            return intents

        intents = await run_db(_evaluate)
        if not intents:
            return []

        manager = self.order_manager(settings)
        executed: list[dict[str, Any]] = []
        for intent in intents:
            try:
                outcome = await manager.close_position(
                    intent["position_id"],
                    reason=ExitReason(intent["reason"]),
                    settings=settings,
                    fraction=Decimal(intent["fraction"]) if intent["fraction"] else None,
                    reference_price=Decimal(intent["price"]),
                )
                executed.append(outcome.to_dict() | {"explanation": intent["explanation"]})
                logger.info(
                    "engine.exit_executed",
                    extra={
                        "symbol": intent["symbol"],
                        "reason": intent["reason"],
                        "message": outcome.message,
                    },
                )
            except (LiveTradingNotAllowedError, LockUnavailableError, DuplicateOrderError) as exc:
                logger.error(
                    "engine.exit_blocked",
                    extra={"symbol": intent["symbol"], "reason": intent["reason"], "detail": exc.message},
                )
                await run_db(
                    lambda s, i=intent, e=exc: audit.record(
                        s,
                        AuditEvent.ORDER_STATE_CHANGE,
                        f"Exit for {i['symbol']} was blocked: {e.message}",
                        actor="system:engine",
                        severity=Severity.CRITICAL,
                        mode=self._mode.value,
                        symbol=i["symbol"],
                        data=i,
                    )
                )
            except TradingError as exc:
                logger.error(
                    "engine.exit_failed",
                    extra={"symbol": intent["symbol"], "detail": exc.message},
                )
        return executed

    @staticmethod
    def _latest_atr(session: Session, symbol: str) -> Decimal | None:
        from app.indicators.engine import indicator_engine

        frame = candle_store.load_frame(session, symbol, Timeframe.M15, limit=120)
        if frame.empty or len(frame) < 30:
            return None
        snapshot = indicator_engine.compute(frame, Timeframe.M15)
        return Decimal(str(snapshot.atr14)) if snapshot.atr14 else None

    # -- entries -------------------------------------------------------------

    async def _consider_entries(
        self, settings: TradingSettings, scan, overrides: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        candidates = scan.candidates
        if not candidates:
            return []

        def _portfolio(session: Session) -> dict[str, Any]:
            daily = pnl.daily_state(session, self._mode)
            return {
                "daily": daily,
                "deployed": pnl.deployed_capital(session, self._mode),
                "exposure": pnl.gross_exposure(session, self._mode),
                "open_count": count_open_positions(session, self._mode),
            }

        portfolio = await run_db(_portfolio)

        advice = capital_allocation_advisor.advise(
            settings=settings,
            signals=[s for s, _ in candidates],
            currently_deployed=portfolio["deployed"],
            open_position_count=portfolio["open_count"],
            daily=portfolio["daily"],
            regime=scan.regime,
            wallet_balance_known=True,
        )
        await run_db(
            lambda s: audit.record(
                s,
                AuditEvent.ALLOCATION_RECOMMENDATION,
                f"Allocation advice: deploy up to {advice.recommended_deployable_capital:,.0f} THB "
                f"({advice.risk_level.value}).",
                actor="system:allocation_advisor",
                mode=self._mode.value,
                data=advice.to_dict(),
            )
        )

        if advice.remaining_headroom <= 0:
            logger.info("engine.no_allocation_headroom", extra={"advice": advice.risk_level.value})
            return []

        # The wallet balance is a hard input: unknown means we do not trade.
        wallet_available = await self._executor.available_quote_balance("THB")
        wallet_known = wallet_available is not None

        manager = self.order_manager(settings)
        placed: list[dict[str, Any]] = []
        headroom = advice.remaining_headroom

        for signal, signal_id in sorted(candidates, key=lambda pair: pair[0].score, reverse=True):
            if headroom <= 0:
                break
            symbol = signal.symbol
            override = overrides.get(symbol, {})

            if signal.price is None or signal.suggested_stop is None:
                continue

            def _context(session: Session, sym_: str = symbol) -> dict[str, Any]:
                daily = pnl.daily_state(session, self._mode)
                freshness = self._market_data.assess_freshness(
                    session, sym_, max_age_seconds=settings.market_data_max_age_seconds
                )
                state = bot_state.get_state(session)
                return {
                    "daily": daily,
                    "deployed": pnl.deployed_capital(session, self._mode),
                    "exposure": pnl.gross_exposure(session, self._mode),
                    "open_count": count_open_positions(session, self._mode),
                    "symbol_count": count_open_positions(session, self._mode, sym_),
                    "freshness": freshness,
                    "accepts": state.accepts_new_orders,
                    "emergency_stop": state.emergency_stop,
                }

            ctx = await run_db(_context)

            ticker = self._market_data.get_cached_ticker(symbol)
            liquidity: Decimal | None = None
            with contextlib.suppress(Exception):
                book = await self._market_data.get_orderbook(symbol, limit=20)
                liquidity = book.quote_liquidity(OrderSide.BUY, depth=10)

            sizing = size_position(
                settings,
                score=signal.score,
                entry_price=signal.price,
                stop_price=signal.suggested_stop,
                available_capital=min(headroom, settings.allocated_capital_thb - ctx["deployed"]),
                max_position_override=override.get("max_position"),
            )
            if sizing.quote_amount <= 0:
                continue

            proposal = TradeProposal(
                symbol=symbol,
                side=OrderSide.BUY,
                mode=self._mode,
                strategy=signal.strategy,
                reference_price=signal.price,
                proposed_quote_amount=sizing.quote_amount,
                stop_price=signal.suggested_stop,
                take_profit_price=signal.suggested_take_profit,
                signal=signal,
                signal_id=signal_id,
                max_position_override=override.get("max_position"),
                min_score_override=override.get("min_score"),
            )
            portfolio_snapshot = PortfolioSnapshot(
                allocated_capital=settings.allocated_capital_thb,
                deployed_capital=ctx["deployed"],
                gross_exposure=ctx["exposure"],
                open_position_count=ctx["open_count"],
                positions_for_symbol=ctx["symbol_count"],
                daily=ctx["daily"],
                wallet_balance_known=wallet_known,
                wallet_quote_available=wallet_available,
                symbol_allowed=True,
                trading_state_ok=ctx["accepts"],
                emergency_stop=ctx["emergency_stop"],
            )
            quality = MarketQuality(
                data_fresh=ctx["freshness"].fresh,
                data_age_seconds=ctx["freshness"].candle_age_seconds,
                spread_pct=ticker.spread_pct if ticker else None,
                quote_volume_24h=ticker.quote_volume_24h if ticker else None,
                orderbook_liquidity_thb=liquidity,
                stale_reasons=ctx["freshness"].reasons,
            )

            decision = risk_manager.evaluate_entry(proposal, portfolio_snapshot, quality, settings)
            await run_db(lambda s, p=proposal, d=decision: audit_decision(s, p, d))

            if not decision.approved:
                await run_db(
                    lambda s, sid=signal_id, d=decision: _mark_signal_rejected(s, sid, d.rejections)
                )
                continue

            try:
                outcome = await manager.open_position(proposal, decision, settings)
            except (LiveTradingNotAllowedError, LockUnavailableError, DuplicateOrderError) as exc:
                logger.error("engine.entry_blocked", extra={"symbol": symbol, "detail": exc.message})
                await run_db(lambda s, sid=signal_id, m=exc.message: _mark_signal_rejected(s, sid, [m]))
                continue
            except TradingError as exc:
                logger.error("engine.entry_failed", extra={"symbol": symbol, "detail": exc.message})
                continue

            placed.append(outcome.to_dict())
            if outcome.filled_quote_amount > 0:
                headroom -= outcome.filled_quote_amount

        return placed


def _mark_signal_rejected(session: Session, signal_id: int, reasons: list[str]) -> None:
    row = session.get(Signal, signal_id)
    if row is not None:
        row.rejection_reason = " | ".join(reasons)[:4000]


engine = TradingEngine()
