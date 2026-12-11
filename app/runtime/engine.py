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
    ExitPolicy,
    ExitReason,
    ExitStage,
    OrderSide,
    PolicyMode,
    RiskBasis,
    RiskReasonCode,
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
from app.exchanges.bitkub import symbols as exchange_symbols
from app.exchanges.bitkub.websocket import BitkubWebSocketClient
from app.schemas.trading_settings import TakeProfitConfig, TradingSettings, TrailingStopConfig
from app.services import (
    audit,
    bot_state,
    candle_store,
    equity,
    market_rules,
    order_state,
    pnl,
    reconciliation,
    risk_decisions,
    settings_service,
    watchlist_service,
)
from app.services.allocation import capital_allocation_advisor
from app.services.cache import cache
from app.services.execution.factory import build_executor, effective_mode
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel, max_buy_commitment
from app.services.market_data import STRATEGY_TIMEFRAMES, MarketDataService, market_data_service
from app.services.order_manager import OrderManager, count_open_positions, open_positions
from app.services.position_manager import position_manager
from app.services.position_sizing import size_position
from app.services.risk_decisions import PolicyContext
from app.services.risk_manager import (
    MarketQuality,
    PortfolioSnapshot,
    RiskDecision,
    TradeProposal,
    audit_decision,
    risk_manager,
)
from app.services.risk_policy import exits as adaptive_exits
from app.services.risk_policy import gates
from app.services.risk_policy.entry import EntryInputs, EntryPlan, plan_entry
from app.services.risk_policy.exits import ExitInputs
from app.services.risk_policy.gates import GateResult
from app.services.risk_policy.policy import PolicyProfile, resolve_policy
from app.services.scanner import MarketScanner

logger = get_logger(__name__)

MAX_CONSECUTIVE_TICK_FAILURES = 5
MARKET_REFRESH_INTERVAL_SECONDS = 3600
FROZEN_MARKET_REFRESH_INTERVAL_SECONDS = 300
AUTO_RECONCILE_INTERVAL_SECONDS = 30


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
        self._last_reconcile_attempt: datetime | None = None
        # Stops are checked more often than the strategy scans; both paths
        # manage positions under one lock so they never run concurrently.
        self._protect_task: asyncio.Task[None] | None = None
        self._positions_lock = asyncio.Lock()

    # -- properties ----------------------------------------------------------

    @property
    def mode(self) -> TradingMode:
        return self._mode

    @property
    def positions_lock(self) -> asyncio.Lock:
        """Held while positions are managed; the PAPER session reset takes it too."""
        return self._positions_lock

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
        # Live quotes feed the pre-trade re-validation before every entry.
        return OrderManager(executor, self._mode, quote_source=self._market_data)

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
        self._protect_task = asyncio.create_task(self._protect_loop(), name="position-protection")
        logger.info("engine.loop_started")

    async def stop(self) -> None:
        self._stop.set()
        if self._ws is not None:
            await self._ws.stop()
            self._ws = None
        for task in (self._task, self._protect_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        self._task = None
        self._protect_task = None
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
        # While any market is frozen, re-check the exchange catalogue sooner so an
        # unfreeze is seen in minutes rather than up to an hour (entries stay
        # blocked until then; exits are never gated by the freeze).
        markets_interval = (
            FROZEN_MARKET_REFRESH_INTERVAL_SECONDS
            if self._market_data.frozen_symbols()
            else MARKET_REFRESH_INTERVAL_SECONDS
        )
        if (
            self._last_markets_refresh is None
            or (now - self._last_markets_refresh).total_seconds() > markets_interval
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

        # --- 1b. an unknown order outcome is resolved before anything else ---
        if snapshot["reconciliation_required"]:
            snapshot["reconciliation_required"] = not await self._auto_reconcile()

        # --- 2. manage open positions BEFORE considering new ones ------------
        async with self._positions_lock:
            exits = await self._manage_positions(settings)

        # --- 2b. equity, high-water mark and drawdown tier -------------------
        await run_db(lambda s: equity.refresh(s, self._mode, settings))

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
        # No new risk while any order's outcome is unverified — paper and live.
        if (
            snapshot["accepts_new_orders"]
            and settings.trading_enabled
            and not snapshot["reconciliation_required"]
        ):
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

    async def _protect_loop(self) -> None:
        """Check open positions against their stops between strategy scans.

        Market data is refreshed over REST first whenever any open position's
        price is older than the check interval, so stops are evaluated against a
        current price. A connected websocket is not trusted on its own: Bitkub
        only pushes a ticker when that market changes, and a socket can be open
        while delivering nothing usable. A failure is logged and retried on the
        next interval; it never stops the loop.
        """
        while not self._stop.is_set():
            interval = 10
            try:
                settings = await run_db(settings_service.load)
                interval = settings.position_check_interval_seconds
                open_symbols = await run_db(
                    lambda s: sorted({p.symbol for p in open_positions(s, self._mode)})
                )
                if open_symbols:
                    if self._market_data.stale_symbols(open_symbols, interval):
                        await self._market_data.refresh_tickers()
                    async with self._positions_lock:
                        await self._manage_positions(settings)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - protection must keep running
                logger.exception("engine.protect_loop_failed")
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=interval)
            except TimeoutError:
                continue

    async def _auto_reconcile(self) -> bool:
        """Retry reconciliation, at most every AUTO_RECONCILE_INTERVAL_SECONDS.

        Returns True when state is verified. Never raises: a failure simply
        keeps new orders blocked until the next attempt.
        """
        now = datetime.now(UTC)
        if (
            self._last_reconcile_attempt is not None
            and (now - self._last_reconcile_attempt).total_seconds() < AUTO_RECONCILE_INTERVAL_SECONDS
        ):
            return False
        self._last_reconcile_attempt = now
        try:
            report = await reconciliation.reconcile(
                self._executor, self._mode, actor="system:auto_reconcile"
            )
        except Exception:  # noqa: BLE001
            logger.exception("engine.auto_reconcile_failed")
            return False
        return bool(report.get("ok"))

    # -- positions -----------------------------------------------------------

    async def _manage_positions(self, settings: TradingSettings) -> list[dict[str, Any]]:
        """Mark open positions, ratchet stops and execute any triggered exits."""

        def _evaluate(session: Session) -> list[dict[str, Any]]:
            intents: list[dict[str, Any]] = []
            for position in open_positions(session, self._mode):
                if self._market_data.stale_symbols(
                    [position.symbol], settings.position_check_interval_seconds
                ):
                    logger.warning("engine.stale_price_for_position", extra={"symbol": position.symbol})
                    continue
                price = self._market_data.reference_price(session, position.symbol)
                if price is None or price <= 0:
                    logger.warning(
                        "engine.no_price_for_position",
                        extra={"symbol": position.symbol, "position_id": position.id},
                    )
                    continue
                # An exit is already live (or its outcome unknown): never send a second.
                if order_state.active_orders(
                    session, self._mode.value, intent="EXIT", position_id=position.id
                ):
                    continue
                atr = self._latest_atr(session, position.symbol)
                if position.exit_policy == ExitPolicy.ADAPTIVE.value and position.risk_plan:
                    intent = self._evaluate_adaptive(session, position, price, atr)
                    if intent is not None:
                        intents.append(intent)
                    continue
                # LEGACY — unchanged logic, evaluated against the position's own
                # frozen legacy config when it has one.
                effective = _legacy_settings_for(position, settings)
                _changes, legacy_intent = position_manager.refresh(session, position, price, effective, atr)
                if legacy_intent is not None:
                    intents.append(legacy_intent.to_dict() | {"price": str(price)})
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

    def _evaluate_adaptive(
        self, session: Session, position, price: Decimal, atr: Decimal | None  # noqa: ANN001
    ) -> dict[str, Any] | None:
        """Run the adaptive state machine and persist its stop/stage changes."""
        plan = position.risk_plan
        profile = PolicyProfile.from_dict(plan["profile"])
        position_manager.mark_to_market(position, price)
        decision = adaptive_exits.evaluate(
            ExitInputs(
                entry=position.avg_entry_price,
                initial_stop=position.initial_stop_price or position.stop_price or Decimal("0"),
                current_stop=position.stop_price,
                highest_price=position.trailing_high_price,
                stage=ExitStage(position.exit_stage or ExitStage.INITIAL_RISK.value),
                partial_done=position.partial_tp_taken,
                price=price,
                atr=atr,
                trend_ok=self._latest_trend(session, position.symbol),
                round_trip_cost_rate=Decimal(plan.get("round_trip_cost_rate", "0.007")),
            ),
            profile,
        )
        old_stop = position.stop_price
        if decision.stop is not None and old_stop is not None and decision.stop < old_stop:
            # Defence in depth: the state machine never loosens; neither do we.
            raise TradingError(
                f"Refusing to loosen the stop on position {position.id}.",
                details={"old": str(old_stop), "new": str(decision.stop)},
            )
        position.stop_price = decision.stop
        position.trailing_high_price = decision.highest_price
        position.exit_stage = decision.stage.value
        position.trailing_active = decision.stage is ExitStage.TRAILING
        position.breakeven_moved = decision.stage is not ExitStage.INITIAL_RISK

        for _from, to in decision.stage_changes:
            event = (
                AuditEvent.TRAILING_ACTIVATED if to == ExitStage.TRAILING.value
                else AuditEvent.PROFIT_LOCK_ACTIVATED
            )
            audit.record(
                session, event, f"{position.symbol} position {position.id}: {_from} -> {to}.",
                actor="system:exit_manager", mode=self._mode.value, symbol=position.symbol,
                data={"position_id": position.id, "stop": str(decision.stop), **decision.inputs},
            )
        if decision.stop_changed:
            audit.record(
                session, AuditEvent.STOP_UPDATED,
                f"{position.symbol} stop {old_stop} -> {decision.stop:.8f} ({decision.stage.value}).",
                actor="system:exit_manager", mode=self._mode.value, symbol=position.symbol,
                data={"position_id": position.id, "old_stop": str(old_stop),
                      "new_stop": str(decision.stop), "explanation": decision.explanation},
            )

        if decision.action is None:
            return None
        if decision.action == "PARTIAL":
            audit.record(
                session, AuditEvent.PARTIAL_EXIT_REQUESTED,
                f"{position.symbol} partial exit of {decision.fraction} requested.",
                actor="system:exit_manager", mode=self._mode.value, symbol=position.symbol,
                data={"position_id": position.id, "explanation": decision.explanation},
            )
        return {
            "position_id": position.id,
            "symbol": position.symbol,
            "reason": decision.reason.value if decision.reason else ExitReason.STRATEGY_EXIT.value,
            "fraction": str(decision.fraction) if decision.fraction is not None else None,
            "explanation": " ".join(decision.explanation),
            "price": str(price),
        }

    @staticmethod
    def _latest_trend(session: Session, symbol: str) -> bool | None:
        """1h EMA20 above EMA50? None when there is not enough history."""
        from app.indicators.engine import indicator_engine

        frame = candle_store.load_frame(session, symbol, Timeframe.H1, limit=120)
        if frame.empty or len(frame) < 60:
            return None
        snapshot = indicator_engine.compute(frame, Timeframe.H1)
        if snapshot.ema20 is None or snapshot.ema50 is None:
            return None
        return snapshot.ema_stack_bullish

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

        # Capital, risk limits and requested amounts are denominated in THB.
        # Until explicit FX conversion exists, approving that THB number for a
        # USDT market would let the executor interpret it as USDT.
        thb_candidates: list[tuple[Any, int]] = []
        unsupported_candidates: list[tuple[Any, int, str]] = []
        for signal, signal_id in candidates:
            _base, quote_asset = exchange_symbols.split(signal.symbol)
            if quote_asset == "THB":
                thb_candidates.append((signal, signal_id))
            else:
                unsupported_candidates.append((signal, signal_id, quote_asset))

        for signal, signal_id, quote_asset in unsupported_candidates:
            await self._record_pre_risk_rejection(
                signal,
                signal_id,
                portfolio,
                settings,
                RiskReasonCode.QUOTE_CURRENCY_UNSUPPORTED,
                f"{signal.symbol} is quoted in {quote_asset}, but bot capital and risk limits "
                "are denominated in THB. Automatic quote conversion is not implemented, so "
                "this candidate cannot be sized safely.",
                policy=PolicyContext(
                    mode=resolve_policy(
                        self._mode, settings, live_allowed=env.adaptive_policy_live_allowed
                    ),
                    inputs={"capital_quote_asset": "THB", "market_quote_asset": quote_asset},
                ),
                decision_stage="POSITION_SIZING",
                sizing_attempted=False,
            )

        candidates = thb_candidates
        if not candidates:
            return []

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
            modifiers = advice.reasoning[1:-1]
            formula = advice.reasoning[0] if advice.reasoning else "Configured allocation ceiling."
            why = (
                f"Allocation ceiling {advice.recommended_deployable_capital:,.2f} THB; "
                f"currently deployed cost basis {advice.currently_deployed:,.2f} THB; "
                f"remaining headroom {advice.remaining_headroom:,.2f} THB. {formula}"
            )
            if modifiers:
                why += " " + " ".join(modifiers)
            for signal, signal_id in candidates:
                await self._record_pre_risk_rejection(
                    signal, signal_id, portfolio, settings,
                    RiskReasonCode.ALLOCATION_EXHAUSTED,
                    f"The Allocation Advisor blocks further deployment. {why}",
                    policy=PolicyContext(
                        mode=resolve_policy(
                            self._mode, settings, live_allowed=env.adaptive_policy_live_allowed
                        ),
                        inputs={"allocation_advice": advice.to_dict()},
                    ),
                    decision_stage="POSITION_SIZING",
                    sizing_attempted=False,
                )
            return []

        # The wallet balance is a hard input: unknown means we do not trade.
        wallet_available = await self._executor.available_quote_balance("THB")
        wallet_known = wallet_available is not None

        manager = self.order_manager(settings)
        placed: list[dict[str, Any]] = []
        headroom = advice.remaining_headroom
        # LIVE resolves to LEGACY unless the environment switch AND the setting allow it.
        policy = resolve_policy(self._mode, settings, live_allowed=env.adaptive_policy_live_allowed)

        for signal, signal_id in sorted(candidates, key=lambda pair: pair[0].score, reverse=True):
            if headroom <= 0:
                break
            symbol = signal.symbol
            override = overrides.get(symbol, {})

            # LEGACY needs the strategy's stop; adaptive policies compute their own.
            if signal.price is None or (policy is PolicyMode.LEGACY and signal.suggested_stop is None):
                await self._record_pre_risk_rejection(
                    signal, signal_id, portfolio, settings,
                    RiskReasonCode.STOP_INVALID,
                    "No price or no valid stop-loss was available for this candidate; "
                    "a position without a defined exit is not permitted.",
                    policy=PolicyContext(mode=policy),
                )
                continue

            def _context(session: Session, sym_: str = symbol) -> dict[str, Any]:
                daily = pnl.daily_state(session, self._mode)
                freshness = self._market_data.assess_freshness(
                    session, sym_, max_age_seconds=settings.market_data_max_age_seconds
                )
                state = bot_state.get_state(session)
                active = settings_service.get_active_row(session)
                return {
                    "equity": equity.refresh(session, self._mode, settings),
                    "rules": market_rules.load(session, sym_),
                    "settings_version": active.version if active else None,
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

            # Exchange validity (every policy): an inactive or frozen market, or
            # unknown order rules in LIVE, means no new position.
            rules_gate, exchange_min = market_rules.entry_gate(ctx["rules"], self._mode, settings)
            if not rules_gate.ok:
                await self._record_pre_risk_rejection(
                    signal, signal_id, portfolio, settings,
                    rules_gate.code or RiskReasonCode.PRECISION_UNAVAILABLE, rules_gate.message,
                    policy=PolicyContext(mode=policy, inputs={"market_rules": rules_gate.inputs}),
                    context=ctx, ticker=ticker,
                )
                continue

            indicators = signal.indicators or {}
            m15, h1, m5 = indicators.get("15m", {}), indicators.get("1h", {}), indicators.get("5m", {})
            change_24h = ticker.percent_change_24h if ticker else None
            policy_ctx = PolicyContext(mode=policy, btc_regime=scan.regime.label)
            enforced_gates: list[GateResult] = []
            advisory_gates: list[GateResult] = []
            plan: EntryPlan | None = None

            if policy is PolicyMode.LEGACY:
                # Pre-existing sizing, unchanged.
                sizing = size_position(
                    settings,
                    score=signal.score,
                    entry_price=signal.price,
                    stop_price=signal.suggested_stop,
                    available_capital=min(headroom, settings.allocated_capital_thb - ctx["deployed"]),
                    max_position_override=override.get("max_position"),
                )
                if sizing.quote_amount <= 0:
                    await self._record_pre_risk_rejection(
                        signal, signal_id, portfolio, settings,
                        RiskReasonCode.BELOW_MIN_POSITION,
                        " ".join(sizing.reasoning) or "Position sizing produced no tradable size.",
                        policy=policy_ctx,
                        decision_stage="POSITION_SIZING",
                        context=ctx, ticker=ticker,
                    )
                    continue
                # Hard vetoes are evaluated for legacy too, but only recorded as
                # advisory unless the operator opted in to enforcing them.
                legacy_gates = [
                    gates.btc_crash(scan.regime.label, scan.regime.btc_momentum_pct, settings.entry_gates),
                    gates.abnormal_pump(
                        momentum_pct_3_5m=m5.get("momentum_pct_3"), atr_pct_5m=m5.get("atr_pct"),
                        change_24h_pct=change_24h, cfg=settings.entry_gates,
                    ),
                ]
                if settings.legacy_enforce_entry_gates:
                    enforced_gates = legacy_gates
                else:
                    advisory_gates = legacy_gates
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
            else:
                view = ctx["equity"]
                if settings.risk_basis is RiskBasis.EQUITY:
                    basis_value = min(view.equity, settings.max_bot_capital_thb)
                else:
                    basis_value = settings.allocated_capital_thb
                caps: dict[str, Decimal] = {
                    "max_position": override.get("max_position") or settings.max_position_thb,
                    "allocation_headroom": min(headroom, settings.allocated_capital_thb - ctx["deployed"]),
                    "exposure_headroom": settings.max_portfolio_exposure_thb - ctx["exposure"],
                }
                if wallet_available is not None:
                    caps["wallet_after_fee"] = max_buy_commitment(
                        wallet_available, settings.trading_fee_rate, self._mode
                    )
                if liquidity is not None and liquidity > 0:
                    caps["orderbook_participation"] = (
                        liquidity * settings.max_orderbook_participation_pct / Decimal("100")
                    )
                daily = ctx["daily"]
                plan = plan_entry(
                    policy,
                    EntryInputs(
                        symbol=symbol,
                        reference=signal.price,
                        data_fresh=ctx["freshness"].fresh,
                        spread_pct=ticker.spread_pct if ticker else None,
                        change_24h_pct=change_24h,
                        atr=m15.get("atr14"),
                        atr_ratio_100=m15.get("atr_ratio_100"),
                        wick_ratio_20=m15.get("wick_ratio_20"),
                        atr_age_seconds=m15.get("age_seconds"),
                        support_15m=m15.get("support"),
                        resistance_1h=h1.get("resistance"),
                        momentum_pct_3_5m=m5.get("momentum_pct_3"),
                        atr_pct_5m=m5.get("atr_pct"),
                        btc_regime=scan.regime.label,
                        btc_momentum_pct=scan.regime.btc_momentum_pct,
                        drawdown=view.drawdown,
                        basis_value=basis_value,
                        remaining_daily_loss_budget=(
                            settings.daily_max_loss_thb + min(Decimal("0"), daily.realized_net_pnl)
                        ),
                        caps=caps,
                        exchange_min_order_thb=exchange_min,
                    ),
                    settings,
                )
                policy_ctx = _policy_context(plan, policy, settings, basis_value)
                if not plan.ok:
                    await self._record_pre_risk_rejection(
                        signal, signal_id, portfolio, settings,
                        plan.reject_code or RiskReasonCode.RISK_EVALUATION_ERROR,
                        plan.reject_message or "The adaptive policy could not produce a safe plan.",
                        policy=policy_ctx,
                        decision_stage="POSITION_SIZING" if plan.sizing is not None else "STRATEGY",
                        context=ctx, ticker=ticker,
                    )
                    continue
                enforced_gates = plan.gates
                sized = plan.sizing
                proposal = TradeProposal(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    mode=self._mode,
                    strategy=signal.strategy,
                    reference_price=signal.price,
                    proposed_quote_amount=sized.notional,
                    stop_price=plan.stop,
                    take_profit_price=plan.target,
                    signal=signal,
                    signal_id=signal_id,
                    max_position_override=override.get("max_position"),
                    min_score_override=override.get("min_score"),
                    policy_mode=policy,
                    risk_budget_thb=sized.risk_budget,
                    loss_fraction=sized.loss.loss_fraction if sized.loss else None,
                )
            proposal.settings_version = ctx["settings_version"]
            policy_ctx.inputs.setdefault("market_rules", ctx["rules"].to_dict())
            proposal.risk_plan = _risk_plan(policy, settings, ctx["settings_version"], plan)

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
                drawdown=ctx["equity"].drawdown,
            )
            quality = MarketQuality(
                data_fresh=ctx["freshness"].fresh,
                data_age_seconds=ctx["freshness"].candle_age_seconds,
                spread_pct=ticker.spread_pct if ticker else None,
                quote_volume_24h=ticker.quote_volume_24h if ticker else None,
                orderbook_liquidity_thb=liquidity,
                stale_reasons=ctx["freshness"].reasons,
                gates=enforced_gates,
                advisory_gates=advisory_gates,
            )

            decision = risk_manager.evaluate_entry(proposal, portfolio_snapshot, quality, settings)

            def _persist_decision(
                session: Session,
                p: TradeProposal = proposal,
                d: RiskDecision = decision,
                ps: PortfolioSnapshot = portfolio_snapshot,
                q: MarketQuality = quality,
                c: dict[str, Any] = ctx,
                pc: PolicyContext = policy_ctx,
            ) -> int:
                audit_decision(session, p, d)
                row = risk_decisions.record(
                    session,
                    mode=self._mode,
                    proposal=p,
                    decision=d,
                    portfolio=ps,
                    quality=q,
                    settings_version=c["settings_version"],
                    equity=c["equity"].equity,
                    high_water_mark=c["equity"].high_water_mark,
                    policy=pc,
                    settings=settings,
                )
                return row.id

            proposal.risk_decision_id = await run_db(_persist_decision)

            if not decision.approved:
                await run_db(
                    lambda s, sid=signal_id, d=decision: _mark_signal_rejected(s, sid, d.rejections)
                )
                continue

            try:
                outcome = await manager.open_position(proposal, decision, settings)
            except (LiveTradingNotAllowedError, LockUnavailableError, DuplicateOrderError) as exc:
                logger.error("engine.entry_blocked", extra={"symbol": symbol, "detail": exc.message})
                code = ("DUPLICATE_ORDER" if isinstance(exc, DuplicateOrderError) else
                        "LOCK_UNAVAILABLE" if isinstance(exc, LockUnavailableError) else "LIVE_GUARD")
                await run_db(lambda s, sid=signal_id, c=code, m=exc.message:
                             _mark_execution_blocked(s, sid, c, m))
                continue
            except TradingError as exc:
                logger.error("engine.entry_failed", extra={"symbol": symbol, "detail": exc.message})
                await run_db(lambda s, sid=signal_id:
                             _mark_execution_blocked(s, sid, "ORDER_MANAGER_ERROR",
                                                     "Order Manager could not complete this entry; inspect order history."))
                continue

            placed.append(outcome.to_dict())
            if outcome.filled_quote_amount > 0:
                headroom -= outcome.filled_quote_amount

        return placed

    async def _record_pre_risk_rejection(
        self,
        signal,  # noqa: ANN001 - StrategySignal
        signal_id: int,
        portfolio: dict[str, Any],
        settings: TradingSettings,
        code: RiskReasonCode,
        message: str,
        *,
        policy: PolicyContext | None = None,
        decision_stage: str = "STRATEGY",
        sizing_attempted: bool | None = None,
        context: dict[str, Any] | None = None,
        ticker: Any | None = None,
    ) -> None:
        """Record a candidate that was stopped before the risk manager ran.

        Purely for auditability: the candidate was already not going to be
        traded. Makes "why didn't the bot buy this?" answerable.
        """
        proposal = TradeProposal(
            symbol=signal.symbol,
            side=OrderSide.BUY,
            mode=self._mode,
            strategy=signal.strategy,
            reference_price=signal.price or Decimal("0"),
            proposed_quote_amount=Decimal("0"),
            stop_price=signal.suggested_stop,
            take_profit_price=signal.suggested_take_profit,
            signal=signal,
            signal_id=signal_id,
        )
        decision = RiskDecision(
            approved=False,
            approved_quote_amount=Decimal("0"),
            rejections=[message],
            reasons=[{"code": code.value, "kind": "rejection", "message": message}],
            stop_price=signal.suggested_stop,
            take_profit_price=signal.suggested_take_profit,
            reward_risk=signal.reward_risk,
        )
        symbol_positions_known = context is not None
        context = context or portfolio
        policy = policy or PolicyContext()
        policy.inputs = {**policy.inputs, "symbol_positions_known": symbol_positions_known}
        snapshot = PortfolioSnapshot(
            allocated_capital=settings.allocated_capital_thb,
            deployed_capital=context["deployed"],
            gross_exposure=context["exposure"],
            open_position_count=context["open_count"],
            positions_for_symbol=context.get("symbol_count", 0),
            daily=context["daily"],
            wallet_quote_available=None,
        )
        freshness = context.get("freshness")
        quality = MarketQuality(
            data_fresh=freshness.fresh if freshness else True,
            data_age_seconds=freshness.candle_age_seconds if freshness else None,
            spread_pct=ticker.spread_pct if ticker else signal.spread_pct,
            quote_volume_24h=ticker.quote_volume_24h if ticker else None,
        )

        def _persist(session: Session) -> None:
            active = settings_service.get_active_row(session)
            view = equity.refresh(session, self._mode, settings)
            decision.drawdown = view.drawdown
            risk_decisions.record(
                session,
                mode=self._mode,
                proposal=proposal,
                decision=decision,
                portfolio=snapshot,
                quality=quality,
                settings_version=active.version if active else None,
                equity=view.equity,
                high_water_mark=view.high_water_mark,
                policy=policy,
                settings=settings,
                decision_stage=decision_stage,
                sizing_attempted=sizing_attempted,
            )
            _mark_signal_rejected(session, signal_id, [message])

        try:
            await run_db(_persist)
        except Exception:  # noqa: BLE001 - audit only; the candidate is not traded either way
            logger.exception("engine.pre_risk_record_failed", extra={"symbol": signal.symbol})


def _legacy_settings_for(position, settings: TradingSettings) -> TradingSettings:  # noqa: ANN001
    """Settings a LEGACY position is managed with.

    Positions opened since the risk-plan snapshot carry their own exit config;
    older positions (no snapshot) keep using current settings, as before.
    """
    legacy = (position.risk_plan or {}).get("legacy")
    if not legacy:
        return settings
    return settings.model_copy(
        update={
            "take_profit": TakeProfitConfig.model_validate(legacy["take_profit"]),
            "trailing_stop": TrailingStopConfig.model_validate(legacy["trailing_stop"]),
            "trading_fee_rate": Decimal(legacy["trading_fee_rate"]),
        }
    )


def _risk_plan(
    policy: PolicyMode,
    settings: TradingSettings,
    settings_version: int | None,
    plan: EntryPlan | None,
) -> dict[str, Any]:
    """Immutable per-position snapshot of the exit/risk configuration at entry."""
    if policy is PolicyMode.LEGACY or plan is None:
        return {
            "policy_mode": PolicyMode.LEGACY.value,
            "settings_version": settings_version,
            "legacy": {
                "take_profit": settings.take_profit.model_dump(mode="json"),
                "trailing_stop": settings.trailing_stop.model_dump(mode="json"),
                "trading_fee_rate": str(settings.trading_fee_rate),
            },
        }
    sizing = plan.sizing
    return {
        "policy_mode": policy.value,
        "policy_version": plan.version,
        "settings_version": settings_version,
        "profile": plan.profile.to_dict() if plan.profile else None,
        "regime": plan.regime,
        "atr_at_entry": str(plan.atr) if plan.atr is not None else None,
        "stop_method": plan.stop_method,
        "initial_stop": str(plan.stop),
        "reference_target": str(plan.target) if plan.target is not None else None,
        "reward_risk": str(plan.reward_risk) if plan.reward_risk is not None else None,
        "risk_budget": str(sizing.risk_budget) if sizing else None,
        "effective_risk_pct": str(sizing.effective_risk_pct) if sizing else None,
        "expected_max_loss": str(sizing.expected_max_loss) if sizing else None,
        "round_trip_cost_rate": str(settings.trading_fee_rate * 2 + settings.estimated_slippage_rate * 2),
    }


def _policy_context(
    plan: EntryPlan, policy: PolicyMode, settings: TradingSettings, basis_value: Decimal
) -> PolicyContext:
    """Everything AUTO/MANUAL chose and why, for the immutable decision row."""
    sizing = plan.sizing
    profile = plan.profile
    return PolicyContext(
        mode=policy,
        version=plan.version,
        volatility_regime=plan.regime,
        inputs=plan.inputs | {"reasons": plan.reasons},
        profile=profile.to_dict() if profile else {},
        volatility_multiplier=plan.volatility_multiplier,
        btc_regime=plan.inputs.get("btc", {}).get("btc_regime"),
        btc_multiplier=plan.btc_multiplier,
        atr=plan.atr,
        atr_pct=plan.atr_pct,
        atr_stop_multiplier=profile.atr_stop_multiplier if profile else None,
        atr_trail_multiplier=profile.atr_trail_multiplier if profile else None,
        stop_method=plan.stop_method,
        risk_basis=settings.risk_basis.value,
        risk_basis_value=basis_value,
        base_risk_pct=settings.max_risk_per_trade_pct,
        effective_risk_pct=sizing.effective_risk_pct if sizing else None,
        approved_qty=sizing.base_qty_estimate if sizing and sizing.ok else None,
        expected_max_loss=sizing.expected_max_loss if sizing and sizing.ok else None,
        estimated_fees=sizing.estimated_fees if sizing and sizing.ok else None,
        estimated_slippage=sizing.estimated_slippage if sizing and sizing.ok else None,
    )


def _mark_signal_rejected(session: Session, signal_id: int, reasons: list[str]) -> None:
    row = session.get(Signal, signal_id)
    if row is not None:
        row.rejection_reason = " | ".join(reasons)[:4000]


def _mark_execution_blocked(session: Session, signal_id: int, code: str, message: str) -> None:
    row = session.get(Signal, signal_id)
    if row is not None:
        row.rejection_reason = message[:4000]
        row.components = {**(row.components or {}), "pipeline_block": {
            "stage": "ORDER_MANAGER", "code": code, "message": message[:4000],
        }}


engine = TradingEngine()
