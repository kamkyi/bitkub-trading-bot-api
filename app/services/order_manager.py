"""Order Manager — executes an already-authorised trade intent.

It does not decide *whether* to trade. By the time a method here is called, the
risk manager has already returned ``approved=True``. What this module owns is
making the execution *safe and exactly-once*:

* a per-symbol distributed lock, so two workers cannot buy the same coin at once;
* an idempotency key with a Redis fast path and a database unique constraint as
  the durable backstop, so a duplicated signal cannot place a second order;
* persistence of actual fills — positions always reflect what filled, never what
  was requested;
* a hard refusal to sell more base currency than the position holds.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.enums import (
    AuditEvent,
    ExitPolicy,
    ExitReason,
    ExitStage,
    OrderErrorCode,
    OrderSide,
    OrderStatus,
    OrderType,
    PolicyMode,
    PositionStatus,
    Severity,
    TradingMode,
)
from app.core.errors import (
    DuplicateOrderError,
    InsufficientBalanceError,
    LiveTradingNotAllowedError,
    TradingError,
)
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Order, OrderFill, Position, Trade
from app.db.session import run_db
from app.exchanges.bitkub import symbols as sym
from app.schemas.trading_settings import TradingSettings
from app.services import audit, market_rules, order_state, pnl, pre_trade_check
from app.services.cache import cache
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.fees import ZERO, compute_trade_pnl, q_down, q_money
from app.services.risk_manager import RiskDecision, TradeProposal, risk_manager
from app.services.risk_policy.precision import round_sell_qty

logger = get_logger(__name__)

SYMBOL_LOCK_TIMEOUT = 45.0
SYMBOL_LOCK_WAIT = 8.0


@dataclass(slots=True)
class OrderOutcome:
    order_id: int | None
    position_id: int | None
    status: OrderStatus
    filled_base_qty: Decimal
    filled_quote_amount: Decimal
    message: str
    requires_reconciliation: bool = False
    error_code: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "position_id": self.position_id,
            "status": self.status.value,
            "filled_base_qty": str(self.filled_base_qty),
            "filled_quote_amount": str(self.filled_quote_amount),
            "message": self.message,
            "requires_reconciliation": self.requires_reconciliation,
            "error_code": self.error_code,
        }


def entry_idempotency_key(mode: TradingMode, symbol: str, signal_id: int | None) -> str:
    if signal_id is not None:
        return f"entry:{mode.value}:{symbol}:sig{signal_id}"
    bucket = int(datetime.now(UTC).timestamp() // 300)  # 5-minute bucket
    return f"entry:{mode.value}:{symbol}:t{bucket}"


def exit_idempotency_key(mode: TradingMode, position_id: int, reason: str, sequence: int) -> str:
    """Deterministic per exit attempt. ``sequence`` is the number of exit orders
    this position already has, so a new key exists only after the previous
    exit order is known to be finished."""
    return f"exit:{mode.value}:pos{position_id}:{reason}:n{sequence}"


class OrderManager:
    def __init__(
        self,
        executor: OrderExecutionService,
        mode: TradingMode,
        quote_source: pre_trade_check.QuoteSource | None = None,
    ) -> None:
        self._executor = executor
        self._mode = mode
        # Live quotes for the pre-trade check. Without one, entries fail closed.
        self._quotes = quote_source

    @property
    def mode(self) -> TradingMode:
        return self._mode

    @property
    def executor(self) -> OrderExecutionService:
        return self._executor

    # -- entries -------------------------------------------------------------

    async def open_position(
        self,
        proposal: TradeProposal,
        decision: RiskDecision,
        settings: TradingSettings,
    ) -> OrderOutcome:
        """Place an authorised entry. Refuses to run without an approval."""
        if not decision.approved or decision.approved_quote_amount <= 0:
            raise TradingError(
                "open_position was called without an approved risk decision. Refusing.",
                details={"symbol": proposal.symbol},
            )

        symbol = sym.normalize(proposal.symbol)
        _base_asset, quote_asset = sym.split(symbol)
        if quote_asset != "THB":
            raise TradingError(
                f"{symbol} is quoted in {quote_asset}; approved entry amounts are denominated in THB "
                "and cannot be submitted without explicit currency conversion.",
                details={
                    "symbol": symbol,
                    "capital_quote_asset": "THB",
                    "market_quote_asset": quote_asset,
                },
            )
        idem_key = entry_idempotency_key(self._mode, symbol, proposal.signal_id)
        client_order_id = f"bkb-{uuid.uuid4().hex[:20]}"

        # Redis is the fast duplicate check; the DB constraint below is the
        # authoritative one, so a Redis outage cannot admit a duplicate order.
        first_claim = await cache.claim_idempotency_key(idem_key)
        if not first_claim:
            logger.warning("order.duplicate_suppressed", extra={"symbol": symbol, "key": idem_key})
            raise DuplicateOrderError(
                f"An entry for {symbol} with the same intent was already submitted.",
                details={"idempotency_key": idem_key},
            )

        # required=True: no lock => no order. Redis down means we do not trade.
        async with cache.lock(
            f"symbol:{symbol}", timeout=SYMBOL_LOCK_TIMEOUT, wait=SYMBOL_LOCK_WAIT, required=True
        ):
            try:
                order_id = await self._create_order_row(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    intent="ENTRY",
                    idem_key=idem_key,
                    client_order_id=client_order_id,
                    quote_amount=decision.approved_quote_amount,
                    base_qty=None,
                    reference_price=proposal.reference_price,
                    strategy=proposal.strategy,
                    signal_id=proposal.signal_id,
                    reason="ENTRY",
                    risk_decision_id=proposal.risk_decision_id,
                    settings_version=proposal.settings_version,
                )
            except DuplicateOrderError:
                await cache.release_idempotency_key(idem_key)
                raise

            # ---- re-validate everything immediately before sending ----------
            wallet = await self._executor.available_quote_balance("THB")
            ticker = self._quotes.get_cached_ticker(symbol) if self._quotes is not None else None

            def _check(session: Session) -> pre_trade_check.PreTradeResult:
                return pre_trade_check.check_entry(
                    session,
                    mode=self._mode,
                    executor_mode=self._executor.mode,
                    symbol=symbol,
                    approved_quote=decision.approved_quote_amount,
                    reference_price=proposal.reference_price,
                    stop_price=decision.stop_price,
                    risk_budget=decision.risk_budget_thb,
                    policy_mode=proposal.policy_mode,
                    decided_at=proposal.decided_at,
                    ticker=ticker,
                    wallet_available=wallet,
                    settings=settings,
                    exclude_order_id=order_id,
                )

            check = await run_db(_check)
            if not check.ok:
                await self._close_order(
                    order_id, OrderStatus.FAILED, check.message, error_code=check.code,
                    detail_data={"pre_trade_checks": check.checks},
                )
                await cache.release_idempotency_key(idem_key)
                logger.warning(
                    "order.pre_trade_refused",
                    extra={"symbol": symbol, "code": check.code.value if check.code else None},
                )
                return OrderOutcome(
                    order_id=order_id, position_id=None, status=OrderStatus.FAILED,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message=f"Order not sent: {check.message}",
                    error_code=check.code.value if check.code else None,
                )

            quote_amount = check.quote_amount or ZERO
            await self._submit(order_id, quote_amount=quote_amount, base_qty=None)

            request = ExecutionRequest(
                symbol=symbol,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                client_order_id=client_order_id,
                reference_price=proposal.reference_price,
                quote_amount=quote_amount,
            )

            try:
                result = await self._executor.execute(request)
            except LiveTradingNotAllowedError as exc:
                await self._close_order(
                    order_id, OrderStatus.FAILED, f"Live trading guard refused: {exc.message}",
                    error_code=OrderErrorCode.GUARD_REFUSED,
                )
                await cache.release_idempotency_key(idem_key)
                raise
            except InsufficientBalanceError as exc:
                # A definitive refusal: nothing executed.
                await self._close_order(
                    order_id, OrderStatus.REJECTED, exc.message,
                    error_code=OrderErrorCode.INSUFFICIENT_BALANCE,
                )
                await cache.release_idempotency_key(idem_key)
                return OrderOutcome(
                    order_id=order_id, position_id=None, status=OrderStatus.REJECTED,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message="Order rejected: insufficient balance.",
                    error_code=OrderErrorCode.INSUFFICIENT_BALANCE.value,
                )
            except Exception as exc:  # noqa: BLE001
                # We do not know whether the order reached the exchange. It is
                # UNKNOWN, the key stays claimed, and nothing more is sent for
                # this symbol until reconciliation resolves it.
                logger.exception("order.execution_error", extra={"symbol": symbol})
                await self._mark_unknown(order_id, f"{type(exc).__name__}: {exc}")
                raise TradingError(
                    f"Order outcome unknown for {symbol}: {type(exc).__name__}; reconciling before any retry.",
                    details={"symbol": symbol, "order_id": order_id},
                ) from exc

            outcome = await self._settle_entry(order_id, symbol, proposal, decision, result, settings)
            if not result.any_fill and not result.requires_reconciliation:
                await cache.release_idempotency_key(idem_key)
            return outcome

    # -- exits ---------------------------------------------------------------

    async def close_position(
        self,
        position_id: int,
        *,
        reason: ExitReason,
        settings: TradingSettings,
        fraction: Decimal | None = None,
        reference_price: Decimal | None = None,
    ) -> OrderOutcome:
        """Sell all or part of a position.

        ``fraction`` of ``None`` means "close everything". The quantity sold is
        always re-read inside the lock, so a concurrent partial exit cannot lead
        to selling more than is held.
        """

        def _load(session: Session) -> dict[str, Any] | None:
            position = session.get(Position, position_id)
            if position is None or not position.is_open:
                return None
            prior_exits = session.execute(
                select(func.count(Order.id)).where(
                    Order.position_id == position_id, Order.intent == "EXIT"
                )
            ).scalar_one()
            return {
                "symbol": position.symbol,
                "base_qty": position.base_qty,
                "mode": position.mode,
                "strategy": position.strategy,
                "prior_exits": int(prior_exits),
                "base_scale": market_rules.load(session, position.symbol).base_scale,
            }

        info = await run_db(_load)
        if info is None:
            return OrderOutcome(
                order_id=None, position_id=position_id, status=OrderStatus.REJECTED,
                filled_base_qty=ZERO, filled_quote_amount=ZERO,
                message="Position is not open; nothing to close.",
            )

        symbol = info["symbol"]
        idem_key = exit_idempotency_key(self._mode, position_id, reason.value, info["prior_exits"])
        client_order_id = f"bkb-{uuid.uuid4().hex[:20]}"

        if not await cache.claim_idempotency_key(idem_key):
            raise DuplicateOrderError(
                f"An identical exit for position {position_id} was just submitted.",
                details={"idempotency_key": idem_key},
            )

        async with cache.lock(
            f"symbol:{symbol}", timeout=SYMBOL_LOCK_TIMEOUT, wait=SYMBOL_LOCK_WAIT, required=True
        ):
            # One live exit per position: while an exit is pending or its
            # outcome is unknown, no second sell is sent.
            def _pending(session: Session) -> Order | None:
                live = order_state.active_orders(
                    session, self._mode.value, intent="EXIT", position_id=position_id
                )
                return live[0] if live else None

            pending = await run_db(_pending)
            if pending is not None:
                await cache.release_idempotency_key(idem_key)
                raise DuplicateOrderError(
                    f"Position {position_id} already has a live exit order ({pending.status}); "
                    "no second exit until it resolves.",
                    details={"order_id": pending.id, "status": pending.status},
                )

            # Re-read holdings inside the lock — this is the double-sell guard.
            def _current(session: Session) -> Decimal:
                position = session.get(Position, position_id)
                return position.base_qty if position and position.is_open else ZERO

            held = await run_db(_current)
            requested = round_sell_qty(
                q_down(held if fraction is None else held * fraction), info["base_scale"]
            )

            exit_decision = risk_manager.evaluate_exit(
                position_base_qty=held, requested_base_qty=requested, symbol=symbol
            )
            if not exit_decision.approved:
                await cache.release_idempotency_key(idem_key)
                return OrderOutcome(
                    order_id=None, position_id=position_id, status=OrderStatus.REJECTED,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message="Exit rejected: " + " ".join(exit_decision.rejections),
                )

            ref_price = reference_price or ZERO
            order_id = await self._create_order_row(
                symbol=symbol,
                side=OrderSide.SELL,
                intent="EXIT",
                idem_key=idem_key,
                client_order_id=client_order_id,
                quote_amount=None,
                base_qty=requested,
                reference_price=ref_price,
                strategy=info["strategy"],
                signal_id=None,
                reason=reason.value,
                position_id=position_id,
            )
            await self._submit(order_id, quote_amount=None, base_qty=requested)

            request = ExecutionRequest(
                symbol=symbol,
                side=OrderSide.SELL,
                order_type=OrderType.MARKET,
                client_order_id=client_order_id,
                reference_price=ref_price,
                base_qty=requested,
            )

            try:
                result = await self._executor.execute(request)
            except LiveTradingNotAllowedError as exc:
                await self._close_order(
                    order_id, OrderStatus.FAILED, f"Live trading guard refused: {exc.message}",
                    error_code=OrderErrorCode.GUARD_REFUSED,
                )
                await cache.release_idempotency_key(idem_key)
                raise
            except InsufficientBalanceError as exc:
                await self._close_order(
                    order_id, OrderStatus.REJECTED, exc.message,
                    error_code=OrderErrorCode.INSUFFICIENT_BALANCE,
                )
                raise TradingError(
                    f"Exit for {symbol} was rejected: insufficient balance.",
                    details={"symbol": symbol, "position_id": position_id},
                ) from exc
            except Exception as exc:  # noqa: BLE001
                logger.exception("order.exit_execution_error", extra={"symbol": symbol})
                await self._mark_unknown(order_id, f"{type(exc).__name__}: {exc}")
                raise TradingError(
                    f"Exit outcome unknown for {symbol}: {type(exc).__name__}; reconciling before any retry.",
                    details={"symbol": symbol, "position_id": position_id},
                ) from exc

            return await self._settle_exit(order_id, position_id, reason, result, settings)

    # -- persistence ---------------------------------------------------------

    async def _create_order_row(
        self,
        *,
        symbol: str,
        side: OrderSide,
        intent: str,
        idem_key: str,
        client_order_id: str,
        quote_amount: Decimal | None,
        base_qty: Decimal | None,
        reference_price: Decimal,
        strategy: str | None,
        signal_id: int | None,
        reason: str,
        position_id: int | None = None,
        risk_decision_id: int | None = None,
        settings_version: int | None = None,
    ) -> int:
        """Persist the order as NEW. Nothing is sent until :meth:`_submit`."""

        def _create(session: Session) -> int:
            order = Order(
                client_order_id=client_order_id,
                idempotency_key=idem_key,
                symbol=symbol,
                side=side.value,
                order_type=OrderType.MARKET.value,
                mode=self._mode.value,
                status=OrderStatus.NEW.value,
                requested_quote_amount=quote_amount,
                requested_base_qty=base_qty,
                reference_price=reference_price,
                strategy=strategy,
                signal_id=signal_id,
                position_id=position_id,
                intent=intent,
                reason=reason,
                risk_decision_id=risk_decision_id,
                settings_version=settings_version,
            )
            session.add(order)
            try:
                session.flush()
            except IntegrityError as exc:
                session.rollback()
                raise DuplicateOrderError(
                    "An order with this idempotency key already exists, or the symbol already "
                    "has a live entry order; refusing to duplicate.",
                    details={"idempotency_key": idem_key, "symbol": symbol},
                ) from exc
            order_state.record_created(session, order, detail=f"{intent} {reason}")
            return order.id

        return await run_db(_create)

    async def _submit(
        self, order_id: int, *, quote_amount: Decimal | None, base_qty: Decimal | None
    ) -> None:
        """NEW -> SUBMITTED with the exact (rounded) amount about to be sent."""

        def _do(session: Session) -> None:
            order = session.get(Order, order_id)
            assert order is not None
            if quote_amount is not None:
                order.requested_quote_amount = quote_amount
            if base_qty is not None:
                order.requested_base_qty = base_qty
            order_state.transition(session, order, OrderStatus.SUBMITTED)
            audit.record(
                session,
                AuditEvent.ORDER_SUBMITTED,
                f"{order.side.upper()} {order.intent} order submitted for {order.symbol}.",
                actor="system:order_manager",
                mode=order.mode,
                symbol=order.symbol,
                data={
                    "order_id": order.id,
                    "client_order_id": order.client_order_id,
                    "quote_amount": str(quote_amount) if quote_amount else None,
                    "base_qty": str(base_qty) if base_qty else None,
                    "reference_price": str(order.reference_price),
                    "reason": order.reason,
                    "risk_decision_id": order.risk_decision_id,
                    "settings_version": order.settings_version,
                },
            )

        await run_db(_do)

    async def _close_order(
        self,
        order_id: int,
        status: OrderStatus,
        error: str,
        *,
        error_code: OrderErrorCode | None,
        detail_data: dict[str, Any] | None = None,
    ) -> None:
        """Record a definitive failure (FAILED) or exchange refusal (REJECTED)."""

        def _do(session: Session) -> None:
            order = session.get(Order, order_id)
            if order is None:
                return
            order.error = error[:4000]
            order.error_code = error_code.value if error_code else None
            order_state.transition(
                session, order, status,
                reason_code=error_code.value if error_code else None, detail=error,
            )
            audit.record(
                session,
                AuditEvent.ORDER_STATE_CHANGE,
                f"Order {order.client_order_id} {status.value}: {error[:500]}",
                actor="system:order_manager",
                severity=Severity.WARNING,
                mode=order.mode,
                symbol=order.symbol,
                data={"order_id": order.id, "error_code": order.error_code, **(detail_data or {})},
            )

        await run_db(_do)

    async def _mark_unknown(self, order_id: int, error: str) -> None:
        """The order may or may not exist at the exchange. Block and reconcile."""

        def _do(session: Session) -> None:
            order = session.get(Order, order_id)
            if order is None:
                return
            order.error = error[:4000]
            order.error_code = OrderErrorCode.TIMEOUT_UNKNOWN.value
            order_state.transition(
                session, order, OrderStatus.UNKNOWN,
                reason_code=OrderErrorCode.TIMEOUT_UNKNOWN.value, detail=error,
            )
            from app.services import bot_state

            bot_state.get_state(session).reconciliation_required = True

        await run_db(_do)

    def _apply_result(self, session: Session, order: Order, result: ExecutionResult) -> OrderStatus:
        """Record what the executor reported and move the order to its state.

        * outcome uncertain (``requires_reconciliation``) -> UNKNOWN, or
          PARTIAL_FILL if some fill is confirmed; reconciliation is flagged;
        * a returned FAILED without uncertainty is a definitive refusal -> REJECTED;
        * a paper partial fill is final: the unfillable remainder is CANCELLED.
        """
        order.exchange_order_id = result.exchange_order_id or order.exchange_order_id
        order.filled_base_qty = result.filled_base_qty
        order.filled_quote_amount = result.filled_quote_amount
        order.avg_fill_price = result.avg_fill_price
        order.fee_paid = result.fee
        order.slippage_cost = result.slippage_cost
        order.raw_response = result.raw
        order.error = result.error

        if result.requires_reconciliation:
            target = OrderStatus.PARTIAL_FILL if result.any_fill else OrderStatus.UNKNOWN
            code = result.error_code or OrderErrorCode.TIMEOUT_UNKNOWN.value
        elif result.status is OrderStatus.FAILED:
            target, code = OrderStatus.REJECTED, result.error_code or OrderErrorCode.EXCHANGE_REJECTED.value
        else:
            target = result.status
            code = result.error_code
            if target is OrderStatus.REJECTED and code is None:
                code = OrderErrorCode.EXCHANGE_REJECTED.value
            if target is OrderStatus.PARTIAL_FILL:
                code = OrderErrorCode.PARTIAL_FILL.value
        order.error_code = code
        self._persist_fills(session, order, result)
        order_state.transition(session, order, target, reason_code=code, detail=result.error)

        if (
            target is OrderStatus.PARTIAL_FILL
            and not result.requires_reconciliation
            and self._executor.mode is TradingMode.PAPER
        ):
            order_state.transition(
                session, order, OrderStatus.CANCELLED, reason_code="REMAINDER_UNFILLED",
                detail="Simulated book liquidity exhausted; the unfilled remainder is cancelled.",
            )
            target = OrderStatus.CANCELLED

        if result.requires_reconciliation:
            from app.services import bot_state

            bot_state.get_state(session).reconciliation_required = True
        return target

    @staticmethod
    def _persist_fills(session: Session, order: Order, result: ExecutionResult) -> None:
        existing = {f.exchange_fill_id for f in order.fills}
        for fill in result.fills:
            if fill.fill_id in existing:
                continue
            session.add(
                OrderFill(
                    order_id=order.id,
                    exchange_fill_id=fill.fill_id,
                    price=fill.price,
                    base_qty=fill.base_qty,
                    quote_amount=fill.quote_amount,
                    fee=fill.fee,
                    is_maker=fill.is_maker,
                    filled_at=fill.filled_at,
                )
            )

    async def _settle_entry(
        self,
        order_id: int,
        symbol: str,
        proposal: TradeProposal,
        decision: RiskDecision,
        result: ExecutionResult,
        settings: TradingSettings,
    ) -> OrderOutcome:
        def _settle(session: Session) -> OrderOutcome:
            order = session.get(Order, order_id)
            assert order is not None
            final_status = self._apply_result(session, order, result)

            if not result.any_fill:
                audit.record(
                    session,
                    AuditEvent.ORDER_STATE_CHANGE,
                    f"Entry order for {symbol} did not fill ({final_status.value}).",
                    actor="system:order_manager",
                    severity=Severity.WARNING,
                    mode=self._mode.value,
                    symbol=symbol,
                    data={"error_code": order.error_code},
                )
                return OrderOutcome(
                    order_id=order.id, position_id=None, status=final_status,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message=result.error or "Order did not fill.",
                    requires_reconciliation=result.requires_reconciliation,
                    error_code=order.error_code,
                )

            # Position quantities always come from ACTUAL fills.
            avg_price = result.avg_fill_price or (
                result.filled_quote_amount / result.filled_base_qty
                if result.filled_base_qty > 0
                else proposal.reference_price
            )
            adaptive = proposal.policy_mode is not PolicyMode.LEGACY
            position = Position(
                symbol=symbol,
                mode=self._mode.value,
                status=PositionStatus.OPEN.value,
                strategy=proposal.strategy,
                entry_signal_id=proposal.signal_id,
                base_qty=result.filled_base_qty,
                initial_base_qty=result.filled_base_qty,
                avg_entry_price=avg_price,
                cost_basis=result.filled_quote_amount,
                entry_fees=result.fee,
                stop_price=decision.stop_price,
                initial_stop_price=decision.stop_price,
                # Adaptive positions have no fixed full take-profit: winners
                # trail. The reference target stays in the risk plan.
                take_profit_price=None if adaptive else decision.take_profit_price,
                trailing_high_price=avg_price,
                last_price=avg_price,
                last_price_at=utcnow(),
                risk_decision_id=order.risk_decision_id,
                settings_version=order.settings_version,
                exit_policy=ExitPolicy.ADAPTIVE.value if adaptive else ExitPolicy.LEGACY.value,
                exit_stage=ExitStage.INITIAL_RISK.value if adaptive else None,
                risk_plan=(
                    (proposal.risk_plan or {}) | {"entry_fill_price": str(avg_price)}
                    if proposal.risk_plan is not None else None
                ),
                meta={
                    "risk_decision": decision.to_dict(),
                    "requested_quote_amount": str(decision.approved_quote_amount),
                    "partial_entry": result.is_partial,
                },
            )
            session.add(position)
            session.flush()
            order.position_id = position.id

            if proposal.signal_id is not None:
                from app.db.models import Signal

                signal_row = session.get(Signal, proposal.signal_id)
                if signal_row is not None:
                    signal_row.acted_on = True

            audit.record(
                session,
                AuditEvent.POSITION_OPENED,
                (
                    f"Opened {symbol} position: {result.filled_base_qty} @ {avg_price} "
                    f"({result.filled_quote_amount:,.2f} THB"
                    + (", PARTIAL FILL)" if result.is_partial else ")")
                ),
                actor="system:order_manager",
                mode=self._mode.value,
                symbol=symbol,
                data={
                    "position_id": position.id,
                    "filled_base_qty": str(result.filled_base_qty),
                    "filled_quote_amount": str(result.filled_quote_amount),
                    "requested_quote_amount": str(decision.approved_quote_amount),
                    "avg_price": str(avg_price),
                    "fee": str(result.fee),
                    "stop_price": str(decision.stop_price) if decision.stop_price else None,
                    "partial": result.is_partial,
                },
            )
            return OrderOutcome(
                order_id=order.id,
                position_id=position.id,
                status=result.status,
                filled_base_qty=result.filled_base_qty,
                filled_quote_amount=result.filled_quote_amount,
                message=(
                    f"Partially filled {result.filled_quote_amount:,.2f} of "
                    f"{decision.approved_quote_amount:,.2f} THB."
                    if result.is_partial
                    else f"Filled {result.filled_quote_amount:,.2f} THB."
                ),
                requires_reconciliation=result.requires_reconciliation,
            )

        return await run_db(_settle)

    async def _settle_exit(
        self,
        order_id: int,
        position_id: int,
        reason: ExitReason,
        result: ExecutionResult,
        settings: TradingSettings,
    ) -> OrderOutcome:
        def _settle(session: Session) -> OrderOutcome:
            # P&L comes from the actual fill prices and fees returned by the
            # executor, not from a re-derived estimate.
            order = session.get(Order, order_id)
            position = session.get(Position, position_id)
            assert order is not None and position is not None

            final_status = self._apply_result(session, order, result)

            if not result.any_fill:
                return OrderOutcome(
                    order_id=order.id, position_id=position_id, status=final_status,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message=result.error or "Exit order did not fill.",
                    requires_reconciliation=result.requires_reconciliation,
                    error_code=order.error_code,
                )

            sold = result.filled_base_qty
            exit_price = result.avg_fill_price or (
                result.filled_quote_amount / sold if sold > 0 else position.avg_entry_price
            )
            _trade, fully_closed, trade_pnl = book_exit_fill(
                session, position,
                sold=sold, exit_price=exit_price, proceeds=result.filled_quote_amount,
                exit_fee=result.fee, slippage_cost=result.slippage_cost,
                reason=reason, settings=settings, mode=self._mode,
            )
            return OrderOutcome(
                order_id=order.id,
                position_id=position.id,
                status=result.status,
                filled_base_qty=sold,
                filled_quote_amount=result.filled_quote_amount,
                message=(
                    f"{'Closed' if fully_closed else 'Partially closed'} {position.symbol} "
                    f"for NET {trade_pnl.net_pnl:,.2f} THB."
                ),
                requires_reconciliation=result.requires_reconciliation,
            )

        return await run_db(_settle)


def book_exit_fill(
    session: Session,
    position: Position,
    *,
    sold: Decimal,
    exit_price: Decimal,
    proceeds: Decimal,
    exit_fee: Decimal,
    slippage_cost: Decimal,
    reason: ExitReason,
    settings: TradingSettings,
    mode: TradingMode,
    actor: str = "system:order_manager",
) -> tuple[Trade, bool, Any]:
    """Book an ACTUAL exit fill: reduce the position, record the trade and P&L.

    Shared by the normal exit path and by reconciliation (a sell that filled
    after its outcome was unknown), so both use exactly the same arithmetic.
    """
    # Entry fee attributable to the portion being closed.
    share = (sold / position.initial_base_qty) if position.initial_base_qty > 0 else Decimal("1")
    entry_fee_share = q_money(position.entry_fees * share)

    trade_pnl = compute_trade_pnl(
        base_qty=sold,
        entry_price=position.avg_entry_price,
        exit_price=exit_price,
        entry_fee=entry_fee_share,
        exit_fee=exit_fee,
        slippage_cost=slippage_cost,
    )

    position.base_qty = q_down(position.base_qty - sold)
    position.exit_fees = position.exit_fees + exit_fee
    position.realized_pnl = position.realized_pnl + trade_pnl.net_pnl
    position.realized_proceeds = position.realized_proceeds + proceeds
    position.last_price = exit_price
    position.last_price_at = utcnow()
    position.cost_basis = q_money(position.avg_entry_price * position.base_qty)

    fully_closed = position.base_qty <= Decimal("0.00000001")
    if fully_closed:
        position.base_qty = ZERO
        position.cost_basis = ZERO
        position.status = (
            PositionStatus.STOPPED_OUT.value
            if reason in {ExitReason.STOP_LOSS, ExitReason.TRAILING_STOP}
            else PositionStatus.CLOSED.value
        )
        position.closed_at = utcnow()
        position.exit_reason = reason.value
    else:
        position.status = PositionStatus.PARTIALLY_CLOSED.value
        if reason is ExitReason.PARTIAL_TAKE_PROFIT:
            position.partial_tp_taken = True

    # 1R = what this quantity would have lost at the initial stop.
    initial_risk: Decimal | None = None
    r_multiple: Decimal | None = None
    if position.initial_stop_price is not None and position.initial_stop_price < position.avg_entry_price:
        initial_risk = q_money((position.avg_entry_price - position.initial_stop_price) * sold)
        if initial_risk > 0:
            r_multiple = (trade_pnl.net_pnl / initial_risk).quantize(Decimal("0.0001"))

    opened_at = position.opened_at
    if opened_at.tzinfo is None:
        opened_at = opened_at.replace(tzinfo=UTC)
    closed_at = utcnow()
    trade = Trade(
        position_id=position.id,
        symbol=position.symbol,
        mode=position.mode,
        strategy=position.strategy,
        base_qty=sold,
        entry_price=position.avg_entry_price,
        exit_price=exit_price,
        gross_pnl=trade_pnl.gross_pnl,
        entry_fee=trade_pnl.entry_fee,
        exit_fee=trade_pnl.exit_fee,
        slippage_cost=trade_pnl.slippage_cost,
        net_pnl=trade_pnl.net_pnl,
        return_pct=trade_pnl.return_pct,
        opened_at=opened_at,
        closed_at=closed_at,
        hold_seconds=int((closed_at - opened_at).total_seconds()),
        exit_reason=reason.value,
        exit_policy=position.exit_policy or "LEGACY",
        initial_risk_thb=initial_risk,
        r_multiple=r_multiple,
    )
    session.add(trade)
    session.flush()

    pnl.apply_trade(session, trade, settings, mode)

    audit.record(
        session,
        AuditEvent.POSITION_CLOSED,
        (
            f"{'Closed' if fully_closed else 'Reduced'} {position.symbol}: sold {sold} @ "
            f"{exit_price} ({reason.value}), NET {trade_pnl.net_pnl:,.2f} THB."
        ),
        actor=actor,
        severity=Severity.INFO,
        mode=mode.value,
        symbol=position.symbol,
        data={
            "position_id": position.id,
            "trade_id": trade.id,
            "exit_reason": reason.value,
            "fully_closed": fully_closed,
            "r_multiple": str(r_multiple) if r_multiple is not None else None,
            **trade_pnl.as_dict(),
        },
    )
    return trade, fully_closed, trade_pnl


def settle_reconciled_fills(
    session: Session,
    order: Order,
    state: ExecutionResult,
    settings: TradingSettings,
    mode: TradingMode,
) -> list[str]:
    """Apply fills that reconciliation discovered at the exchange.

    Only the DELTA since what we had recorded is applied, so running
    reconciliation twice never double-books a fill. An entry that filled after
    its outcome was unknown becomes a managed position WITH a stop; an exit
    that filled reduces the position and books the trade.
    """
    actions: list[str] = []
    prev_base, prev_quote, prev_fee = order.filled_base_qty, order.filled_quote_amount, order.fee_paid
    new_base = state.filled_base_qty or ZERO
    delta_base = new_base - prev_base

    order.exchange_order_id = state.exchange_order_id or order.exchange_order_id
    order.filled_base_qty = max(prev_base, new_base)
    order.filled_quote_amount = max(prev_quote, state.filled_quote_amount or ZERO)
    order.fee_paid = max(prev_fee, state.fee or ZERO)
    if state.avg_fill_price is not None:
        order.avg_fill_price = state.avg_fill_price
    OrderManager._persist_fills(session, order, state)

    if delta_base <= 0:
        return actions
    delta_quote = (state.filled_quote_amount or ZERO) - prev_quote
    delta_fee = max(ZERO, (state.fee or ZERO) - prev_fee)
    price = delta_quote / delta_base if delta_quote > 0 else (state.avg_fill_price or order.reference_price)

    if order.intent == "ENTRY":
        position = session.get(Position, order.position_id) if order.position_id else None
        if position is None:
            stop, target, source = _stop_for_reconciled_entry(session, order, price, settings)
            plan = _plan_for_reconciled_entry(session, order, settings)
            adaptive = plan is not None
            position = Position(
                symbol=order.symbol, mode=mode.value, status=PositionStatus.OPEN.value,
                strategy=order.strategy, entry_signal_id=order.signal_id,
                base_qty=delta_base, initial_base_qty=delta_base, avg_entry_price=price,
                cost_basis=delta_quote, entry_fees=delta_fee,
                stop_price=stop, initial_stop_price=stop,
                take_profit_price=None if adaptive else target,
                trailing_high_price=price, last_price=price, last_price_at=utcnow(),
                risk_decision_id=order.risk_decision_id, settings_version=order.settings_version,
                exit_policy=ExitPolicy.ADAPTIVE.value if adaptive else ExitPolicy.LEGACY.value,
                exit_stage=ExitStage.INITIAL_RISK.value if adaptive else None,
                risk_plan=plan,
                meta={"opened_by": "reconciliation", "stop_source": source},
            )
            session.add(position)
            session.flush()
            order.position_id = position.id
            audit.record(
                session, AuditEvent.POSITION_OPENED,
                f"Reconciliation found {order.symbol} entry {order.client_order_id} filled "
                f"{delta_base} @ {price}; position opened with stop {stop} ({source}).",
                actor="system:reconciliation",
                severity=Severity.CRITICAL if source == "DEFAULT_PERCENT" else Severity.WARNING,
                mode=mode.value, symbol=order.symbol,
                data={"order_id": order.id, "position_id": position.id, "stop_source": source},
            )
            actions.append(f"Opened position {position.id} from a reconciled {order.symbol} entry fill.")
        else:
            total = position.base_qty + delta_base
            position.avg_entry_price = (position.avg_entry_price * position.base_qty + price * delta_base) / total
            position.base_qty = total
            position.initial_base_qty = position.initial_base_qty + delta_base
            position.cost_basis = position.cost_basis + delta_quote
            position.entry_fees = position.entry_fees + delta_fee
            actions.append(f"Added a reconciled fill of {delta_base} to position {position.id}.")
    else:
        position = session.get(Position, order.position_id) if order.position_id else None
        if position is not None and position.is_open:
            sold = min(delta_base, position.base_qty)
            book_exit_fill(
                session, position, sold=sold, exit_price=price, proceeds=delta_quote,
                exit_fee=delta_fee, slippage_cost=ZERO,
                reason=ExitReason(order.reason) if order.reason in ExitReason.__members__ else ExitReason.MANUAL,
                settings=settings, mode=mode, actor="system:reconciliation",
            )
            actions.append(f"Booked a reconciled exit fill of {sold} on position {position.id}.")
        else:
            actions.append(f"Exit fill on order {order.id} found, but its position is not open; review.")
    return actions


def _stop_for_reconciled_entry(
    session: Session, order: Order, price: Decimal, settings: TradingSettings
) -> tuple[Decimal, Decimal | None, str]:
    """The stop a reconciled entry must carry — never none.

    Preference: the stored risk decision's stop; then the signal's suggested
    stop; finally the configured percent stop (flagged CRITICAL for review).
    """
    from app.db.models import RiskDecision, Signal

    if order.risk_decision_id:
        decision = session.get(RiskDecision, order.risk_decision_id)
        if decision is not None and decision.stop_price and decision.stop_price < price:
            return decision.stop_price, decision.take_profit_price, "RISK_DECISION"
    if order.signal_id:
        signal = session.get(Signal, order.signal_id)
        if signal is not None and signal.suggested_stop and signal.suggested_stop < price:
            return signal.suggested_stop, signal.suggested_take_profit, "SIGNAL"
    stop = price * (Decimal("1") - settings.stop_loss.percent / Decimal("100"))
    return stop, None, "DEFAULT_PERCENT"


def _plan_for_reconciled_entry(
    session: Session, order: Order, settings: TradingSettings
) -> dict[str, Any] | None:
    """Adaptive plan from the stored risk decision, or None for a legacy entry."""
    from app.db.models import RiskDecision

    if not order.risk_decision_id:
        return None
    decision = session.get(RiskDecision, order.risk_decision_id)
    if decision is None or decision.policy_mode == PolicyMode.LEGACY.value or not decision.policy_profile:
        return None
    return {
        "policy_mode": decision.policy_mode,
        "policy_version": decision.policy_version,
        "profile": decision.policy_profile,
        "regime": decision.volatility_regime,
        "round_trip_cost_rate": str(settings.trading_fee_rate * 2 + settings.estimated_slippage_rate * 2),
        "settings_version": decision.settings_version,
        "source": "reconciliation",
    }


def open_positions(session: Session, mode: TradingMode, symbol: str | None = None) -> list[Position]:
    stmt = select(Position).where(
        Position.mode == mode.value,
        Position.status.in_([PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value]),
    )
    if symbol:
        stmt = stmt.where(Position.symbol == symbol)
    return list(session.execute(stmt.order_by(Position.opened_at.desc())).scalars().all())


def count_open_positions(session: Session, mode: TradingMode, symbol: str | None = None) -> int:
    stmt = select(func.count(Position.id)).where(
        Position.mode == mode.value,
        Position.status.in_([PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value]),
    )
    if symbol:
        stmt = stmt.where(Position.symbol == symbol)
    return int(session.execute(stmt).scalar_one())
