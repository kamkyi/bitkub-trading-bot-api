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
    ExitReason,
    OrderSide,
    OrderStatus,
    OrderType,
    PositionStatus,
    Severity,
    TradingMode,
)
from app.core.errors import DuplicateOrderError, LiveTradingNotAllowedError, TradingError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Order, OrderFill, Position, Trade
from app.db.session import run_db
from app.exchanges.bitkub import symbols as sym
from app.schemas.trading_settings import TradingSettings
from app.services import audit, pnl
from app.services.cache import cache
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.fees import ZERO, compute_trade_pnl, q_down, q_money
from app.services.risk_manager import RiskDecision, TradeProposal, risk_manager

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "position_id": self.position_id,
            "status": self.status.value,
            "filled_base_qty": str(self.filled_base_qty),
            "filled_quote_amount": str(self.filled_quote_amount),
            "message": self.message,
            "requires_reconciliation": self.requires_reconciliation,
        }


def entry_idempotency_key(mode: TradingMode, symbol: str, signal_id: int | None) -> str:
    if signal_id is not None:
        return f"entry:{mode.value}:{symbol}:sig{signal_id}"
    bucket = int(datetime.now(UTC).timestamp() // 300)  # 5-minute bucket
    return f"entry:{mode.value}:{symbol}:t{bucket}"


def exit_idempotency_key(mode: TradingMode, position_id: int, reason: str) -> str:
    bucket = int(datetime.now(UTC).timestamp() // 60)
    return f"exit:{mode.value}:pos{position_id}:{reason}:t{bucket}"


class OrderManager:
    def __init__(self, executor: OrderExecutionService, mode: TradingMode) -> None:
        self._executor = executor
        self._mode = mode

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
                )
            except DuplicateOrderError:
                await cache.release_idempotency_key(idem_key)
                raise

            request = ExecutionRequest(
                symbol=symbol,
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                client_order_id=client_order_id,
                reference_price=proposal.reference_price,
                quote_amount=decision.approved_quote_amount,
            )

            try:
                result = await self._executor.execute(request)
            except LiveTradingNotAllowedError as exc:
                await self._fail_order(order_id, f"Live trading guard refused: {exc.message}")
                await cache.release_idempotency_key(idem_key)
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("order.execution_error", extra={"symbol": symbol})
                await self._fail_order(
                    order_id, f"{type(exc).__name__}: {exc}", requires_reconciliation=True
                )
                raise TradingError(
                    f"Order execution failed for {symbol}: {type(exc).__name__}",
                    details={"symbol": symbol, "order_id": order_id},
                ) from exc

            outcome = await self._settle_entry(order_id, symbol, proposal, decision, result, settings)
            if not result.any_fill:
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
            return {
                "symbol": position.symbol,
                "base_qty": position.base_qty,
                "mode": position.mode,
                "strategy": position.strategy,
            }

        info = await run_db(_load)
        if info is None:
            return OrderOutcome(
                order_id=None, position_id=position_id, status=OrderStatus.REJECTED,
                filled_base_qty=ZERO, filled_quote_amount=ZERO,
                message="Position is not open; nothing to close.",
            )

        symbol = info["symbol"]
        idem_key = exit_idempotency_key(self._mode, position_id, reason.value)
        client_order_id = f"bkb-{uuid.uuid4().hex[:20]}"

        if not await cache.claim_idempotency_key(idem_key):
            raise DuplicateOrderError(
                f"An identical exit for position {position_id} was just submitted.",
                details={"idempotency_key": idem_key},
            )

        async with cache.lock(
            f"symbol:{symbol}", timeout=SYMBOL_LOCK_TIMEOUT, wait=SYMBOL_LOCK_WAIT, required=True
        ):
            # Re-read holdings inside the lock — this is the double-sell guard.
            def _current(session: Session) -> Decimal:
                position = session.get(Position, position_id)
                return position.base_qty if position and position.is_open else ZERO

            held = await run_db(_current)
            requested = q_down(held if fraction is None else held * fraction)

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
                await self._fail_order(order_id, f"Live trading guard refused: {exc.message}")
                await cache.release_idempotency_key(idem_key)
                raise
            except Exception as exc:  # noqa: BLE001
                logger.exception("order.exit_execution_error", extra={"symbol": symbol})
                await self._fail_order(
                    order_id, f"{type(exc).__name__}: {exc}", requires_reconciliation=True
                )
                raise TradingError(
                    f"Exit execution failed for {symbol}: {type(exc).__name__}",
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
    ) -> int:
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
            )
            session.add(order)
            try:
                session.flush()
            except IntegrityError as exc:
                session.rollback()
                raise DuplicateOrderError(
                    "An order with this idempotency key already exists; refusing to duplicate.",
                    details={"idempotency_key": idem_key, "symbol": symbol},
                ) from exc
            order.status = OrderStatus.SUBMITTED.value
            order.submitted_at = utcnow()
            audit.record(
                session,
                AuditEvent.ORDER_SUBMITTED,
                f"{side.value.upper()} {intent} order submitted for {symbol}.",
                actor="system:order_manager",
                mode=self._mode.value,
                symbol=symbol,
                data={
                    "client_order_id": client_order_id,
                    "quote_amount": str(quote_amount) if quote_amount else None,
                    "base_qty": str(base_qty) if base_qty else None,
                    "reference_price": str(reference_price),
                    "reason": reason,
                },
            )
            return order.id

        return await run_db(_create)

    async def _fail_order(
        self, order_id: int, error: str, *, requires_reconciliation: bool = False
    ) -> None:
        def _fail(session: Session) -> None:
            order = session.get(Order, order_id)
            if order is None:
                return
            order.status = OrderStatus.FAILED.value
            order.error = error[:4000]
            order.closed_at = utcnow()
            audit.record(
                session,
                AuditEvent.ORDER_STATE_CHANGE,
                f"Order {order.client_order_id} failed: {error[:500]}",
                actor="system:order_manager",
                severity=Severity.CRITICAL if requires_reconciliation else Severity.WARNING,
                mode=order.mode,
                symbol=order.symbol,
                data={"requires_reconciliation": requires_reconciliation},
            )
            if requires_reconciliation:
                from app.services import bot_state

                state = bot_state.get_state(session)
                state.reconciliation_required = True

        await run_db(_fail)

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
            order.status = result.status.value
            order.exchange_order_id = result.exchange_order_id
            order.filled_base_qty = result.filled_base_qty
            order.filled_quote_amount = result.filled_quote_amount
            order.avg_fill_price = result.avg_fill_price
            order.fee_paid = result.fee
            order.slippage_cost = result.slippage_cost
            order.raw_response = result.raw
            order.error = result.error
            if result.status.is_terminal:
                order.closed_at = utcnow()
            self._persist_fills(session, order, result)

            if not result.any_fill:
                audit.record(
                    session,
                    AuditEvent.ORDER_STATE_CHANGE,
                    f"Entry order for {symbol} did not fill ({result.status.value}).",
                    actor="system:order_manager",
                    severity=Severity.WARNING,
                    mode=self._mode.value,
                    symbol=symbol,
                    data={"error": result.error},
                )
                if result.requires_reconciliation:
                    from app.services import bot_state

                    bot_state.get_state(session).reconciliation_required = True
                return OrderOutcome(
                    order_id=order.id, position_id=None, status=result.status,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message=result.error or "Order did not fill.",
                    requires_reconciliation=result.requires_reconciliation,
                )

            # Position quantities always come from ACTUAL fills.
            avg_price = result.avg_fill_price or (
                result.filled_quote_amount / result.filled_base_qty
                if result.filled_base_qty > 0
                else proposal.reference_price
            )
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
                take_profit_price=decision.take_profit_price,
                trailing_high_price=avg_price,
                last_price=avg_price,
                last_price_at=utcnow(),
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

            order.status = result.status.value
            order.exchange_order_id = result.exchange_order_id
            order.filled_base_qty = result.filled_base_qty
            order.filled_quote_amount = result.filled_quote_amount
            order.avg_fill_price = result.avg_fill_price
            order.fee_paid = result.fee
            order.slippage_cost = result.slippage_cost
            order.raw_response = result.raw
            order.error = result.error
            if result.status.is_terminal:
                order.closed_at = utcnow()
            self._persist_fills(session, order, result)

            if not result.any_fill:
                if result.requires_reconciliation:
                    from app.services import bot_state

                    bot_state.get_state(session).reconciliation_required = True
                return OrderOutcome(
                    order_id=order.id, position_id=position_id, status=result.status,
                    filled_base_qty=ZERO, filled_quote_amount=ZERO,
                    message=result.error or "Exit order did not fill.",
                    requires_reconciliation=result.requires_reconciliation,
                )

            sold = result.filled_base_qty
            exit_price = result.avg_fill_price or (
                result.filled_quote_amount / sold if sold > 0 else position.avg_entry_price
            )
            # Entry fee attributable to the portion being closed.
            share = (sold / position.initial_base_qty) if position.initial_base_qty > 0 else Decimal("1")
            entry_fee_share = q_money(position.entry_fees * share)

            trade_pnl = compute_trade_pnl(
                base_qty=sold,
                entry_price=position.avg_entry_price,
                exit_price=exit_price,
                entry_fee=entry_fee_share,
                exit_fee=result.fee,
                slippage_cost=result.slippage_cost,
            )

            position.base_qty = q_down(position.base_qty - sold)
            position.exit_fees = position.exit_fees + result.fee
            position.realized_pnl = position.realized_pnl + trade_pnl.net_pnl
            position.realized_proceeds = position.realized_proceeds + result.filled_quote_amount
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
            )
            session.add(trade)
            session.flush()

            pnl.apply_trade(session, trade, settings, self._mode)

            audit.record(
                session,
                AuditEvent.POSITION_CLOSED,
                (
                    f"{'Closed' if fully_closed else 'Reduced'} {position.symbol}: sold {sold} @ "
                    f"{exit_price} ({reason.value}), NET {trade_pnl.net_pnl:,.2f} THB."
                ),
                actor="system:order_manager",
                severity=Severity.INFO,
                mode=self._mode.value,
                symbol=position.symbol,
                data={
                    "position_id": position.id,
                    "trade_id": trade.id,
                    "exit_reason": reason.value,
                    "fully_closed": fully_closed,
                    **trade_pnl.as_dict(),
                },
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
