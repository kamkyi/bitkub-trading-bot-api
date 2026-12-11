"""Risk Manager visibility: posture, decisions, drawdown pause, manual order resolution."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import AdminUser, CurrentUser, DbSession, require_csrf
from app.core.enums import AuditEvent, OrderStatus, Severity
from app.core.errors import ConflictError, NotFoundError, ValidationError
from app.db.models import Order, RiskDecision, Signal
from app.services import audit, equity, order_state, risk_decisions, risk_status, settings_service
from app.services.execution.base import ExecutionResult
from app.services.execution.factory import effective_mode
from app.services.order_manager import settle_reconciled_fills

router = APIRouter(tags=["risk"])

CLEAR_DRAWDOWN_CONFIRMATION = "CLEAR DRAWDOWN PAUSE"
RESOLVE_ORDER_CONFIRMATION = "RESOLVE ORDER"


class ClearDrawdownRequest(BaseModel):
    confirmation: str
    reason: str = Field(min_length=5, max_length=500)


class ResolveOrderRequest(BaseModel):
    confirmation: str
    outcome: Literal["NOT_EXECUTED", "FILLED"]
    note: str = Field(min_length=5, max_length=1000)
    exchange_order_id: str | None = Field(default=None, max_length=64)
    filled_base_qty: Decimal | None = Field(default=None, gt=0)
    filled_quote_amount: Decimal | None = Field(default=None, gt=0)
    fee: Decimal | None = Field(default=None, ge=0)


@router.get("/risk/status")
async def status(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    from app.runtime.engine import engine

    mode = effective_mode()
    wallet = await engine.executor.available_quote_balance("THB")
    regime = (engine.status().get("last_scan") or {}).get("regime")

    def _build() -> dict[str, Any]:
        cfg = settings_service.load(db)
        return risk_status.build(db, mode, cfg, wallet_available=wallet, btc_regime=regime)

    # Database work runs in a worker thread. On the event loop, a query waiting on a
    # row lock (e.g. two requests creating today's daily_pnl row) freezes the whole
    # process — including the request holding that lock.
    return await run_in_threadpool(_build)


@router.get("/risk/decisions")
def decisions(
    db: DbSession,
    _user: CurrentUser,
    limit: int = Query(default=100, ge=1, le=500),
    outcome: str | None = Query(default=None, pattern="^(APPROVED|REDUCED|REJECTED)$"),
    symbol: str | None = Query(default=None, max_length=32),
) -> dict[str, Any]:
    mode = effective_mode()
    rows = risk_decisions.recent(db, mode, limit=limit, outcome=outcome, symbol=symbol)
    ids = [row.id for row in rows]
    orders = db.execute(select(Order).where(Order.risk_decision_id.in_(ids)).order_by(Order.created_at.desc(), Order.id.desc())).scalars().all() if ids else []
    latest_orders = {}
    for order in orders:
        latest_orders.setdefault(order.risk_decision_id, order)
    signal_ids = [row.signal_id for row in rows if row.signal_id is not None]
    signals = {signal.id: signal for signal in db.execute(select(Signal).where(Signal.id.in_(signal_ids))).scalars()} if signal_ids else {}
    return {"decisions": [risk_decisions.to_dict(r, latest_orders.get(r.id), signals.get(r.signal_id)) for r in rows], "mode": mode.value}


@router.get("/risk/decisions/{decision_id}")
def decision(decision_id: int, db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    row = db.get(RiskDecision, decision_id)
    if row is None or row.mode != effective_mode().value:
        raise NotFoundError(f"Risk decision {decision_id} does not exist.")
    orders = db.query(Order).filter(Order.risk_decision_id == decision_id).all()
    signal = db.get(Signal, row.signal_id) if row.signal_id is not None else None
    return {
        "decision": risk_decisions.to_dict(row, max(orders, key=lambda o: (o.created_at, o.id), default=None), signal),
        "orders": [{"id": o.id, "status": o.status, "position_id": o.position_id} for o in orders],
    }


@router.post("/risk/drawdown-pause/clear")
def clear_drawdown_pause(
    payload: ClearDrawdownRequest, request: Request, db: DbSession, user: AdminUser
) -> dict[str, Any]:
    """Clear a latched drawdown pause. A live breach still blocks entries."""
    require_csrf(request)
    if payload.confirmation.strip() != CLEAR_DRAWDOWN_CONFIRMATION:
        raise ValidationError(f"Confirmation text must be exactly '{CLEAR_DRAWDOWN_CONFIRMATION}'.")
    mode = effective_mode()
    cfg = settings_service.load(db)
    equity.clear_pause(db, mode, cfg, actor=user.username, reason=payload.reason)
    db.commit()
    return {"drawdown": equity.view(db, mode, cfg).to_dict()}


@router.post("/orders/{order_id}/resolve")
def resolve_order(
    order_id: int, payload: ResolveOrderRequest, request: Request, db: DbSession, user: AdminUser
) -> dict[str, Any]:
    """Operator resolution of an order whose outcome reconciliation could not find.

    Only for orders still UNKNOWN/RECONCILING. A fill is booked through the same
    code as automatic reconciliation (so the position gets its stop). This does
    not clear the reconciliation block — run reconciliation afterwards.
    """
    require_csrf(request)
    if payload.confirmation.strip() != RESOLVE_ORDER_CONFIRMATION:
        raise ValidationError(f"Confirmation text must be exactly '{RESOLVE_ORDER_CONFIRMATION}'.")
    order = db.get(Order, order_id)
    mode = effective_mode()
    if order is None or order.mode != mode.value:
        raise NotFoundError(f"Order {order_id} does not exist.")
    if order.status not in {OrderStatus.UNKNOWN.value, OrderStatus.RECONCILING.value}:
        raise ConflictError(f"Order {order_id} is {order.status}; only unknown orders can be resolved.")

    if order.status == OrderStatus.UNKNOWN.value:
        order_state.transition(db, order, OrderStatus.RECONCILING, reason_code="MANUAL_RESOLUTION")
    actions: list[str] = []
    if payload.outcome == "NOT_EXECUTED":
        order_state.transition(db, order, OrderStatus.CANCELLED, reason_code="MANUAL_NOT_EXECUTED",
                               detail=payload.note)
    else:
        if payload.filled_base_qty is None or payload.filled_quote_amount is None:
            raise ValidationError("A filled resolution needs filled_base_qty and filled_quote_amount.")
        state = ExecutionResult(
            status=OrderStatus.FILLED,
            filled_base_qty=payload.filled_base_qty,
            filled_quote_amount=payload.filled_quote_amount,
            fee=payload.fee or Decimal("0"),
            avg_fill_price=payload.filled_quote_amount / payload.filled_base_qty,
            exchange_order_id=payload.exchange_order_id,
        )
        actions = settle_reconciled_fills(db, order, state, settings_service.load(db), mode)
        order_state.transition(db, order, OrderStatus.FILLED, reason_code="MANUAL_FILLED", detail=payload.note)

    audit.record(
        db,
        AuditEvent.RECONCILIATION,
        f"Order {order.client_order_id} manually resolved as {payload.outcome} by {user.username}: "
        f"{payload.note}",
        actor=user.username,
        severity=Severity.CRITICAL,
        mode=mode.value,
        symbol=order.symbol,
        data={"order_id": order.id, "outcome": payload.outcome, "actions": actions},
    )
    db.commit()
    return {
        "order_id": order.id,
        "status": order.status,
        "position_id": order.position_id,
        "actions": actions,
        "note": "Reconciliation is still required. Run it to verify the rest of the account state.",
    }
