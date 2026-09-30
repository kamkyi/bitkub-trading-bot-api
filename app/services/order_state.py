"""Explicit order state machine.

    new ──► submitted ──► open ──► partial_fill ──► filled
     │          │          │            │
     │          │          └────────────┴──► cancelled / expired
     │          ├──► rejected        (the exchange said no — definitive)
     │          └──► unknown ──► reconciling ──► filled | partial_fill | open |
     │                                           cancelled | rejected | expired
     └──► failed                     (definitive LOCAL failure before sending:
                                      pre-trade check, guard refusal)

Rules this module enforces:

* A timeout or transport error after sending is ``unknown`` — never
  ``failed``. "We don't know" must not be recorded as "nothing happened".
* Terminal states are final. Only reconciliation may override one, and that is
  recorded as a CRITICAL event, because it means the exchange disagreed with
  what we believed.
* Every transition appends an ``order_events`` row (the lifecycle timeline)
  in the caller's transaction.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import AuditEvent, OrderStatus, Severity
from app.core.errors import TradingError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Order, OrderEvent
from app.services import audit

logger = get_logger(__name__)

S = OrderStatus

ALLOWED: dict[OrderStatus, frozenset[OrderStatus]] = {
    S.NEW: frozenset({S.SUBMITTED, S.FAILED, S.REJECTED}),
    S.SUBMITTED: frozenset({
        S.OPEN, S.PARTIAL_FILL, S.FILLED, S.CANCELLED, S.REJECTED, S.EXPIRED, S.UNKNOWN,
        S.FAILED,  # only for a definitive local refusal (e.g. live guard) before sending
    }),
    S.OPEN: frozenset({S.PARTIAL_FILL, S.FILLED, S.CANCELLED, S.EXPIRED, S.REJECTED, S.UNKNOWN}),
    S.PARTIAL_FILL: frozenset({S.PARTIAL_FILL, S.FILLED, S.CANCELLED, S.EXPIRED, S.UNKNOWN}),
    S.UNKNOWN: frozenset({S.RECONCILING}),
    S.RECONCILING: frozenset({
        S.OPEN, S.PARTIAL_FILL, S.FILLED, S.CANCELLED, S.REJECTED, S.EXPIRED, S.UNKNOWN,
    }),
}

# Statuses in which an order may still change at the exchange. An ENTRY in any
# of these blocks another entry on the same symbol.
NON_TERMINAL = frozenset(s for s in OrderStatus if not s.is_terminal)

_AUDIT_FOR: dict[OrderStatus, tuple[AuditEvent, Severity]] = {
    S.FILLED: (AuditEvent.ORDER_FILLED, Severity.INFO),
    S.PARTIAL_FILL: (AuditEvent.ORDER_PARTIALLY_FILLED, Severity.WARNING),
    S.REJECTED: (AuditEvent.ORDER_REJECTED, Severity.WARNING),
    S.UNKNOWN: (AuditEvent.ORDER_UNKNOWN, Severity.CRITICAL),
}


class IllegalOrderTransition(TradingError):
    pass


def can_transition(current: OrderStatus, target: OrderStatus) -> bool:
    return target in ALLOWED.get(current, frozenset())


def record_created(session: Session, order: Order, *, detail: str | None = None) -> None:
    session.add(OrderEvent(order_id=order.id, from_status=None, to_status=order.status, detail=detail))


def transition(
    session: Session,
    order: Order,
    target: OrderStatus,
    *,
    reason_code: str | None = None,
    detail: str | None = None,
    reconciliation_override: bool = False,
) -> None:
    """Move ``order`` to ``target`` or raise :class:`IllegalOrderTransition`."""
    current = OrderStatus(order.status)
    if current is target and target is not S.PARTIAL_FILL:
        return  # idempotent: nothing changed

    if not can_transition(current, target):
        if not reconciliation_override:
            raise IllegalOrderTransition(
                f"Order {order.client_order_id}: {current.value} -> {target.value} is not a legal transition.",
                details={"order_id": order.id, "from": current.value, "to": target.value},
            )
        audit.record(
            session,
            AuditEvent.ORDER_STATE_CHANGE,
            f"Order {order.client_order_id} state overridden by reconciliation: "
            f"{current.value} -> {target.value}. The exchange disagreed with local state.",
            actor="system:reconciliation",
            severity=Severity.CRITICAL,
            mode=order.mode,
            symbol=order.symbol,
            data={"order_id": order.id, "from": current.value, "to": target.value, "detail": detail},
        )

    order.status = target.value
    if target is S.SUBMITTED and order.submitted_at is None:
        order.submitted_at = utcnow()
    if target.is_terminal:
        order.closed_at = order.closed_at or utcnow()
    session.add(
        OrderEvent(
            order_id=order.id, from_status=current.value, to_status=target.value,
            reason_code=reason_code, detail=(detail or None) and detail[:2000],
        )
    )

    event = _AUDIT_FOR.get(target)
    if event is not None:
        audit.record(
            session,
            event[0],
            f"{order.side.upper()} {order.intent} order {order.client_order_id} on {order.symbol} "
            f"is now {target.value}" + (f" ({reason_code})" if reason_code else "") + ".",
            actor="system:order_manager",
            severity=event[1],
            mode=order.mode,
            symbol=order.symbol,
            data={
                "order_id": order.id,
                "from": current.value,
                "to": target.value,
                "filled_base_qty": str(order.filled_base_qty),
                "exchange_order_id": order.exchange_order_id,
            },
        )


def events_for(session: Session, order_id: int) -> list[OrderEvent]:
    return list(
        session.execute(
            select(OrderEvent).where(OrderEvent.order_id == order_id).order_by(OrderEvent.ts, OrderEvent.id)
        ).scalars().all()
    )


def active_orders(
    session: Session, mode: str, *, symbol: str | None = None, intent: str | None = None,
    position_id: int | None = None,
) -> list[Order]:
    stmt = select(Order).where(Order.mode == mode, Order.status.in_([s.value for s in NON_TERMINAL]))
    if symbol is not None:
        stmt = stmt.where(Order.symbol == symbol)
    if intent is not None:
        stmt = stmt.where(Order.intent == intent)
    if position_id is not None:
        stmt = stmt.where(Order.position_id == position_id)
    return list(session.execute(stmt).scalars().all())
