"""Read-only tools the Ops Agent may call. Every function is a SELECT.

Outputs are plain JSON (decimals and datetimes as strings) so that the exact
values the model saw can be recorded and later used to check its claims.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import OrderStatus, PositionStatus
from app.db.models import AuditLog, BotRuntimeState, DailyPnL, Order, Position, RiskDecision, Trade

ACTIVE_ORDER_STATUSES = (
    OrderStatus.NEW.value,
    OrderStatus.SUBMITTED.value,
    OrderStatus.OPEN.value,
    OrderStatus.PARTIAL_FILL.value,
    OrderStatus.UNKNOWN.value,
    OrderStatus.RECONCILING.value,
)
OPEN_POSITION_STATUSES = (PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value)


def aware(ts: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; every stored timestamp is UTC."""
    if ts is None:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _j(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value.normalize()) if value == value.to_integral() else str(value)
    if isinstance(value, datetime):
        return aware(value).isoformat()  # type: ignore[union-attr]
    return value


def _age_s(ts: datetime | None, now: datetime) -> int | None:
    ts = aware(ts)
    return None if ts is None else int((now - ts).total_seconds())


def get_runtime_state(session: Session, mode: str, now: datetime) -> dict[str, Any]:
    row = session.get(BotRuntimeState, 1)
    if row is None:
        return {"present": False}
    return {
        "present": True,
        "state": row.state,
        "emergency_stop": row.emergency_stop,
        "emergency_stop_reason": row.emergency_stop_reason,
        "reconciliation_required": row.reconciliation_required,
        "heartbeat_age_s": _age_s(row.last_heartbeat_at, now),
        "last_scan_age_s": _age_s(row.last_scan_at, now),
        "last_error": (row.last_error or "")[:300] or None,
        "last_error_age_s": _age_s(row.last_error_at, now),
    }


def get_open_positions(session: Session, mode: str, now: datetime) -> dict[str, Any]:
    rows = session.execute(
        select(Position).where(Position.mode == mode, Position.status.in_(OPEN_POSITION_STATUSES))
    ).scalars().all()
    return {
        "count": len(rows),
        "positions": [
            {
                "id": p.id,
                "symbol": p.symbol,
                "base_qty": _j(p.base_qty),
                "avg_entry_price": _j(p.avg_entry_price),
                "cost_basis": _j(p.cost_basis),
                "stop_price": _j(p.stop_price),
                "last_price": _j(p.last_price),
                "price_age_s": _age_s(p.last_price_at, now),
                "exit_policy": p.exit_policy,
                "opened_at": _j(p.opened_at),
            }
            for p in rows
        ],
    }


def get_active_orders(session: Session, mode: str, now: datetime) -> dict[str, Any]:
    rows = session.execute(
        select(Order).where(Order.mode == mode, Order.status.in_(ACTIVE_ORDER_STATUSES))
    ).scalars().all()
    return {
        "count": len(rows),
        "orders": [
            {
                "id": o.id,
                "symbol": o.symbol,
                "side": o.side,
                "status": o.status,
                "intent": o.intent,
                "age_s": _age_s(o.created_at, now),
                "error_code": o.error_code,
            }
            for o in rows
        ],
    }


def get_risk_rejections(session: Session, mode: str, now: datetime, hours: int = 24) -> dict[str, Any]:
    since = now - timedelta(hours=hours)
    rows = session.execute(
        select(RiskDecision.primary_reason_code, RiskDecision.symbol, RiskDecision.created_at).where(
            RiskDecision.mode == mode, RiskDecision.outcome == "REJECTED"
        )
    ).all()
    recent = [r for r in rows if (aware(r.created_at) or now) >= since]
    by_reason = Counter(r.primary_reason_code or "UNSPECIFIED" for r in recent)
    return {
        "window_hours": hours,
        "total_rejected": len(recent),
        "by_reason": dict(by_reason.most_common()),
        "symbols": sorted({r.symbol for r in recent}),
    }


def get_recent_trades(session: Session, mode: str, now: datetime, hours: int = 24) -> dict[str, Any]:
    since = now - timedelta(hours=hours)
    rows = [
        t for t in session.execute(select(Trade).where(Trade.mode == mode)).scalars().all()
        if (aware(t.closed_at) or now) >= since
    ]
    net = sum((t.net_pnl for t in rows), Decimal("0"))
    fees = sum((t.entry_fee + t.exit_fee for t in rows), Decimal("0"))
    return {
        "window_hours": hours,
        "count": len(rows),
        "wins": sum(1 for t in rows if t.net_pnl > 0),
        "losses": sum(1 for t in rows if t.net_pnl <= 0),
        "net_pnl_thb": _j(net),
        "fees_thb": _j(fees),
        "trades": [
            {"id": t.id, "symbol": t.symbol, "net_pnl": _j(t.net_pnl), "exit_reason": t.exit_reason}
            for t in rows[-20:]
        ],
    }


def get_daily_pnl(session: Session, mode: str, now: datetime) -> dict[str, Any]:
    row = session.execute(
        select(DailyPnL).where(DailyPnL.mode == mode, DailyPnL.trade_date == now.date())
    ).scalar_one_or_none()
    if row is None:
        return {"present": False}
    return {
        "present": True,
        "realized_net_pnl": _j(row.realized_net_pnl),
        "trades_count": row.trades_count,
        "consecutive_losses": row.consecutive_losses,
        "daily_loss_limit_hit": row.daily_loss_limit_hit,
    }


def get_warning_events(session: Session, mode: str, now: datetime, hours: int = 24) -> dict[str, Any]:
    since = now - timedelta(hours=hours)
    rows = session.execute(
        select(AuditLog).where(AuditLog.severity != "INFO").order_by(AuditLog.ts.desc()).limit(200)
    ).scalars().all()
    rows = [r for r in rows if (aware(r.ts) or now) >= since]
    return {
        "window_hours": hours,
        "count": len(rows),
        "by_event": dict(Counter(r.event_type for r in rows).most_common()),
        "latest": [
            {"event": r.event_type, "severity": r.severity, "symbol": r.symbol, "message": r.message[:200]}
            for r in rows[:10]
        ],
    }


ToolFn = Callable[[Session, str, datetime], dict[str, Any]]

TOOLS: dict[str, tuple[ToolFn, str]] = {
    "get_runtime_state": (get_runtime_state, "Bot state, emergency stop, reconciliation flag, heartbeat age, last error."),
    "get_open_positions": (get_open_positions, "Open positions with stop, last price and price age in seconds."),
    "get_active_orders": (get_active_orders, "Non-terminal orders (including UNKNOWN/RECONCILING) with age."),
    "get_risk_rejections": (get_risk_rejections, "Risk-manager rejections in the last 24h grouped by reason code."),
    "get_recent_trades": (get_recent_trades, "Closed trades in the last 24h: count, wins, net P&L after fees."),
    "get_daily_pnl": (get_daily_pnl, "Today's realized net P&L, consecutive losses, loss-limit flag."),
    "get_warning_events": (get_warning_events, "WARNING/CRITICAL audit events in the last 24h."),
}
