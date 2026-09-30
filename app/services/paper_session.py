"""Start a completely fresh PAPER trading session.

PAPER money is simulated, so a fresh session abandons whatever the old one was
doing instead of requiring it to be wound down first:

* every pending PAPER order is cancelled (reason ``PAPER_RESET``);
* every open PAPER position is closed WITHOUT a simulated sale: no trade row is
  written, so the abandoned position never counts as a win or a loss;
* all simulated coin balances are removed and THB is set to the starting capital;
* equity, the drawdown high-water mark and latch restart from that capital;
* today's daily controls (loss brake, cooldown, streak, profit floor) are cleared.

Old orders, positions, trades and audit logs are kept as history; current-session
figures only count what happened after the reset (``equity.session_started_at``).

There is no LIVE equivalent. Real balances and orders live on the exchange and
can only be changed there; :func:`reset` refuses any mode other than PAPER.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import (
    AuditEvent,
    ExitReason,
    OrderStatus,
    PositionStatus,
    Severity,
    TradingMode,
)
from app.core.errors import ConflictError
from app.db.base import utcnow
from app.db.models import OrderEvent, Position
from app.schemas.trading_settings import TradingSettings
from app.services import audit, equity, order_state, pnl
from app.services.execution.paper import PaperOrderExecutionService

ZERO = Decimal("0")
REASON = "PAPER_RESET"
REBASE_REASON = "PAPER_SESSION_RESET"


@dataclass(slots=True)
class ResetSummary:
    balance_thb: Decimal
    cancelled_orders: list[dict[str, Any]] = field(default_factory=list)
    closed_positions: list[dict[str, Any]] = field(default_factory=list)
    previous_daily_net_pnl: Decimal = ZERO
    previous_trades_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance_thb": str(self.balance_thb),
            "cancelled_orders": self.cancelled_orders,
            "closed_positions": self.closed_positions,
            "previous_daily_net_pnl": str(self.previous_daily_net_pnl),
            "previous_trades_count": self.previous_trades_count,
        }


def reset(
    session: Session, mode: TradingMode, settings: TradingSettings, *, actor: str
) -> ResetSummary:
    """Abandon the current PAPER session and start a clean one. Does not commit."""
    if mode is not TradingMode.PAPER:
        raise ConflictError("A trading-session reset is only available in paper mode.")

    now = utcnow()
    amount = settings.paper_initial_balance_thb
    before = pnl.daily_state(session, mode)
    summary = ResetSummary(
        balance_thb=amount,
        previous_daily_net_pnl=before.realized_net_pnl,
        previous_trades_count=before.trades_count,
    )

    # Pending orders. Written directly rather than through order_state.transition:
    # a PAPER order has no exchange counterpart, so NEW/UNKNOWN may be abandoned
    # here although those transitions are illegal for a real order.
    for order in order_state.active_orders(session, mode.value):
        previous = order.status
        order.status = OrderStatus.CANCELLED.value
        order.closed_at = order.closed_at or now
        order.error_code = REASON
        session.add(OrderEvent(
            order_id=order.id, from_status=previous, to_status=order.status,
            reason_code=REASON, detail="Cancelled by a fresh PAPER session.",
        ))
        summary.cancelled_orders.append(
            {"id": order.id, "symbol": order.symbol, "side": order.side, "from_status": previous}
        )

    # Open positions: closed without a sale, so no P&L is booked for them.
    positions = session.execute(
        select(Position).where(
            Position.mode == mode.value,
            Position.status.in_([PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value]),
        )
    ).scalars().all()
    for position in positions:
        abandoned = position.base_qty
        summary.closed_positions.append({
            "id": position.id, "symbol": position.symbol, "abandoned_base_qty": str(abandoned),
            "last_price": str(position.last_price) if position.last_price is not None else None,
        })
        position.meta = {
            **(position.meta or {}),
            "paper_reset": {"abandoned_base_qty": str(abandoned), "at": now.isoformat()},
        }
        position.status = PositionStatus.CLOSED.value
        position.base_qty = ZERO
        position.closed_at = now
        position.exit_reason = ExitReason.PAPER_RESET.value

    # Wallet: no coins, THB at the starting capital.
    PaperOrderExecutionService.reset_wallet(session, amount)
    equity.rebase(session, mode, settings, amount, reason=REBASE_REASON, actor=actor)

    # Today's daily controls.
    daily = pnl.get_or_create_daily(session, mode, before.trade_date)
    daily.realized_gross_pnl = ZERO
    daily.fees = ZERO
    daily.slippage_cost = ZERO
    daily.realized_net_pnl = ZERO
    daily.trades_count = 0
    daily.wins = 0
    daily.losses = 0
    daily.consecutive_losses = 0
    daily.peak_net_pnl = ZERO
    daily.protected_floor = None
    daily.milestone_reached = False
    daily.daily_loss_limit_hit = False
    daily.last_loss_at = None

    audit.record(
        session,
        AuditEvent.PAPER_SESSION_RESET,
        f"Fresh PAPER session started at {amount:,.2f} THB by {actor}: "
        f"{len(summary.closed_positions)} position(s) closed, "
        f"{len(summary.cancelled_orders)} order(s) cancelled.",
        actor=actor,
        severity=Severity.CRITICAL,
        mode=mode.value,
        data={**summary.to_dict(), "trade_date": before.trade_date.isoformat()},
    )
    session.flush()
    return summary
