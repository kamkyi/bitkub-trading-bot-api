"""Daily P&L aggregation, profit protection and reporting.

NET is the number that matters everywhere. Gross is retained only so the fee and
slippage drag stays visible — an operator should be able to see exactly how much
of their gross edge the exchange is taking.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.enums import TradingMode
from app.db.base import utcnow
from app.db.models import DailyPnL, Position, Trade
from app.schemas.trading_settings import TradingSettings
from app.services import equity
from app.services.fees import ZERO, infrastructure_cost_for_period, q_money


def today_utc() -> date:
    return datetime.now(UTC).date()


@dataclass(slots=True)
class DailyRiskState:
    """The day's realised state as the risk manager sees it."""

    trade_date: date
    mode: str
    realized_net_pnl: Decimal = ZERO
    realized_gross_pnl: Decimal = ZERO
    fees: Decimal = ZERO
    trades_count: int = 0
    wins: int = 0
    losses: int = 0
    consecutive_losses: int = 0
    last_loss_at: datetime | None = None
    peak_net_pnl: Decimal = ZERO
    protected_floor: Decimal | None = None
    milestone_reached: bool = False
    daily_loss_limit_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date.isoformat(),
            "mode": self.mode,
            "realized_net_pnl": str(self.realized_net_pnl),
            "realized_gross_pnl": str(self.realized_gross_pnl),
            "fees": str(self.fees),
            "trades_count": self.trades_count,
            "wins": self.wins,
            "losses": self.losses,
            "consecutive_losses": self.consecutive_losses,
            "last_loss_at": self.last_loss_at.isoformat() if self.last_loss_at else None,
            "peak_net_pnl": str(self.peak_net_pnl),
            "protected_floor": str(self.protected_floor) if self.protected_floor is not None else None,
            "milestone_reached": self.milestone_reached,
            "daily_loss_limit_hit": self.daily_loss_limit_hit,
        }


def get_or_create_daily(session: Session, mode: TradingMode, day: date | None = None) -> DailyPnL:
    day = day or today_utc()
    row = session.execute(
        select(DailyPnL).where(DailyPnL.trade_date == day, DailyPnL.mode == mode.value)
    ).scalars().first()
    if row is None:
        row = DailyPnL(trade_date=day, mode=mode.value)
        session.add(row)
        session.flush()
    return row


def daily_state(session: Session, mode: TradingMode, day: date | None = None) -> DailyRiskState:
    row = get_or_create_daily(session, mode, day)
    return DailyRiskState(
        trade_date=row.trade_date,
        mode=row.mode,
        realized_net_pnl=row.realized_net_pnl,
        realized_gross_pnl=row.realized_gross_pnl,
        fees=row.fees,
        trades_count=row.trades_count,
        wins=row.wins,
        losses=row.losses,
        consecutive_losses=row.consecutive_losses,
        last_loss_at=row.last_loss_at,
        peak_net_pnl=row.peak_net_pnl,
        protected_floor=row.protected_floor,
        milestone_reached=row.milestone_reached,
        daily_loss_limit_hit=row.daily_loss_limit_hit,
    )


def apply_trade(
    session: Session, trade: Trade, settings: TradingSettings, mode: TradingMode
) -> DailyPnL:
    """Fold a closed trade into the day's aggregate and update profit protection."""
    day = (trade.closed_at or utcnow()).astimezone(UTC).date()
    row = get_or_create_daily(session, mode, day)

    row.realized_gross_pnl = row.realized_gross_pnl + trade.gross_pnl
    row.fees = row.fees + trade.entry_fee + trade.exit_fee
    row.slippage_cost = row.slippage_cost + trade.slippage_cost
    row.realized_net_pnl = row.realized_net_pnl + trade.net_pnl
    row.trades_count += 1

    if trade.net_pnl > 0:
        row.wins += 1
        row.consecutive_losses = 0
    elif trade.net_pnl < 0:
        row.losses += 1
        row.consecutive_losses += 1
        row.last_loss_at = trade.closed_at or utcnow()
    # A scratch trade (exactly zero) breaks neither streak.

    if row.realized_net_pnl > row.peak_net_pnl:
        row.peak_net_pnl = row.realized_net_pnl

    row.milestone_reached = (
        settings.daily_profit_milestone_thb > 0
        and row.realized_net_pnl >= settings.daily_profit_milestone_thb
    )
    row.daily_loss_limit_hit = row.realized_net_pnl <= -settings.daily_max_loss_thb
    row.protected_floor = compute_protected_floor(row, settings)

    # Realized equity and the high-water mark move with every closed trade.
    equity.on_trade_closed(session, mode, settings, trade.net_pnl)
    return row


def compute_protected_floor(row: DailyPnL, settings: TradingSettings) -> Decimal | None:
    """Ratchet a floor under the day's profit. It never falls.

    Engages once net P&L reaches ``activation_ratio`` x the milestone, then locks
    in ``lock_in_ratio`` of the day's peak.
    """
    cfg = settings.profit_protection
    if not cfg.enabled or settings.daily_profit_milestone_thb <= 0:
        return None
    activation = settings.daily_profit_milestone_thb * cfg.activation_ratio
    if row.peak_net_pnl < activation:
        return None
    candidate = q_money(row.peak_net_pnl * cfg.lock_in_ratio)
    if row.protected_floor is not None and row.protected_floor > candidate:
        return row.protected_floor  # ratchet: never lower an existing floor
    return candidate


def unrealized_total(session: Session, mode: TradingMode) -> Decimal:
    positions = session.execute(
        select(Position).where(Position.mode == mode.value, Position.status.in_(["OPEN", "PARTIALLY_CLOSED"]))
    ).scalars().all()
    return q_money(sum((p.unrealized_pnl() for p in positions), ZERO))


def deployed_capital(session: Session, mode: TradingMode) -> Decimal:
    """Cost basis currently at work, not marked-to-market value."""
    total = session.execute(
        select(func.coalesce(func.sum(Position.cost_basis), 0)).where(
            Position.mode == mode.value, Position.status.in_(["OPEN", "PARTIALLY_CLOSED"])
        )
    ).scalar_one()
    return q_money(Decimal(str(total or 0)))


def gross_exposure(session: Session, mode: TradingMode) -> Decimal:
    positions = session.execute(
        select(Position).where(Position.mode == mode.value, Position.status.in_(["OPEN", "PARTIALLY_CLOSED"]))
    ).scalars().all()
    return q_money(sum((p.gross_exposure for p in positions), ZERO))


# --- reporting ----------------------------------------------------------------


def history(
    session: Session, mode: TradingMode, *, days: int = 30
) -> list[DailyPnL]:
    since = today_utc() - timedelta(days=days - 1)
    started = equity.session_started_at(session, mode)
    if started is not None:
        since = max(since, started.date())
    return list(
        session.execute(
            select(DailyPnL)
            .where(DailyPnL.mode == mode.value, DailyPnL.trade_date >= since)
            .order_by(DailyPnL.trade_date.asc())
        ).scalars().all()
    )


def performance_metrics(
    session: Session,
    mode: TradingMode,
    *,
    days: int | None = 30,
    settings: TradingSettings | None = None,
) -> dict[str, Any]:
    """Aggregate trade statistics over a window. NET-first."""
    stmt = select(Trade).where(Trade.mode == mode.value)
    if days is not None:
        since = datetime.now(UTC) - timedelta(days=days)
        stmt = stmt.where(Trade.closed_at >= since)
    started = equity.session_started_at(session, mode)
    if started is not None:
        stmt = stmt.where(Trade.closed_at > started)
    trades = list(session.execute(stmt.order_by(Trade.closed_at.asc())).scalars().all())

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]
    gross_profit = sum((t.net_pnl for t in wins), ZERO)
    gross_loss = abs(sum((t.net_pnl for t in losses), ZERO))
    net = sum((t.net_pnl for t in trades), ZERO)
    fees = sum((t.entry_fee + t.exit_fee for t in trades), ZERO)
    slippage = sum((t.slippage_cost for t in trades), ZERO)

    running = ZERO
    peak = ZERO
    max_drawdown = ZERO
    for t in trades:
        running += t.net_pnl
        peak = max(peak, running)
        max_drawdown = max(max_drawdown, peak - running)

    win_rate = (Decimal(len(wins)) / Decimal(len(trades)) * 100) if trades else ZERO
    avg_win = (gross_profit / Decimal(len(wins))) if wins else ZERO
    avg_loss = (gross_loss / Decimal(len(losses))) if losses else ZERO
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else None
    expectancy = (net / Decimal(len(trades))) if trades else ZERO

    infra = ZERO
    if settings is not None and days:
        infra = infrastructure_cost_for_period(settings.server_monthly_cost_thb, days)

    return {
        "window_days": days,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": str(q_money(win_rate)),
        "gross_pnl": str(q_money(sum((t.gross_pnl for t in trades), ZERO))),
        "net_pnl": str(q_money(net)),
        "fees": str(q_money(fees)),
        "slippage_cost": str(q_money(slippage)),
        "average_win": str(q_money(avg_win)),
        "average_loss": str(q_money(avg_loss)),
        "profit_factor": str(q_money(profit_factor)) if profit_factor is not None else None,
        "expectancy": str(q_money(expectancy)),
        "max_drawdown": str(q_money(max_drawdown)),
        "best_trade": str(q_money(max((t.net_pnl for t in trades), default=ZERO))),
        "worst_trade": str(q_money(min((t.net_pnl for t in trades), default=ZERO))),
        "infrastructure_cost": str(infra),
        "operational_net_pnl": str(q_money(net - infra)),
    }
