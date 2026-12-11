"""Performance by exit/risk policy — the evidence for (or against) AUTO.

Every metric is computed from closed trades NET of fees and slippage, per
trading mode, per policy. Nothing here draws a conclusion: the response carries
``sample_size_sufficient`` so the dashboard can say "not enough data" instead
of implying that one policy is better.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import TradingMode
from app.db.models import EquitySnapshot, Position, Trade
from app.services import equity
from app.services.fees import ZERO, q_money

MIN_SAMPLE = 30
POLICIES = ("LEGACY", "ADAPTIVE")


def _s(value: Decimal | None) -> str | None:
    return str(q_money(value)) if value is not None else None


def summarise(trades: list[Trade]) -> dict[str, Any]:
    """Deterministic metrics for one list of trades (oldest first)."""
    n = len(trades)
    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl < 0]
    gross_win = sum((t.net_pnl for t in wins), ZERO)
    gross_loss = abs(sum((t.net_pnl for t in losses), ZERO))
    net = sum((t.net_pnl for t in trades), ZERO)
    fees = sum((t.entry_fee + t.exit_fee for t in trades), ZERO)
    slippage = sum((t.slippage_cost for t in trades), ZERO)
    r_values = [t.r_multiple for t in trades if t.r_multiple is not None]
    holds = [t.hold_seconds for t in trades if t.hold_seconds is not None]

    streak = worst_streak = 0
    for t in trades:
        if t.net_pnl < 0:
            streak += 1
            worst_streak = max(worst_streak, streak)
        elif t.net_pnl > 0:
            streak = 0

    running = peak = ZERO
    max_dd = ZERO
    for t in trades:
        running += t.net_pnl
        peak = max(peak, running)
        max_dd = max(max_dd, peak - running)

    return {
        "trades": n,
        "wins": len(wins),
        "losses": len(losses),
        "net_pnl": _s(net),
        "win_rate_pct": _s(Decimal(len(wins)) / Decimal(n) * 100) if n else None,
        "average_win": _s(gross_win / Decimal(len(wins))) if wins else None,
        "average_loss": _s(-gross_loss / Decimal(len(losses))) if losses else None,
        "average_r": str((sum(r_values, ZERO) / Decimal(len(r_values))).quantize(Decimal("0.0001")))
        if r_values else None,
        "r_sample": len(r_values),
        "expectancy_thb": _s(net / Decimal(n)) if n else None,
        "profit_factor": _s(gross_win / gross_loss) if gross_loss > 0 else None,
        "max_drawdown_thb": _s(max_dd),
        "max_consecutive_losses": worst_streak,
        "total_fees": _s(fees),
        "average_fees": _s(fees / Decimal(n)) if n else None,
        "total_slippage": _s(slippage),
        "average_slippage": _s(slippage / Decimal(n)) if n else None,
        "average_hold_seconds": int(sum(holds) / len(holds)) if holds else None,
        "sample_size_sufficient": n >= MIN_SAMPLE,
    }


def by_policy(session: Session, mode: TradingMode, *, days: int | None = 30) -> dict[str, Any]:
    stmt = select(Trade).where(Trade.mode == mode.value)
    since = None
    if days is not None:
        since = datetime.now(UTC) - timedelta(days=days)
        stmt = stmt.where(Trade.closed_at >= since)
    started = equity.session_started_at(session, mode)
    if started is not None:
        stmt = stmt.where(Trade.closed_at > started)
    trades = list(session.execute(stmt.order_by(Trade.closed_at.asc(), Trade.id.asc())).scalars())

    open_positions = session.execute(
        select(Position).where(Position.mode == mode.value, Position.status.in_(["OPEN", "PARTIALLY_CLOSED"]))
    ).scalars().all()

    policies: dict[str, Any] = {}
    for policy in POLICIES:
        subset = [t for t in trades if (t.exit_policy or "LEGACY") == policy]
        unrealized = sum(
            (p.unrealized_pnl() for p in open_positions if (p.exit_policy or "LEGACY") == policy), ZERO
        )
        policies[policy] = summarise(subset) | {"unrealized_pnl": _s(unrealized)}

    eq_stmt = select(EquitySnapshot).where(EquitySnapshot.mode == mode.value)
    if since is not None:
        eq_stmt = eq_stmt.where(EquitySnapshot.ts >= since)
    snapshots = list(session.execute(eq_stmt.order_by(EquitySnapshot.ts)).scalars())
    return {
        "mode": mode.value,
        "window_days": days,
        "minimum_sample": MIN_SAMPLE,
        "policies": policies,
        "all": summarise(trades),
        "account_max_drawdown_pct": str(max((s.drawdown_pct for s in snapshots), default=ZERO)),
        "note": (
            "Metrics are net of fees and slippage. No policy is shown as better until each has "
            f"at least {MIN_SAMPLE} closed trades — and even then, past results do not guarantee "
            "future ones."
        ),
    }
