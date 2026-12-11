"""Bot equity, high-water mark and drawdown state — persisted per trading mode.

Definitions (also shown on the dashboard):

* **equity baseline**  — the allocated capital when tracking began, moved only
  by explicit capital adjustments.
* **realized equity**  — baseline + every closed trade's NET P&L since then.
* **equity**           — realized equity + open positions marked to market, net
  of the estimated exit fee.
* **high-water mark**  — the highest *realized* equity ever confirmed. It rises
  only when a closed trade confirms a new high; unrealized spikes never raise
  it, and a restart never resets it.
* **drawdown**         — how far current equity (incl. open losses) sits below
  the high-water mark, in percent.

Paper and live state are separate rows and never mix.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.enums import AuditEvent, PositionStatus, Severity, TradingMode
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import CapitalAdjustment, EquitySnapshot, Position, RiskStateRow, Trade
from app.schemas.trading_settings import TradingSettings
from app.services import audit
from app.services.fees import ZERO, q_money
from app.services.risk_policy import drawdown as dd_policy

logger = get_logger(__name__)

# Drawdown precision stored and compared (percent, 4 dp).
DD_QUANT = Decimal("0.0001")


@dataclass(slots=True)
class EquityView:
    mode: str
    equity_baseline: Decimal
    realized_equity: Decimal
    unrealized_net: Decimal
    equity: Decimal
    high_water_mark: Decimal
    drawdown: dd_policy.DrawdownAssessment
    max_drawdown_pct: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "equity_baseline": str(self.equity_baseline),
            "realized_equity": str(self.realized_equity),
            "unrealized_net": str(self.unrealized_net),
            "equity": str(self.equity),
            "high_water_mark": str(self.high_water_mark),
            "max_drawdown_pct": str(self.max_drawdown_pct),
            **{f"drawdown_{k}": v for k, v in self.drawdown.to_dict().items()},
        }


def _q_dd(value: Decimal) -> Decimal:
    return value.quantize(DD_QUANT)


def _get(session: Session, mode: TradingMode) -> RiskStateRow | None:
    return session.execute(
        select(RiskStateRow).where(RiskStateRow.mode == mode.value)
    ).scalars().first()


def ensure_state(session: Session, mode: TradingMode, settings: TradingSettings) -> RiskStateRow:
    """Fetch the mode's risk state, seeding it deterministically on first use.

    Seeding replays closed trades in order: realized equity is baseline plus
    cumulative NET P&L, the high-water mark is the highest point that running
    total ever reached (never below the baseline), and max drawdown is the
    deepest realized fall from that high.
    """
    row = _get(session, mode)
    if row is not None:
        return row

    baseline = q_money(settings.allocated_capital_thb)
    trades = session.execute(
        select(Trade).where(Trade.mode == mode.value).order_by(Trade.closed_at.asc(), Trade.id.asc())
    ).scalars().all()
    running = baseline
    high = baseline
    worst = ZERO
    for trade in trades:
        running += trade.net_pnl
        high = max(high, running)
        worst = max(worst, dd_policy.drawdown_pct(running, high))

    row = RiskStateRow(
        mode=mode.value,
        equity_baseline=baseline,
        realized_equity=q_money(running),
        current_equity=q_money(running),
        high_water_mark=q_money(high),
        current_drawdown_pct=_q_dd(dd_policy.drawdown_pct(running, high)),
        max_drawdown_pct=_q_dd(worst),
        risk_tier=0,
        drawdown_pause_latched=False,
    )
    session.add(row)
    session.flush()
    logger.info(
        "equity.state_seeded",
        extra={"mode": mode.value, "trades": len(trades), "hwm": str(row.high_water_mark)},
    )
    return row


def unrealized_net(session: Session, mode: TradingMode, fee_rate: Decimal) -> Decimal:
    """Open positions marked to their last price, net of the estimated exit fee."""
    positions = session.execute(
        select(Position).where(
            Position.mode == mode.value,
            Position.status.in_([PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value]),
        )
    ).scalars().all()
    total = ZERO
    for position in positions:
        mark = position.last_price
        if mark is None or position.base_qty <= 0:
            continue
        gross = (mark - position.avg_entry_price) * position.base_qty
        exit_fee = mark * position.base_qty * fee_rate
        total += gross - exit_fee
    return q_money(total)


def refresh(
    session: Session,
    mode: TradingMode,
    settings: TradingSettings,
    *,
    actor: str = "system:equity",
) -> EquityView:
    """Recompute equity and drawdown from persisted state; persist and audit changes.

    Called every engine tick and before every entry decision. It never raises
    the high-water mark — only :func:`on_trade_closed` may do that.
    """
    row = ensure_state(session, mode, settings)
    cfg = settings.drawdown_protection

    unrealized = unrealized_net(session, mode, settings.trading_fee_rate)
    equity = q_money(row.realized_equity + unrealized)
    dd = _q_dd(dd_policy.drawdown_pct(equity, row.high_water_mark))

    # Latch on a breach; a latched pause only clears through clear_pause().
    newly_latched = False
    if cfg.latch_pause and dd >= cfg.max_drawdown_pct and not row.drawdown_pause_latched:
        row.drawdown_pause_latched = True
        row.drawdown_pause_latched_at = utcnow()
        newly_latched = True

    assessment = dd_policy.assess(dd, cfg, latched=row.drawdown_pause_latched)

    previous_tier = row.risk_tier
    changed = (
        equity != row.current_equity
        or dd != row.current_drawdown_pct
        or assessment.tier_index != previous_tier
    )
    row.current_equity = equity
    row.current_drawdown_pct = dd
    row.max_drawdown_pct = max(row.max_drawdown_pct, dd)
    row.risk_tier = assessment.tier_index

    if assessment.tier_index != previous_tier:
        audit.record(
            session,
            AuditEvent.RISK_TIER_CHANGED,
            f"Drawdown risk tier {previous_tier} -> {assessment.tier_index} "
            f"(drawdown {dd}%, multiplier {assessment.multiplier}).",
            actor=actor,
            severity=Severity.WARNING,
            mode=mode.value,
            data=assessment.to_dict(),
        )
    if newly_latched:
        audit.record(
            session,
            AuditEvent.TRADING_PAUSED,
            f"New entries paused: drawdown {dd}% reached the {cfg.max_drawdown_pct}% maximum.",
            actor=actor,
            severity=Severity.CRITICAL,
            mode=mode.value,
            data=assessment.to_dict(),
        )
    if changed:
        session.add(
            EquitySnapshot(
                mode=mode.value,
                equity=equity,
                realized_equity=row.realized_equity,
                high_water_mark=row.high_water_mark,
                drawdown_pct=dd,
                risk_tier=assessment.tier_index,
            )
        )

    return EquityView(
        mode=mode.value,
        equity_baseline=row.equity_baseline,
        realized_equity=row.realized_equity,
        unrealized_net=unrealized,
        equity=equity,
        high_water_mark=row.high_water_mark,
        drawdown=assessment,
        max_drawdown_pct=row.max_drawdown_pct,
    )


def view(session: Session, mode: TradingMode, settings: TradingSettings) -> EquityView:
    """Read-only equity/drawdown view for the API. Writes nothing and latches
    nothing; the engine's :func:`refresh` remains the only writer."""
    row = _get(session, mode)
    if row is None:
        # Not yet tracked: describe the state it would be seeded with.
        baseline = q_money(settings.allocated_capital_thb)
        realized = baseline + sum(
            (t.net_pnl for t in session.execute(select(Trade).where(Trade.mode == mode.value)).scalars()),
            ZERO,
        )
        high, latched, worst = max(baseline, realized), False, ZERO
    else:
        baseline, realized = row.equity_baseline, row.realized_equity
        high, latched, worst = row.high_water_mark, row.drawdown_pause_latched, row.max_drawdown_pct
    unrealized = unrealized_net(session, mode, settings.trading_fee_rate)
    current = q_money(realized + unrealized)
    dd = _q_dd(dd_policy.drawdown_pct(current, high))
    return EquityView(
        mode=mode.value,
        equity_baseline=baseline,
        realized_equity=q_money(realized),
        unrealized_net=unrealized,
        equity=current,
        high_water_mark=high,
        drawdown=dd_policy.assess(dd, settings.drawdown_protection, latched=latched),
        max_drawdown_pct=max(worst, dd),
    )


def on_trade_closed(
    session: Session, mode: TradingMode, settings: TradingSettings, net_pnl: Decimal
) -> RiskStateRow:
    """Fold a closed trade's NET P&L into realized equity; confirm a new high."""
    row = ensure_state(session, mode, settings)
    row.realized_equity = q_money(row.realized_equity + net_pnl)
    if row.realized_equity > row.high_water_mark:
        row.high_water_mark = row.realized_equity
    return row


def record_capital_adjustment(
    session: Session,
    mode: TradingMode,
    settings: TradingSettings,
    delta: Decimal,
    *,
    reason: str,
    actor: str,
    note: str | None = None,
) -> RiskStateRow:
    """Shift baseline, realized equity and high-water mark together.

    Moving capital in or out is neither profit nor drawdown, so the drawdown
    percentage is unaffected by the move itself.
    """
    row = ensure_state(session, mode, settings)
    delta = q_money(delta)
    if delta == 0:
        return row
    row.equity_baseline = q_money(row.equity_baseline + delta)
    row.realized_equity = q_money(row.realized_equity + delta)
    row.high_water_mark = q_money(max(ZERO, row.high_water_mark + delta))
    session.add(CapitalAdjustment(mode=mode.value, delta=delta, reason=reason, actor=actor, note=note))
    audit.record(
        session,
        AuditEvent.CAPITAL_ADJUSTED,
        f"Capital base adjusted by {delta:,.2f} THB ({reason}).",
        actor=actor,
        severity=Severity.WARNING,
        mode=mode.value,
        data={"delta": str(delta), "reason": reason, "note": note},
    )
    return row


def rebase(
    session: Session,
    mode: TradingMode,
    settings: TradingSettings,
    new_capital: Decimal,
    *,
    reason: str,
    actor: str,
) -> RiskStateRow:
    """Start tracking afresh from ``new_capital`` (used by the paper-wallet reset).

    Recorded as a capital adjustment so history still reconciles. Clears the
    drawdown latch, because the capital base it protected no longer exists.
    """
    row = ensure_state(session, mode, settings)
    delta = q_money(new_capital - row.realized_equity)
    session.add(
        CapitalAdjustment(
            mode=mode.value, delta=delta, reason=reason, actor=actor,
            note=f"Rebased to {q_money(new_capital)} THB.",
        )
    )
    row.equity_baseline = q_money(new_capital)
    row.realized_equity = q_money(new_capital)
    row.current_equity = q_money(new_capital)
    row.high_water_mark = q_money(new_capital)
    row.current_drawdown_pct = ZERO
    row.risk_tier = 0
    row.drawdown_pause_latched = False
    row.drawdown_pause_latched_at = None
    audit.record(
        session,
        AuditEvent.CAPITAL_ADJUSTED,
        f"Equity tracking rebased to {q_money(new_capital):,.2f} THB ({reason}).",
        actor=actor,
        severity=Severity.WARNING,
        mode=mode.value,
        data={"new_capital": str(q_money(new_capital)), "delta": str(delta), "reason": reason},
    )
    return row


# Rebase reasons that start a new PAPER session: history before the latest one
# is kept for audit but no longer counts toward current-session figures.
PAPER_SESSION_REASONS = ("PAPER_RESET", "PAPER_SESSION_RESET")


def session_started_at(session: Session, mode: TradingMode) -> datetime | None:
    """When the current PAPER session began (latest paper reset), if ever.

    Always ``None`` for LIVE: live history is never scoped away.
    """
    if mode is not TradingMode.PAPER:
        return None
    ts = session.execute(
        select(func.max(CapitalAdjustment.ts)).where(
            CapitalAdjustment.mode == mode.value, CapitalAdjustment.reason.in_(PAPER_SESSION_REASONS)
        )
    ).scalar_one_or_none()
    if ts is not None and ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts


def clear_pause(
    session: Session, mode: TradingMode, settings: TradingSettings, *, actor: str, reason: str
) -> RiskStateRow:
    """Operator clears a latched drawdown pause. Does not clear a live breach:
    if drawdown is still at/over the maximum, entries stay blocked."""
    row = ensure_state(session, mode, settings)
    if not row.drawdown_pause_latched:
        return row
    row.drawdown_pause_latched = False
    row.drawdown_pause_latched_at = None
    audit.record(
        session,
        AuditEvent.DRAWDOWN_PAUSE_CLEARED,
        f"Drawdown pause cleared by {actor}: {reason}",
        actor=actor,
        severity=Severity.CRITICAL,
        mode=mode.value,
        data={"reason": reason, "drawdown_pct": str(row.current_drawdown_pct)},
    )
    return row
