"""High-water mark, drawdown tiers and the anti-martingale guarantee."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import AuditEvent, TradingMode
from app.db.models import AuditLog, CapitalAdjustment, EquitySnapshot, Position, Trade
from app.schemas.trading_settings import DrawdownProtection
from app.services import equity, pnl
from app.services.risk_policy import drawdown as dd

D = Decimal
PAPER = TradingMode.PAPER


# --- pure tier logic -----------------------------------------------------------


@pytest.mark.parametrize(
    ("drawdown", "tier", "multiplier", "paused"),
    [
        ("0", 0, "1.0", False),
        ("2.99", 0, "1.0", False),
        ("3", 1, "0.7", False),
        ("4.99", 1, "0.7", False),
        ("5", 2, "0.4", False),
        ("7.99", 2, "0.4", False),
        ("8", 2, "0", True),
        ("25", 2, "0", True),
    ],
)
def test_default_tiers(drawdown, tier, multiplier, paused):
    result = dd.assess(D(drawdown), DrawdownProtection())
    assert result.tier_index == tier
    assert result.multiplier == D(multiplier)
    assert result.paused is paused


def test_disabling_tiers_never_disables_the_max_drawdown_pause():
    cfg = DrawdownProtection(enabled=False)
    assert dd.assess(D("5"), cfg).multiplier == D("1")
    assert dd.assess(D("8"), cfg).paused is True


def test_latched_pause_persists_after_recovery():
    result = dd.assess(D("1"), DrawdownProtection(), latched=True)
    assert result.paused is True
    assert result.multiplier == 0


def test_drawdown_pct_math():
    assert dd.drawdown_pct(D("47000"), D("50000")) == D("6")
    assert dd.drawdown_pct(D("51000"), D("50000")) == 0
    assert dd.drawdown_pct(D("100"), D("0")) == 0


def test_anti_martingale_risk_never_rises_as_losses_deepen():
    """For many valid tier configurations and random loss paths, the risk
    multiplier is non-increasing as drawdown deepens and never exceeds 1."""
    rng = random.Random(7)
    for _ in range(200):
        thresholds = sorted(rng.sample(range(1, 20), rng.randint(1, 4)))
        multipliers = sorted((D(rng.randint(10, 100)) / 100 for _ in thresholds), reverse=True)
        tiers = [{"min_drawdown_pct": "0", "risk_multiplier": "1"}] + [
            {"min_drawdown_pct": str(t), "risk_multiplier": str(m)}
            for t, m in zip(thresholds, multipliers, strict=True)
        ]
        cfg = DrawdownProtection(tiers=tiers, max_drawdown_pct=str(thresholds[-1] + rng.randint(1, 10)))

        equity_value = D("50000")
        high = equity_value
        previous = D("1")
        for _ in range(40):  # a run of consecutive losses
            equity_value -= D(rng.randint(10, 800))
            result = dd.assess(dd.drawdown_pct(equity_value, high), cfg)
            assert result.multiplier <= previous
            assert result.multiplier <= 1
            previous = result.multiplier


# --- persisted equity state ------------------------------------------------------


def _trade(net: str, minutes: int) -> Trade:
    closed = datetime(2026, 9, 1, tzinfo=UTC) + timedelta(minutes=minutes)
    return Trade(
        symbol="ETH_THB", mode="paper", base_qty=D("1"), entry_price=D("100"), exit_price=D("100"),
        gross_pnl=D(net), net_pnl=D(net), opened_at=closed - timedelta(minutes=5), closed_at=closed,
    )


def test_state_is_seeded_deterministically_from_trade_history(db, settings):
    db.add_all([_trade("100", 1), _trade("-300", 2), _trade("50", 3)])
    db.flush()
    row = equity.ensure_state(db, PAPER, settings)
    assert row.equity_baseline == D("50000.00")
    assert row.realized_equity == D("49850.00")
    assert row.high_water_mark == D("50100.00")
    # deepest realized fall: 50100 -> 49800
    assert row.max_drawdown_pct == D("0.5988")


def test_restart_does_not_reset_state(db, session_factory, settings):
    row = equity.ensure_state(db, PAPER, settings)
    equity.on_trade_closed(db, PAPER, settings, D("400"))
    db.commit()

    fresh_session = session_factory()
    try:
        again = equity.ensure_state(fresh_session, PAPER, settings)
        assert again.id == row.id
        assert again.high_water_mark == D("50400.00")
    finally:
        fresh_session.close()


def test_hwm_rises_only_on_realized_equity(db, settings):
    equity.ensure_state(db, PAPER, settings)
    db.add(Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("100"), initial_base_qty=D("100"),
        avg_entry_price=D("100"), cost_basis=D("10000"), last_price=D("130"),
    ))
    db.flush()
    view = equity.refresh(db, PAPER, settings)
    # +3000 unrealized, minus the estimated exit fee (13000 * 0.0025 = 32.5)
    assert view.equity == D("52967.50")
    assert view.high_water_mark == D("50000.00")
    assert view.drawdown.drawdown_pct == 0

    equity.on_trade_closed(db, PAPER, settings, D("-200"))
    assert equity.ensure_state(db, PAPER, settings).high_water_mark == D("50000.00")
    equity.on_trade_closed(db, PAPER, settings, D("700"))
    assert equity.ensure_state(db, PAPER, settings).high_water_mark == D("50500.00")


def test_open_losses_count_toward_drawdown_and_tier(db, settings):
    equity.ensure_state(db, PAPER, settings)
    db.add(Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("100"), initial_base_qty=D("100"),
        avg_entry_price=D("100"), cost_basis=D("10000"), last_price=D("80"),
    ))
    db.flush()
    view = equity.refresh(db, PAPER, settings)
    # -2000 unrealized - 20 exit fee => 47980 ; dd = 4.04%
    assert view.equity == D("47980.00")
    assert view.drawdown.drawdown_pct == D("4.0400")
    assert view.drawdown.tier_index == 1
    assert view.drawdown.multiplier == D("0.7")
    db.flush()
    events = db.execute(select(AuditLog.event_type)).scalars().all()
    assert AuditEvent.RISK_TIER_CHANGED.value in events
    assert db.execute(select(EquitySnapshot)).scalars().first() is not None


def test_max_drawdown_latches_and_only_an_operator_clears_it(db, settings):
    equity.ensure_state(db, PAPER, settings)
    position = Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("100"), initial_base_qty=D("100"),
        avg_entry_price=D("100"), cost_basis=D("10000"), last_price=D("55"),
    )
    db.add(position)
    db.flush()
    view = equity.refresh(db, PAPER, settings)  # -4500 - fee => ~9% drawdown
    assert view.drawdown.paused is True
    assert equity.ensure_state(db, PAPER, settings).drawdown_pause_latched is True
    db.flush()
    assert AuditEvent.TRADING_PAUSED.value in db.execute(select(AuditLog.event_type)).scalars().all()

    position.last_price = D("100")  # full recovery
    db.flush()
    assert equity.refresh(db, PAPER, settings).drawdown.paused is True  # still latched

    equity.clear_pause(db, PAPER, settings, actor="op", reason="reviewed")
    assert equity.refresh(db, PAPER, settings).drawdown.paused is False


def test_clearing_the_pause_does_not_override_a_live_breach(db, settings):
    equity.ensure_state(db, PAPER, settings)
    db.add(Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("100"), initial_base_qty=D("100"),
        avg_entry_price=D("100"), cost_basis=D("10000"), last_price=D("55"),
    ))
    db.flush()
    equity.refresh(db, PAPER, settings)
    equity.clear_pause(db, PAPER, settings, actor="op", reason="try")
    assert equity.refresh(db, PAPER, settings).drawdown.paused is True


def test_capital_adjustment_is_not_profit_or_drawdown(db, settings):
    equity.ensure_state(db, PAPER, settings)
    equity.on_trade_closed(db, PAPER, settings, D("-1000"))  # 49000 vs hwm 50000 => 2%
    before = equity.refresh(db, PAPER, settings).drawdown.drawdown_pct
    equity.record_capital_adjustment(db, PAPER, settings, D("10000"), reason="ALLOCATION_CHANGED", actor="op")
    row = equity.ensure_state(db, PAPER, settings)
    assert row.equity_baseline == D("60000.00")
    assert row.realized_equity == D("59000.00")
    assert row.high_water_mark == D("60000.00")
    after = equity.refresh(db, PAPER, settings).drawdown.drawdown_pct
    assert after < before  # same THB gap on a larger base, never a jump into drawdown
    db.flush()
    assert db.execute(select(CapitalAdjustment)).scalars().one().delta == D("10000.00")


def test_rebase_starts_fresh_and_clears_latch(db, settings):
    row = equity.ensure_state(db, PAPER, settings)
    row.drawdown_pause_latched = True
    equity.rebase(db, PAPER, settings, D("30000"), reason="PAPER_RESET", actor="op")
    assert row.high_water_mark == D("30000.00")
    assert row.realized_equity == D("30000.00")
    assert row.drawdown_pause_latched is False


def test_paper_and_live_state_never_mix(db, settings):
    equity.ensure_state(db, PAPER, settings)
    equity.on_trade_closed(db, PAPER, settings, D("500"))
    live = equity.ensure_state(db, TradingMode.LIVE, settings)
    assert live.realized_equity == D("50000.00")


def test_allocation_change_via_settings_save_is_a_capital_adjustment(db, session_factory):
    from app.services import settings_service

    settings_service.ensure_initialised(db)
    current = settings_service.load(db)
    equity.ensure_state(db, PAPER, current)
    db.commit()

    new_capital = current.allocated_capital_thb - D("10000")
    settings_service.save(
        db,
        {"allocated_capital_thb": str(new_capital), "max_position_thb": "10000",
         "default_position_thb": "8000", "max_risk_per_trade_pct": "1.0"},
        actor="op",
    )
    row = equity.ensure_state(db, PAPER, settings_service.load(db))
    assert row.high_water_mark == q(new_capital)
    assert row.realized_equity == q(new_capital)
    # Lowering the allocation must not register as a drawdown.
    assert equity.refresh(db, PAPER, settings_service.load(db)).drawdown.drawdown_pct == 0


def q(value: Decimal) -> Decimal:
    return value.quantize(D("0.01"))


def test_closed_trade_through_pnl_updates_equity(db, settings):
    equity.ensure_state(db, PAPER, settings)
    trade = _trade("250", 1)
    db.add(trade)
    db.flush()
    pnl.apply_trade(db, trade, settings, PAPER)
    assert equity.ensure_state(db, PAPER, settings).high_water_mark == D("50250.00")
