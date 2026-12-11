"""Risk manager: approvals, reductions and — mostly — rejections."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from app.core.enums import OrderSide, SignalDecision, TradingMode
from app.services.pnl import DailyRiskState
from app.services.risk_manager import (
    MarketQuality,
    PortfolioSnapshot,
    TradeProposal,
    risk_manager,
)
from app.services.strategy.base import StrategySignal

ENTRY = Decimal("100")
STOP = Decimal("99")          # 1% stop
TARGET = Decimal("103")       # 3% target => reward/risk 3.0


def make_signal(score: int = 90) -> StrategySignal:
    return StrategySignal(
        symbol="ETH_THB",
        strategy="multi_timeframe_momentum",
        score=score,
        decision=SignalDecision.BUY_CANDIDATE,
        price=ENTRY,
    )


def make_proposal(**overrides) -> TradeProposal:
    kwargs = {
        "symbol": "ETH_THB",
        "side": OrderSide.BUY,
        "mode": TradingMode.PAPER,
        "strategy": "multi_timeframe_momentum",
        "reference_price": ENTRY,
        "proposed_quote_amount": Decimal("10000"),
        "stop_price": STOP,
        "take_profit_price": TARGET,
        "signal": make_signal(),
        "signal_id": 1,
    }
    kwargs.update(overrides)
    return TradeProposal(**kwargs)


def make_daily(**overrides) -> DailyRiskState:
    kwargs = {"trade_date": datetime.now(UTC).date(), "mode": "paper"}
    kwargs.update(overrides)
    return DailyRiskState(**kwargs)


def make_portfolio(**overrides) -> PortfolioSnapshot:
    kwargs = {
        "allocated_capital": Decimal("50000"),
        "deployed_capital": Decimal("0"),
        "gross_exposure": Decimal("0"),
        "open_position_count": 0,
        "positions_for_symbol": 0,
        "daily": make_daily(),
        "wallet_balance_known": True,
        "wallet_quote_available": Decimal("50000"),
    }
    kwargs.update(overrides)
    return PortfolioSnapshot(**kwargs)


def make_quality(**overrides) -> MarketQuality:
    kwargs = {
        "data_fresh": True,
        "data_age_seconds": 10,
        "spread_pct": Decimal("0.05"),
        "quote_volume_24h": Decimal("50000000"),
        "orderbook_liquidity_thb": Decimal("5000000"),
    }
    kwargs.update(overrides)
    return MarketQuality(**kwargs)


# --- the happy path -----------------------------------------------------------


def test_clean_proposal_is_approved(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is True, decision.rejections
    assert decision.approved_quote_amount > 0
    assert decision.reward_risk == pytest.approx(Decimal("3"))


# --- hard rejections ----------------------------------------------------------


def test_stale_market_data_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(),
        make_quality(data_fresh=False, data_age_seconds=900,
                      stale_reasons=["Latest 5m candle is 900s old."]),
        settings,
    )
    assert decision.approved is False
    assert any("stale" in r.lower() for r in decision.rejections)


def test_unknown_wallet_balance_rejects(settings):
    """Unknown is not zero, and it is certainly not 'fine'."""
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(wallet_balance_known=False, wallet_quote_available=None),
        make_quality(),
        settings,
    )
    assert decision.approved is False
    assert any("unknown balance is not a zero balance" in r for r in decision.rejections)


def test_missing_stop_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(stop_price=None), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert any("without a defined exit" in r for r in decision.rejections)


def test_stop_above_entry_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(stop_price=Decimal("105")), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert decision.checks["stop_valid"] is False


def test_emergency_stop_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(emergency_stop=True), make_quality(), settings
    )
    assert decision.approved is False
    assert any("Emergency stop is ACTIVE" in r for r in decision.rejections)


def test_trading_disabled_rejects(settings):
    settings.trading_enabled = False
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert any("disabled in runtime settings" in r for r in decision.rejections)


def test_symbol_not_allowed_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(symbol_allowed=False), make_quality(), settings
    )
    assert decision.approved is False


def test_low_score_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(signal=make_signal(score=55)), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert any("below the required minimum" in r for r in decision.rejections)


def test_poor_reward_risk_rejects(settings):
    # 1% stop with a 1% target => reward/risk 1.0, below the 1.5 minimum.
    decision = risk_manager.evaluate_entry(
        make_proposal(take_profit_price=Decimal("101")),
        make_portfolio(), make_quality(), settings,
    )
    assert decision.approved is False
    assert any("Reward/risk" in r for r in decision.rejections)


def test_target_inside_fee_cost_rejects(settings):
    """A target that does not clear the round-trip cost is not a trade."""
    settings.min_reward_risk = Decimal("0.5")
    decision = risk_manager.evaluate_entry(
        make_proposal(stop_price=Decimal("99.8"), take_profit_price=Decimal("100.3")),
        make_portfolio(), make_quality(), settings,
    )
    assert decision.approved is False
    assert any("round-trip cost" in r for r in decision.rejections)


def test_wide_spread_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(spread_pct=Decimal("2.5")), settings
    )
    assert decision.approved is False
    assert any("Spread" in r for r in decision.rejections)


def test_unknown_spread_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(spread_pct=None), settings
    )
    assert decision.approved is False
    assert any("spread is unknown" in r.lower() for r in decision.rejections)


def test_thin_volume_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(quote_volume_24h=Decimal("1000")), settings
    )
    assert decision.approved is False
    assert any("24h volume" in r for r in decision.rejections)


# --- daily controls -----------------------------------------------------------


def test_daily_loss_limit_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(daily=make_daily(realized_net_pnl=Decimal("-500"), daily_loss_limit_hit=True)),
        make_quality(), settings,
    )
    assert decision.approved is False
    assert any("daily loss limit" in r.lower() for r in decision.rejections)


def test_daily_trade_count_limit_rejects(settings):
    settings.max_trades_per_day = 3
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(daily=make_daily(trades_count=3)), make_quality(), settings
    )
    assert decision.approved is False
    assert any("daily trade limit" in r.lower() for r in decision.rejections)


def test_consecutive_losses_rejects(settings):
    settings.max_consecutive_losses = 3
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(daily=make_daily(consecutive_losses=3)),
        make_quality(), settings,
    )
    assert decision.approved is False
    assert any("consecutive losses" in r for r in decision.rejections)


def test_loss_cooldown_rejects_then_expires(settings):
    settings.cooldown_minutes_after_loss = 30
    just_lost = datetime.now(UTC) - timedelta(minutes=5)
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(daily=make_daily(last_loss_at=just_lost)),
        make_quality(), settings,
    )
    assert decision.approved is False
    assert any("cooldown" in r.lower() for r in decision.rejections)

    long_ago = datetime.now(UTC) - timedelta(minutes=45)
    decision = risk_manager.evaluate_entry(
        make_proposal(),
        make_portfolio(daily=make_daily(last_loss_at=long_ago)),
        make_quality(), settings,
    )
    assert decision.approved is True, decision.rejections


def test_profit_protection_floor_blocks_new_entries(settings):
    daily = make_daily(
        realized_net_pnl=Decimal("600"), peak_net_pnl=Decimal("1000"),
        protected_floor=Decimal("600"), milestone_reached=True,
    )
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(daily=daily), make_quality(), settings
    )
    assert decision.approved is False
    assert any("Profit protection" in r for r in decision.rejections)


def test_milestone_reached_is_a_warning_not_a_rejection(settings):
    """The milestone is a milestone, not a stop sign."""
    settings.stop_trading_after_milestone = False
    daily = make_daily(realized_net_pnl=Decimal("900"), peak_net_pnl=Decimal("900"),
                       milestone_reached=True)
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(daily=daily), make_quality(), settings
    )
    assert decision.approved is True, decision.rejections
    assert any("milestone" in w.lower() for w in decision.warnings)


def test_stop_after_milestone_when_configured(settings):
    settings.stop_trading_after_milestone = True
    daily = make_daily(realized_net_pnl=Decimal("900"), milestone_reached=True)
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(daily=daily), make_quality(), settings
    )
    assert decision.approved is False


# --- exposure and sizing ------------------------------------------------------


def test_position_slot_limit_rejects(settings):
    settings.max_simultaneous_positions = 2
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(open_position_count=2), make_quality(), settings
    )
    assert decision.approved is False
    assert any("positions are already open" in r for r in decision.rejections)


def test_per_symbol_limit_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(positions_for_symbol=1), make_quality(), settings
    )
    assert decision.approved is False
    assert any("already has" in r for r in decision.rejections)


def test_portfolio_exposure_cap_reduces_size(settings):
    # Exposure cap is 60% of 50,000 = 30,000; 26,000 already deployed.
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("10000")),
        make_portfolio(gross_exposure=Decimal("26000"), deployed_capital=Decimal("26000")),
        make_quality(), settings,
    )
    assert decision.approved is True, decision.rejections
    assert decision.approved_quote_amount == Decimal("4000.00")
    assert any("exposure cap" in r for r in decision.reductions)


def test_portfolio_exposure_rejects_when_headroom_below_minimum(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("9000")),
        make_portfolio(gross_exposure=Decimal("29700"), deployed_capital=Decimal("29700")),
        make_quality(), settings,
    )
    assert decision.approved is False
    assert decision.primary_reason_code == "EXPOSURE_CAP"
    assert "300.00 THB of headroom" in decision.rejections[0]


def test_risk_budget_reduces_size(settings):
    """A 1% stop with a 500 THB risk budget caps the position at 50,000 THB —
    so a smaller cap must come from max_position instead."""
    settings.max_risk_per_trade_pct = Decimal("0.2")   # 100 THB budget
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("15000")),
        make_portfolio(), make_quality(), settings,
    )
    assert decision.approved is True, decision.rejections
    # 100 THB risk over a 1% stop => 10,000 THB position.
    assert decision.approved_quote_amount == Decimal("10000.00")
    assert decision.risk_amount_thb == Decimal("100.00")


def test_orderbook_participation_reduces_size(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("10000")),
        make_portfolio(),
        make_quality(orderbook_liquidity_thb=Decimal("20000")),  # 20% => 4,000
        settings,
    )
    assert decision.approved is True, decision.rejections
    assert decision.approved_quote_amount == Decimal("4000.00")


def test_remaining_allocation_caps_size(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("10000")),
        make_portfolio(deployed_capital=Decimal("48000"), gross_exposure=Decimal("0")),
        make_quality(), settings,
    )
    assert decision.approved is True, decision.rejections
    assert decision.approved_quote_amount == Decimal("2000.00")


def test_below_minimum_position_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("100")),
        make_portfolio(), make_quality(), settings,
    )
    assert decision.approved is False
    assert any("minimum position" in r for r in decision.rejections)


def test_insufficient_wallet_rejects(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(proposed_quote_amount=Decimal("10000")),
        make_portfolio(wallet_quote_available=Decimal("500")),
        make_quality(), settings,
    )
    assert decision.approved is False
    assert any("available in the wallet" in r for r in decision.rejections)


def test_rejected_decision_returns_zero_size(settings):
    decision = risk_manager.evaluate_entry(
        make_proposal(stop_price=None), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert decision.approved_quote_amount == Decimal("0")


def test_exception_inside_risk_is_a_rejection(settings, monkeypatch):
    """An error while evaluating risk must never be silence."""
    def explode(*_args, **_kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(risk_manager, "_evaluate_entry", explode)
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert any("failing closed" in r for r in decision.rejections)


# --- trading hours ------------------------------------------------------------


def test_outside_trading_hours_rejects(settings):
    settings.trading_hours.enabled = True
    settings.trading_hours.start_hour = 9
    settings.trading_hours.end_hour = 10
    settings.trading_hours.timezone = "UTC"
    at = datetime(2026, 6, 1, 3, 0, tzinfo=UTC)  # a Monday, 03:00 UTC
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(), settings, now=at
    )
    assert decision.approved is False
    assert any("trading window" in r for r in decision.rejections)


def test_invalid_timezone_fails_closed(settings):
    settings.trading_hours.enabled = True
    settings.trading_hours.timezone = "Not/AZone"
    decision = risk_manager.evaluate_entry(
        make_proposal(), make_portfolio(), make_quality(), settings
    )
    assert decision.approved is False
    assert any("failing closed" in r for r in decision.rejections)


# --- exits --------------------------------------------------------------------


def test_exit_allows_full_close():
    decision = risk_manager.evaluate_exit(
        position_base_qty=Decimal("1.5"), requested_base_qty=Decimal("1.5"), symbol="ETH_THB"
    )
    assert decision.approved is True


def test_exit_blocks_overselling():
    """The double-sell guard: never sell more than the position holds."""
    decision = risk_manager.evaluate_exit(
        position_base_qty=Decimal("1.0"), requested_base_qty=Decimal("1.5"), symbol="ETH_THB"
    )
    assert decision.approved is False
    assert any("more than is owned" in r for r in decision.rejections)


def test_exit_blocks_empty_position():
    decision = risk_manager.evaluate_exit(
        position_base_qty=Decimal("0"), requested_base_qty=Decimal("1"), symbol="ETH_THB"
    )
    assert decision.approved is False


def test_exit_blocks_zero_quantity():
    decision = risk_manager.evaluate_exit(
        position_base_qty=Decimal("1"), requested_base_qty=Decimal("0"), symbol="ETH_THB"
    )
    assert decision.approved is False
