"""Golden tests pinning LEGACY behaviour before the adaptive-risk work.

These values were captured from the code as it stood before any adaptive
risk/exit changes. The legacy path (live default) must keep producing exactly
these results. If one of these fails, treat it as a regression first — do not
update the expected value without an explicit, documented behaviour change.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.core.enums import (
    ExitReason,
    OrderSide,
    PositionSizingMode,
    SignalDecision,
    StopLossMode,
    TradingMode,
)
from app.db.models import Position
from app.indicators.engine import IndicatorSnapshot
from app.services.pnl import DailyRiskState
from app.services.position_manager import position_manager
from app.services.position_sizing import size_position
from app.services.risk_manager import (
    MarketQuality,
    PortfolioSnapshot,
    TradeProposal,
    risk_manager,
)
from app.services.strategy.base import MarketContext, StrategySignal
from app.services.strategy.multi_timeframe_momentum import MultiTimeframeMomentumStrategy

D = Decimal


def make_position(**overrides) -> Position:
    kwargs = {
        "id": 1,
        "symbol": "ETH_THB",
        "mode": "paper",
        "status": "OPEN",
        "base_qty": D("1"),
        "initial_base_qty": D("1"),
        "avg_entry_price": D("100"),
        "cost_basis": D("100"),
        "entry_fees": D("0.25"),
        "exit_fees": D("0"),
        "realized_pnl": D("0"),
        "realized_proceeds": D("0"),
        "stop_price": D("98"),
        "initial_stop_price": D("98"),
        "take_profit_price": D("104"),
        "trailing_active": False,
        "trailing_high_price": D("100"),
        "breakeven_moved": False,
        "partial_tp_taken": False,
        "opened_at": datetime.now(UTC),
    }
    kwargs.update(overrides)
    return Position(**kwargs)


# --- exits -------------------------------------------------------------------


def test_legacy_percent_trailing_path_is_unchanged(settings):
    position = make_position(take_profit_price=D("110"))
    # (price, stop, breakeven_moved, trailing_active, high, intent reason, fraction)
    expected = [
        ("100.5", D("98"), False, False, D("100.5"), None, None),
        ("101", D("100.5"), True, False, D("101"), None, None),
        ("102", D("100.98"), True, True, D("102"), ExitReason.PARTIAL_TAKE_PROFIT, D("0.5")),
        ("103", D("101.97"), True, True, D("103"), ExitReason.PARTIAL_TAKE_PROFIT, D("0.5")),
        ("102.2", D("101.97"), True, True, D("103"), ExitReason.PARTIAL_TAKE_PROFIT, D("0.5")),
        ("101.9", D("101.97"), True, True, D("103"), ExitReason.TRAILING_STOP, None),
    ]
    for price, stop, breakeven, trailing, high, reason, fraction in expected:
        _changes, intent = position_manager.refresh(None, position, D(price), settings, None)
        assert position.stop_price == stop, price
        assert position.breakeven_moved is breakeven, price
        assert position.trailing_active is trailing, price
        assert position.trailing_high_price == high, price
        assert (intent.reason if intent else None) == reason, price
        assert (intent.fraction if intent else None) == fraction, price


def test_legacy_atr_trailing_path_is_unchanged(settings):
    settings.trailing_stop.mode = "ATR"
    settings.take_profit.partial_enabled = False
    position = make_position(take_profit_price=D("110"))
    expected = [
        ("101", D("100.5"), False, None),
        ("102.5", D("101.5"), True, None),
        ("104", D("103"), True, None),
        ("103.2", D("103"), True, None),
        ("102.9", D("103"), True, ExitReason.TRAILING_STOP),
    ]
    for price, stop, trailing, reason in expected:
        _changes, intent = position_manager.refresh(None, position, D(price), settings, D("0.5"))
        assert position.stop_price == stop, price
        assert position.trailing_active is trailing, price
        assert (intent.reason if intent else None) == reason, price


def test_legacy_fixed_take_profit_and_stop_loss(settings):
    assert position_manager.evaluate_exit(make_position(), D("104"), settings).reason is ExitReason.TAKE_PROFIT
    assert position_manager.evaluate_exit(make_position(), D("97.9"), settings).reason is ExitReason.STOP_LOSS


# --- sizing ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "amount", "capped_by"),
    [
        (PositionSizingMode.FIXED_AMOUNT, D("10000.00"), None),
        (PositionSizingMode.PERCENT_OF_CAPITAL, D("10000.00"), None),
        (PositionSizingMode.RISK_BASED, D("15000.00"), "max_position_thb"),
        (PositionSizingMode.SIGNAL_WEIGHTED, D("11250.00"), None),
    ],
)
def test_legacy_sizing_modes_are_unchanged(settings, mode, amount, capped_by):
    settings.position_sizing_mode = mode
    result = size_position(
        settings, score=88, entry_price=D("100"), stop_price=D("97.3"),
        available_capital=D("50000"),
    )
    assert result.quote_amount == amount
    assert result.capped_by == capped_by


# --- risk manager ------------------------------------------------------------


def test_legacy_risk_approval_is_unchanged(settings):
    signal = StrategySignal(
        symbol="ETH_THB", strategy="m", score=90, decision=SignalDecision.BUY_CANDIDATE, price=D("100")
    )
    proposal = TradeProposal(
        symbol="ETH_THB", side=OrderSide.BUY, mode=TradingMode.PAPER, strategy="m",
        reference_price=D("100"), proposed_quote_amount=D("15000"),
        stop_price=D("97.3"), take_profit_price=D("105.4"), signal=signal, signal_id=1,
    )
    portfolio = PortfolioSnapshot(
        allocated_capital=D("50000"), deployed_capital=D("0"), gross_exposure=D("0"),
        open_position_count=0, positions_for_symbol=0,
        daily=DailyRiskState(trade_date=datetime.now(UTC).date(), mode="paper"),
        wallet_quote_available=D("50000"),
    )
    quality = MarketQuality(
        data_fresh=True, data_age_seconds=10, spread_pct=D("0.05"),
        quote_volume_24h=D("50000000"), orderbook_liquidity_thb=D("5000000"),
    )
    decision = risk_manager.evaluate_entry(
        proposal, portfolio, quality, settings, now=datetime(2026, 1, 5, 12, tzinfo=UTC)
    )
    assert decision.approved is True
    assert decision.approved_quote_amount == D("15000.00")
    assert decision.risk_amount_thb == D("405.00")
    assert decision.reward_risk == D("2")
    assert decision.reductions == []
    assert decision.rejections == []


# --- strategy levels -----------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "stop", "target"),
    [
        (StopLossMode.ATR, D("97.30"), D("105.400")),
        (StopLossMode.PERCENT, D("98.500"), D("103.0000")),
        (StopLossMode.TECHNICAL, D("96.8060"), D("106.38800")),
    ],
)
def test_legacy_strategy_levels_are_unchanged(settings, mode, stop, target):
    settings.stop_loss.mode = mode
    m15 = IndicatorSnapshot(timeframe="15m", candle_count=200, atr14=1.5, volatility_pct_20=0.8, support=97.0)
    context = MarketContext(
        symbol="ETH_THB", evaluated_at=datetime.now(UTC), snapshots={}, settings=settings,
        last_price=D("100"),
    )
    signal = StrategySignal(symbol="ETH_THB", strategy="m", score=90, decision=SignalDecision.BUY_CANDIDATE)
    MultiTimeframeMomentumStrategy._attach_levels(signal, context, m15)
    assert signal.suggested_stop == stop
    assert signal.suggested_take_profit == target
    # Documents finding F1: legacy reward/risk is always the configured 2.0.
    assert signal.reward_risk == D("2")


def test_legacy_wide_stop_is_tightened_to_cap(settings):
    """Documents finding F7: legacy tightens an over-wide ATR stop instead of rejecting."""
    m15 = IndicatorSnapshot(timeframe="15m", candle_count=200, atr14=5.0)
    context = MarketContext(
        symbol="ETH_THB", evaluated_at=datetime.now(UTC), snapshots={}, settings=settings,
        last_price=D("100"),
    )
    signal = StrategySignal(symbol="ETH_THB", strategy="m", score=90, decision=SignalDecision.BUY_CANDIDATE)
    MultiTimeframeMomentumStrategy._attach_levels(signal, context, m15)
    assert signal.suggested_stop == D("94.0")
    assert signal.suggested_take_profit == D("112.00")
    assert any("tightened" in r for r in signal.risks)
