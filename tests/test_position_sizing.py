"""Position sizing across all four modes, and the caps that constrain them."""

from __future__ import annotations

from decimal import Decimal

from app.core.enums import PositionSizingMode
from app.services.position_sizing import size_position

ENTRY = Decimal("100")
STOP = Decimal("99")  # 1% stop


def test_fixed_amount_mode(settings):
    settings.position_sizing_mode = PositionSizingMode.FIXED_AMOUNT
    settings.default_position_thb = Decimal("8000")
    result = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=STOP,
        available_capital=Decimal("50000"),
    )
    assert result.quote_amount == Decimal("8000.00")


def test_percent_of_capital_mode(settings):
    settings.position_sizing_mode = PositionSizingMode.PERCENT_OF_CAPITAL
    settings.position_pct_of_capital = Decimal("20")
    result = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=STOP,
        available_capital=Decimal("50000"),
    )
    # 20% of 50,000 = 10,000
    assert result.quote_amount == Decimal("10000.00")


def test_risk_based_mode_sizes_to_the_risk_budget(settings):
    settings.position_sizing_mode = PositionSizingMode.RISK_BASED
    settings.max_risk_per_trade_pct = Decimal("1.0")  # 500 THB on 50,000
    settings.max_position_thb = Decimal("50000")
    result = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=STOP,
        available_capital=Decimal("50000"),
    )
    # Risking 500 THB over a 1% stop => 50,000 THB position.
    assert result.quote_amount == Decimal("50000.00")


def test_risk_based_mode_widens_position_for_a_tighter_stop(settings):
    settings.position_sizing_mode = PositionSizingMode.RISK_BASED
    settings.max_position_thb = Decimal("50000")
    tight = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=Decimal("99.5"),
        available_capital=Decimal("50000"),
    )
    wide = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=Decimal("95"),
        available_capital=Decimal("50000"),
    )
    assert tight.quote_amount > wide.quote_amount


def test_risk_based_mode_without_a_stop_falls_back_to_the_minimum(settings):
    settings.position_sizing_mode = PositionSizingMode.RISK_BASED
    result = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=None,
        available_capital=Decimal("50000"),
    )
    assert result.quote_amount == settings.min_position_thb
    assert any("valid stop" in r for r in result.reasoning)


def test_signal_weighted_mode_scales_with_score(settings):
    settings.position_sizing_mode = PositionSizingMode.SIGNAL_WEIGHTED
    settings.max_position_thb = Decimal("15000")

    top = size_position(settings, score=95, entry_price=ENTRY, stop_price=STOP,
                        available_capital=Decimal("50000"))
    mid = size_position(settings, score=87, entry_price=ENTRY, stop_price=STOP,
                        available_capital=Decimal("50000"))
    low = size_position(settings, score=81, entry_price=ENTRY, stop_price=STOP,
                        available_capital=Decimal("50000"))

    assert top.quote_amount == Decimal("15000.00")
    assert mid.quote_amount == Decimal("11250.00")
    assert low.quote_amount == Decimal("7500.00")
    assert top.quote_amount > mid.quote_amount > low.quote_amount


def test_signal_weighted_below_all_tiers_is_zero(settings):
    settings.position_sizing_mode = PositionSizingMode.SIGNAL_WEIGHTED
    result = size_position(settings, score=50, entry_price=ENTRY, stop_price=STOP,
                           available_capital=Decimal("50000"))
    assert result.quote_amount == Decimal("0")


def test_max_position_caps_every_mode(settings):
    settings.position_sizing_mode = PositionSizingMode.PERCENT_OF_CAPITAL
    settings.position_pct_of_capital = Decimal("90")
    settings.max_position_thb = Decimal("15000")
    result = size_position(settings, score=90, entry_price=ENTRY, stop_price=STOP,
                           available_capital=Decimal("50000"))
    assert result.quote_amount == Decimal("15000.00")
    assert result.capped_by == "max_position_thb"


def test_available_capital_caps_size(settings):
    settings.position_sizing_mode = PositionSizingMode.FIXED_AMOUNT
    settings.default_position_thb = Decimal("10000")
    result = size_position(settings, score=90, entry_price=ENTRY, stop_price=STOP,
                           available_capital=Decimal("3000"))
    assert result.quote_amount == Decimal("3000.00")
    assert result.capped_by == "available_capital"


def test_per_market_override_lowers_the_ceiling(settings):
    settings.position_sizing_mode = PositionSizingMode.FIXED_AMOUNT
    settings.default_position_thb = Decimal("10000")
    result = size_position(
        settings, score=90, entry_price=ENTRY, stop_price=STOP,
        available_capital=Decimal("50000"), max_position_override=Decimal("2000"),
    )
    assert result.quote_amount == Decimal("2000.00")


def test_result_below_minimum_returns_zero(settings):
    settings.position_sizing_mode = PositionSizingMode.FIXED_AMOUNT
    settings.min_position_thb = Decimal("500")
    result = size_position(settings, score=90, entry_price=ENTRY, stop_price=STOP,
                           available_capital=Decimal("100"))
    assert result.quote_amount == Decimal("0")


def test_sizing_always_explains_itself(settings):
    result = size_position(settings, score=90, entry_price=ENTRY, stop_price=STOP,
                           available_capital=Decimal("50000"))
    assert result.reasoning
    assert all(isinstance(r, str) and r for r in result.reasoning)
