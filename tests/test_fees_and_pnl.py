"""Fee, slippage and NET P&L arithmetic. Everything here is Decimal."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.core.enums import OrderSide
from app.services.fees import (
    FeeModel,
    compute_trade_pnl,
    infrastructure_cost_for_period,
    q_down,
    q_money,
)


def test_fee_is_a_percentage_of_notional():
    model = FeeModel(fee_rate=Decimal("0.0025"))
    assert model.fee_on(Decimal("10000")) == Decimal("25.00")
    assert model.entry_fee(Decimal("15000")) == Decimal("37.50")


def test_round_trip_cost_includes_both_fees_and_both_slippage_legs():
    model = FeeModel(fee_rate=Decimal("0.0025"), slippage_rate=Decimal("0.001"))
    assert model.round_trip_cost_rate == Decimal("0.0070")
    assert model.breakeven_move_pct() == Decimal("0.7000")


def test_slippage_is_always_adverse():
    model = FeeModel(slippage_rate=Decimal("0.002"))
    assert model.expected_fill_price(Decimal("100"), OrderSide.BUY) == Decimal("100.200")
    assert model.expected_fill_price(Decimal("100"), OrderSide.SELL) == Decimal("99.800")


def test_base_qty_accounts_for_the_entry_fee():
    """Spending 10,000 THB does not buy 10,000 THB worth of crypto."""
    model = FeeModel(fee_rate=Decimal("0.0025"))
    qty = model.base_qty_for_quote(Decimal("10000"), Decimal("1000000"))
    assert qty == Decimal("0.00997500")  # (10000 - 25) / 1_000_000


def test_base_quantities_round_down():
    """Never claim to hold more crypto than was actually received."""
    assert q_down(Decimal("0.123456789")) == Decimal("0.12345678")


def test_net_pnl_subtracts_both_fees():
    result = compute_trade_pnl(
        base_qty=Decimal("0.01"),
        entry_price=Decimal("1000000"),
        exit_price=Decimal("1020000"),
        entry_fee=Decimal("25"),
        exit_fee=Decimal("25.50"),
    )
    assert result.gross_pnl == Decimal("200.00")
    assert result.net_pnl == Decimal("149.50")
    assert result.return_pct == Decimal("1.50")


def test_a_small_winner_is_actually_a_loser_after_fees():
    """The whole reason NET is the headline number."""
    model = FeeModel(fee_rate=Decimal("0.0025"))
    qty = Decimal("1")
    entry, exit_price = Decimal("100"), Decimal("100.30")  # +0.3% move
    result = compute_trade_pnl(
        base_qty=qty,
        entry_price=entry,
        exit_price=exit_price,
        entry_fee=model.entry_fee(entry * qty),
        exit_fee=model.exit_fee(exit_price * qty),
    )
    assert result.gross_pnl > 0
    assert result.net_pnl < 0


def test_losing_trade_net_is_worse_than_gross():
    result = compute_trade_pnl(
        base_qty=Decimal("1"), entry_price=Decimal("100"), exit_price=Decimal("98"),
        entry_fee=Decimal("0.25"), exit_fee=Decimal("0.245"),
    )
    assert result.gross_pnl == Decimal("-2.00")
    assert result.net_pnl == Decimal("-2.50")


def test_slippage_cost_is_reported_but_not_double_counted():
    result = compute_trade_pnl(
        base_qty=Decimal("1"), entry_price=Decimal("100"), exit_price=Decimal("110"),
        entry_fee=Decimal("0.25"), exit_fee=Decimal("0.275"), slippage_cost=Decimal("5"),
    )
    # Slippage is already inside the fill prices; it must not be deducted again.
    assert result.net_pnl == Decimal("9.48")
    assert result.slippage_cost == Decimal("5")


def test_infrastructure_cost_is_prorated_not_charged_per_day():
    """A month of server cost must never be billed against a single day."""
    monthly = Decimal("600")
    one_day = infrastructure_cost_for_period(monthly, 1)
    thirty = infrastructure_cost_for_period(monthly, 30)
    assert one_day == Decimal("19.71")
    assert thirty == Decimal("591.33")
    assert one_day < monthly / 10
    assert infrastructure_cost_for_period(monthly, 0) == Decimal("0")


def test_fee_model_rejects_absurd_rates():
    with pytest.raises(ValueError):
        FeeModel(fee_rate=Decimal("0.5"))
    with pytest.raises(ValueError):
        FeeModel(slippage_rate=Decimal("-0.1"))


def test_money_rounds_to_satang():
    assert q_money(Decimal("10.005")) == Decimal("10.01")
    assert q_money(Decimal("10.004")) == Decimal("10.00")


def test_zero_fee_configuration_is_allowed():
    model = FeeModel(fee_rate=Decimal("0"), slippage_rate=Decimal("0"))
    assert model.breakeven_move_pct() == Decimal("0")
    assert model.base_qty_for_quote(Decimal("100"), Decimal("10")) == Decimal("10.00000000")
