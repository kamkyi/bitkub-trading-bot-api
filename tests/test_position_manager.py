"""Stop ratchets, trailing stops and exit triggers."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

from app.core.enums import ExitReason
from app.db.models import Position
from app.services.position_manager import position_manager, position_summary


def make_position(**overrides) -> Position:
    kwargs = {
        "id": 1,
        "symbol": "ETH_THB",
        "mode": "paper",
        "status": "OPEN",
        "base_qty": Decimal("1"),
        "initial_base_qty": Decimal("1"),
        "avg_entry_price": Decimal("100"),
        "cost_basis": Decimal("100"),
        "entry_fees": Decimal("0.25"),
        "exit_fees": Decimal("0"),
        "realized_pnl": Decimal("0"),
        "realized_proceeds": Decimal("0"),
        "stop_price": Decimal("98"),
        "initial_stop_price": Decimal("98"),
        "take_profit_price": Decimal("104"),
        "trailing_active": False,
        "trailing_high_price": Decimal("100"),
        "breakeven_moved": False,
        "partial_tp_taken": False,
        "opened_at": datetime.now(UTC),
    }
    kwargs.update(overrides)
    return Position(**kwargs)


def test_mark_to_market_tracks_the_high(settings):
    position = make_position()
    position_manager.mark_to_market(position, Decimal("103"))
    assert position.last_price == Decimal("103")
    assert position.trailing_high_price == Decimal("103")

    position_manager.mark_to_market(position, Decimal("101"))
    # The running high must not fall back.
    assert position.trailing_high_price == Decimal("103")


def test_breakeven_stop_moves_above_entry(settings):
    settings.trailing_stop.breakeven_enabled = True
    settings.trailing_stop.breakeven_trigger_pct = Decimal("1.0")
    position = make_position()

    position_manager.update_stops(position, Decimal("100.5"), settings)
    assert position.breakeven_moved is False  # only +0.5%

    changes = position_manager.update_stops(position, Decimal("101.5"), settings)
    assert position.breakeven_moved is True
    # Sits above entry so the round-trip fee is covered.
    assert position.stop_price > Decimal("100")
    assert any("break-even" in c for c in changes)


def test_trailing_stop_ratchets_up_only(settings):
    settings.trailing_stop.enabled = True
    settings.trailing_stop.mode = "PERCENT"
    settings.trailing_stop.activation_pct = Decimal("1.0")
    settings.trailing_stop.trail_pct = Decimal("2.0")
    settings.trailing_stop.breakeven_enabled = False
    position = make_position()

    position_manager.mark_to_market(position, Decimal("110"))
    position_manager.update_stops(position, Decimal("110"), settings)
    first_stop = position.stop_price
    assert position.trailing_active is True
    assert first_stop == Decimal("110") * Decimal("0.98")

    # Price falls back: the stop must not widen.
    position_manager.mark_to_market(position, Decimal("105"))
    position_manager.update_stops(position, Decimal("105"), settings)
    assert position.stop_price == first_stop

    # Price makes a new high: the stop follows it up.
    position_manager.mark_to_market(position, Decimal("120"))
    position_manager.update_stops(position, Decimal("120"), settings)
    assert position.stop_price > first_stop


def test_atr_trailing_mode(settings):
    settings.trailing_stop.enabled = True
    settings.trailing_stop.mode = "ATR"
    settings.trailing_stop.activation_pct = Decimal("0.5")
    settings.trailing_stop.atr_multiplier = Decimal("2")
    settings.trailing_stop.breakeven_enabled = False
    position = make_position()

    position_manager.mark_to_market(position, Decimal("110"))
    position_manager.update_stops(position, Decimal("110"), settings, atr=Decimal("1"))
    assert position.stop_price == Decimal("108")  # 110 - 2*1


def test_stop_loss_triggers_exit(settings):
    position = make_position(stop_price=Decimal("98"))
    intent = position_manager.evaluate_exit(position, Decimal("97.5"), settings)
    assert intent is not None
    assert intent.reason is ExitReason.STOP_LOSS
    assert intent.fraction is None
    assert "stop" in intent.explanation.lower()


def test_trailing_stop_is_reported_distinctly(settings):
    position = make_position(stop_price=Decimal("105"), trailing_active=True)
    intent = position_manager.evaluate_exit(position, Decimal("104"), settings)
    assert intent is not None
    assert intent.reason is ExitReason.TRAILING_STOP


def test_take_profit_triggers_full_exit(settings):
    position = make_position(take_profit_price=Decimal("104"))
    intent = position_manager.evaluate_exit(position, Decimal("104.5"), settings)
    assert intent is not None
    assert intent.reason is ExitReason.TAKE_PROFIT
    assert intent.fraction is None


def test_partial_take_profit_closes_a_fraction(settings):
    settings.take_profit.partial_enabled = True
    settings.take_profit.partial_trigger_pct = Decimal("1.5")
    settings.take_profit.partial_close_fraction = Decimal("0.5")
    settings.take_profit.target_pct = Decimal("5.0")
    position = make_position(take_profit_price=Decimal("110"))

    intent = position_manager.evaluate_exit(position, Decimal("102"), settings)
    assert intent is not None
    assert intent.reason is ExitReason.PARTIAL_TAKE_PROFIT
    assert intent.fraction == Decimal("0.5")


def test_partial_take_profit_only_fires_once(settings):
    settings.take_profit.partial_enabled = True
    settings.take_profit.partial_trigger_pct = Decimal("1.5")
    settings.take_profit.target_pct = Decimal("5.0")
    position = make_position(take_profit_price=Decimal("110"), partial_tp_taken=True)
    assert position_manager.evaluate_exit(position, Decimal("102"), settings) is None


def test_stop_is_checked_before_take_profit(settings):
    """Protecting capital outranks capturing profit."""
    position = make_position(stop_price=Decimal("105"), take_profit_price=Decimal("104"))
    intent = position_manager.evaluate_exit(position, Decimal("104.5"), settings)
    assert intent is not None
    assert intent.reason in {ExitReason.STOP_LOSS, ExitReason.TRAILING_STOP}


def test_no_exit_while_inside_the_band(settings):
    settings.take_profit.partial_enabled = False
    position = make_position(stop_price=Decimal("98"), take_profit_price=Decimal("104"))
    assert position_manager.evaluate_exit(position, Decimal("101"), settings) is None


def test_closed_position_produces_no_exit(settings):
    position = make_position(status="CLOSED", base_qty=Decimal("0"))
    assert position_manager.evaluate_exit(position, Decimal("90"), settings) is None


def test_position_summary_reports_unrealised_pnl():
    position = make_position(
        base_qty=Decimal("2"), initial_base_qty=Decimal("4"),
        avg_entry_price=Decimal("100"), cost_basis=Decimal("200"),
        last_price=Decimal("90"),
    )
    summary = position_summary(position, Decimal("110"))
    assert summary["unrealized_pnl"] == "20.00"
    assert summary["unrealized_pct"] == "10.00"
    assert summary["symbol"] == "ETH_THB"
    assert summary["initial_cost_basis"] == "400.00"
    assert summary["remaining_cost_basis"] == "200"
    assert summary["market_value"] == "220.00"
    assert summary["gross_exposure"] == "220.00"  # uses the supplied reference, not stale 90
    assert summary["remaining_fraction_pct"] == "50.00"
    assert summary["price_source"] == "REFERENCE"
