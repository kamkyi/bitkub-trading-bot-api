"""Backtesting: shared rules with live, honest costs, correct metrics."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np

from app.core.enums import Timeframe
from app.exchanges.base import OHLCV
from app.services import candle_store
from app.services.backtest import BacktestConfig, Backtester, to_json, trades_to_csv


def seed_candles(db, symbol: str, timeframe: Timeframe, n: int, *, drift: float, seed: int = 3):
    """Generate a deterministic trending series."""
    rng = np.random.default_rng(seed)
    base = datetime(2026, 1, 1, tzinfo=UTC)
    closes = 100 + np.arange(n) * drift + rng.normal(0, 0.08, n).cumsum()
    candles = [
        OHLCV(
            open_time=base + timedelta(seconds=timeframe.seconds * i),
            open=Decimal(str(round(closes[i], 4))),
            high=Decimal(str(round(closes[i] + 0.4, 4))),
            low=Decimal(str(round(closes[i] - 0.4, 4))),
            close=Decimal(str(round(closes[i], 4))),
            volume=Decimal(str(round(float(rng.uniform(80, 200)), 4))),
        )
        for i in range(n)
    ]
    candle_store.upsert_candles(db, symbol, timeframe, candles)


def seed_all(db, symbol="ETH_THB", *, drift=0.05, n=400, seed=3):
    for timeframe in (Timeframe.H1, Timeframe.M15, Timeframe.M5):
        seed_candles(db, symbol, timeframe, n, drift=drift, seed=seed)
    db.commit()


def test_backtest_runs_and_reports_metrics(db, session_factory, settings):
    seed_all(db)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5,
                           initial_capital=Decimal("50000"))
    )
    metrics = output.metrics
    for key in (
        "starting_capital", "ending_capital", "net_profit", "gross_profit", "fees",
        "trades", "wins", "losses", "win_rate_pct", "average_win", "average_loss",
        "profit_factor", "expectancy", "max_drawdown", "largest_win", "largest_loss",
        "consecutive_wins", "consecutive_losses", "sharpe_like",
    ):
        assert key in metrics, f"missing metric: {key}"
    assert metrics["starting_capital"] == "50000.00"


def test_no_data_produces_a_clear_warning_not_a_crash(db, session_factory, settings):
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["NOTHING_THB"], timeframe=Timeframe.M5)
    )
    assert output.metrics["trades"] == 0
    assert any("Backfill market data" in w for w in output.warnings)


def test_fees_are_charged_on_every_trade(db, session_factory, settings):
    seed_all(db, drift=0.12, n=500)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5,
                           initial_capital=Decimal("50000"))
    )
    if output.metrics["trades"] > 0:
        assert Decimal(output.metrics["fees"]) > 0
        for trade in output.trades:
            assert Decimal(trade["entry_fee"]) > 0
            assert Decimal(trade["exit_fee"]) > 0
            # NET is always gross minus both fees.
            assert Decimal(trade["net_pnl"]) == (
                Decimal(trade["gross_pnl"]) - Decimal(trade["entry_fee"]) - Decimal(trade["exit_fee"])
            )


def test_zero_fee_configuration_produces_better_results(db, session_factory, settings):
    """Proves the fee model actually affects the outcome."""
    seed_all(db, drift=0.12, n=500)
    with_fees = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5)
    )
    settings.trading_fee_rate = Decimal("0")
    settings.estimated_slippage_rate = Decimal("0")
    without_fees = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5)
    )
    if with_fees.metrics["trades"] > 0:
        assert Decimal(without_fees.metrics["net_profit"]) > Decimal(with_fees.metrics["net_profit"])


def test_backtest_is_deterministic(db, session_factory, settings):
    seed_all(db, drift=0.1, n=450)
    config = BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5)
    first = Backtester(settings).run(db, config)
    second = Backtester(settings).run(db, config)
    assert first.metrics["net_profit"] == second.metrics["net_profit"]
    assert first.metrics["trades"] == second.metrics["trades"]


def test_backtest_respects_the_position_limit(db, session_factory, settings):
    settings.max_simultaneous_positions = 1
    seed_all(db, drift=0.1, n=450)
    seed_all(db, symbol="SOL_THB", drift=0.1, n=450, seed=9)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB", "SOL_THB"], timeframe=Timeframe.M5)
    )
    for point in output.equity_curve:
        assert point["open_positions"] <= 1


def test_backtest_uses_the_same_strategy_registry(db, session_factory, settings):
    from app.core.errors import NotFoundError

    seed_all(db)
    try:
        Backtester(settings).run(
            db,
            BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5,
                           strategy_name="does_not_exist"),
        )
    except NotFoundError as exc:
        assert "Unknown strategy" in str(exc)
    else:
        raise AssertionError("an unknown strategy should not be silently accepted")


def test_equity_curve_is_produced(db, session_factory, settings):
    seed_all(db)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5,
                           initial_capital=Decimal("50000"))
    )
    assert output.equity_curve
    for point in output.equity_curve:
        assert {"timestamp", "equity", "cash", "open_positions"} <= set(point)


def test_metrics_are_internally_consistent(db, session_factory, settings):
    seed_all(db, drift=0.09, n=500)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5,
                           initial_capital=Decimal("50000"))
    )
    m = output.metrics
    assert m["wins"] + m["losses"] <= m["trades"]
    assert Decimal(m["ending_capital"]) == Decimal(m["starting_capital"]) + Decimal(m["net_profit"])
    assert Decimal(m["max_drawdown"]) >= 0


def test_exports_are_wellformed(db, session_factory, settings):
    import json

    seed_all(db, drift=0.1, n=450)
    output = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5)
    )
    payload = json.loads(to_json(output.metrics, output.trades, output.equity_curve))
    assert {"metrics", "trades", "equity_curve"} <= set(payload)

    csv_text = trades_to_csv(output.trades)
    assert csv_text.splitlines()[0]
    if output.trades:
        assert len(csv_text.strip().splitlines()) == len(output.trades) + 1


def test_empty_trades_csv_still_has_a_header():
    assert trades_to_csv([]).startswith("symbol,")


def test_simulated_position_shares_the_live_exit_rules(settings):
    """SimPosition must satisfy the interface PositionManager operates on."""
    from app.services.backtest import SimPosition
    from app.services.position_manager import position_manager

    position = SimPosition(
        id=1, symbol="ETH_THB", base_qty=Decimal("1"), initial_base_qty=Decimal("1"),
        avg_entry_price=Decimal("100"), cost_basis=Decimal("100"), entry_fees=Decimal("0.25"),
        stop_price=Decimal("98"), take_profit_price=Decimal("104"),
        opened_at=datetime.now(UTC), trailing_high_price=Decimal("100"),
    )
    position_manager.mark_to_market(position, Decimal("103"))
    assert position.trailing_high_price == Decimal("103")

    settings.trailing_stop.enabled = True
    settings.trailing_stop.activation_pct = Decimal("1.0")
    changes = position_manager.update_stops(position, Decimal("103"), settings)
    assert changes
    assert position_manager.evaluate_exit(position, Decimal("97"), settings) is not None
