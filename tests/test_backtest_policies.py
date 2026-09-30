"""Backtest: LEGACY unchanged; AUTO runs the live adaptive entry/exit code."""

from __future__ import annotations

import time
from decimal import Decimal

import pytest

from app.core.enums import PolicyMode, SignalDecision, Timeframe
from app.services.backtest import BacktestConfig, Backtester
from app.services.strategy import registry
from app.services.strategy.base import MarketContext, Strategy, StrategySignal
from tests.test_backtest import seed_all


class AlwaysCandidate(Strategy):
    """Test-only strategy: always a BUY_CANDIDATE, so the POLICY is what is tested."""

    name = "test_always_candidate"
    display_name = "Always candidate (test)"
    description = "Test double."
    required_timeframes = (Timeframe.H1, Timeframe.M15, Timeframe.M5)

    def evaluate(self, context: MarketContext) -> StrategySignal:
        price = context.last_price
        return StrategySignal(
            symbol=context.symbol, strategy=self.name, score=90,
            decision=SignalDecision.BUY_CANDIDATE, price=price,
            suggested_stop=price * Decimal("0.98"), suggested_take_profit=price * Decimal("1.04"),
        )


def seed_aligned(db, symbol: str = "ETH_THB", *, hours: int = 300, drift_per_hour: float = 0.3,
                 swing: float = 3.0, seed: int = 5) -> None:
    """All three timeframes over the SAME time span (unlike tests.test_backtest.seed_all),
    so the 210-bar warm-up is satisfied and trades can actually happen. A slow sine
    swing gives rises, reversals and stop-outs."""
    import math
    from datetime import UTC, datetime, timedelta

    import numpy as np

    from app.exchanges.base import OHLCV
    from app.services import candle_store

    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for timeframe in (Timeframe.H1, Timeframe.M15, Timeframe.M5):
        step_h = timeframe.seconds / 3600
        n = int(hours / step_h)
        candles = []
        for i in range(n):
            t = i * step_h
            mid = 100 + drift_per_hour * t + swing * math.sin(t / 18) + float(rng.normal(0, 0.05))
            o, c = mid - 0.05, mid + 0.05
            candles.append(OHLCV(
                open_time=start + timedelta(seconds=timeframe.seconds * i),
                open=Decimal(str(round(o, 4))), high=Decimal(str(round(max(o, c) + 0.25, 4))),
                low=Decimal(str(round(min(o, c) - 0.25, 4))), close=Decimal(str(round(c, 4))),
                volume=Decimal("100"),
            ))
        candle_store.upsert_candles(db, symbol, timeframe, candles)
    db.commit()


@pytest.fixture
def always_candidate(monkeypatch):
    monkeypatch.setitem(registry._REGISTRY, AlwaysCandidate.name, AlwaysCandidate())
    return AlwaysCandidate.name


def run(db, settings, policy: PolicyMode, strategy: str = "multi_timeframe_momentum", **kw):
    return Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5, strategy_name=strategy,
                           initial_capital=Decimal("50000"), policy=policy, **kw)
    )


def test_legacy_backtest_is_unchanged_by_the_policy_option(db, session_factory, settings):
    seed_all(db)
    default = Backtester(settings).run(
        db, BacktestConfig(symbols=["ETH_THB"], timeframe=Timeframe.M5, initial_capital=Decimal("50000"))
    )
    explicit = run(db, settings, PolicyMode.LEGACY)
    assert default.metrics == explicit.metrics
    assert default.trades == explicit.trades
    assert all("r_multiple" not in t for t in default.trades)


def test_auto_backtest_trades_with_the_adaptive_policy(db, session_factory, settings, always_candidate):
    seed_aligned(db)
    legacy = run(db, settings, PolicyMode.LEGACY, strategy=always_candidate, max_bars=600)
    auto = run(db, settings, PolicyMode.AUTO, strategy=always_candidate, max_bars=600)

    assert legacy.trades and auto.trades, "both policies must actually trade in this scenario"
    assert auto.metrics["policy"] == "AUTO"
    assert any("BTC regime is held NEUTRAL" in w for w in auto.warnings)
    assert all(t["exit_reason"] != "TAKE_PROFIT" for t in auto.trades)   # no fixed full target
    closed = [t for t in auto.trades if t["exit_reason"] != "END_OF_BACKTEST"]
    assert closed and all("r_multiple" in t for t in closed)
    assert auto.metrics["average_r"] is not None
    # Stops are different by construction: legacy -2% vs adaptive ATR/structure.
    assert legacy.trades[0]["base_qty"] != auto.trades[0]["base_qty"]


def test_auto_backtest_is_deterministic(db, session_factory, settings, always_candidate):
    seed_aligned(db)
    first = run(db, settings, PolicyMode.AUTO, strategy=always_candidate, max_bars=600)
    second = run(db, settings, PolicyMode.AUTO, strategy=always_candidate, max_bars=600)
    assert first.trades and first.metrics == second.metrics and first.trades == second.trades


def test_auto_backtest_scales_reasonably(db, session_factory, settings, always_candidate):
    seed_aligned(db)
    started = time.perf_counter()
    output = run(db, settings, PolicyMode.AUTO, strategy=always_candidate, max_bars=1200)
    assert output.trades
    assert time.perf_counter() - started < 60
