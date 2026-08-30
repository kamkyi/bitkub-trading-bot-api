"""Indicator correctness against hand-computable reference values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.core.enums import Timeframe
from app.indicators import core
from app.indicators.engine import IndicatorEngine, candles_to_frame


def test_sma_matches_arithmetic_mean():
    series = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    assert core.sma(series, 3).iloc[-1] == pytest.approx((8 + 9 + 10) / 3)
    # Warm-up positions must be NaN, never silently filled.
    assert math.isnan(core.sma(series, 3).iloc[1])


def test_ema_warmup_and_recursion():
    series = pd.Series(np.arange(1, 21, dtype=float))
    ema = core.ema(series, 5)
    assert math.isnan(ema.iloc[3])
    assert not math.isnan(ema.iloc[4])
    # Verify one recursion step: EMA_t = price*k + EMA_{t-1}*(1-k)
    k = 2 / (5 + 1)
    expected = series.iloc[5] * k + ema.iloc[4] * (1 - k)
    assert ema.iloc[5] == pytest.approx(expected)


def test_ema_of_constant_series_is_the_constant():
    series = pd.Series([42.0] * 60)
    assert core.ema(series, 20).iloc[-1] == pytest.approx(42.0)


def test_rsi_boundaries():
    rising = pd.Series(np.arange(1, 60, dtype=float))
    assert core.rsi(rising, 14).iloc[-1] == pytest.approx(100.0)

    falling = pd.Series(np.arange(60, 1, -1, dtype=float))
    assert core.rsi(falling, 14).iloc[-1] == pytest.approx(0.0, abs=1e-9)

    flat = pd.Series([7.0] * 60)
    assert core.rsi(flat, 14).iloc[-1] == pytest.approx(50.0)


def test_rsi_stays_within_range():
    rng = np.random.default_rng(11)
    series = pd.Series(100 + rng.normal(0, 2, 400).cumsum())
    values = core.rsi(series, 14).dropna()
    assert values.between(0, 100).all()


def test_macd_relationship():
    rng = np.random.default_rng(5)
    series = pd.Series(100 + rng.normal(0, 1, 300).cumsum())
    line, signal, hist = core.macd(series)
    # Histogram is by definition line minus signal.
    assert (hist.dropna() - (line - signal).dropna()).abs().max() == pytest.approx(0, abs=1e-9)


def test_true_range_uses_previous_close():
    high = pd.Series([10, 12, 13, 12, 14], dtype=float)
    low = pd.Series([8, 9, 11, 10, 12], dtype=float)
    close = pd.Series([9, 11, 12, 11, 13], dtype=float)
    assert list(core.true_range(high, low, close)) == [2.0, 3.0, 2.0, 2.0, 3.0]


def test_atr_of_constant_range_equals_that_range():
    n = 60
    high = pd.Series([11.0] * n)
    low = pd.Series([9.0] * n)
    close = pd.Series([10.0] * n)
    assert core.atr(high, low, close, 14).iloc[-1] == pytest.approx(2.0, abs=1e-6)


def test_volume_ratio_detects_expansion():
    """The 20-bar average includes the current bar, so a 300 spike against a
    100 baseline gives 300 / ((19*100 + 300)/20) = 300/110."""
    volume = pd.Series([100.0] * 30 + [300.0])
    ratio = core.volume_ratio(volume, 20).iloc[-1]
    assert ratio == pytest.approx(300 / 110)
    assert ratio > 1.0  # what the strategy actually gates on

    flat = pd.Series([100.0] * 30)
    assert core.volume_ratio(flat, 20).iloc[-1] == pytest.approx(1.0)


def test_momentum_pct():
    series = pd.Series([100.0] * 10 + [110.0])
    assert core.momentum_pct(series, 10).iloc[-1] == pytest.approx(10.0)


def test_breakout_detection():
    closes = [10.0] * 25 + [15.0]
    highs = [10.5] * 25 + [15.2]
    lows = [9.5] * 25 + [14.0]
    state = core.breakout_state(pd.Series(closes), pd.Series(highs), pd.Series(lows), 20)
    assert state["breakout_up"] is True
    assert state["breakout_down"] is False


def test_no_breakout_inside_range():
    rng = np.random.default_rng(3)
    values = 100 + rng.normal(0, 0.1, 40)
    state = core.breakout_state(pd.Series(values), pd.Series(values + 0.5), pd.Series(values - 0.5), 20)
    assert state["breakout_up"] is False


def test_indicators_are_deterministic():
    """Same input must always produce the same output — the backtest depends on it."""
    rng = np.random.default_rng(99)
    series = pd.Series(100 + rng.normal(0, 1, 300).cumsum())
    first = core.rsi(series, 14).iloc[-1]
    second = core.rsi(series.copy(), 14).iloc[-1]
    assert first == second


def test_engine_snapshot_incomplete_without_history():
    engine = IndicatorEngine()
    frame = pd.DataFrame(
        {
            "open_time": pd.date_range("2026-01-01", periods=10, freq="5min", tz="UTC"),
            "open": [1.0] * 10, "high": [1.0] * 10, "low": [1.0] * 10,
            "close": [1.0] * 10, "volume": [1.0] * 10,
        }
    )
    snapshot = engine.compute(frame, Timeframe.M5)
    assert snapshot.complete is False
    assert snapshot.candle_count == 10
    # Must not fabricate indicator values it cannot compute.
    assert snapshot.ema200 is None


def test_engine_snapshot_complete_with_history():
    rng = np.random.default_rng(7)
    n = 260
    closes = 100 + rng.normal(0, 0.5, n).cumsum()
    frame = pd.DataFrame(
        {
            "open_time": pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"),
            "open": closes, "high": closes + 0.5, "low": closes - 0.5,
            "close": closes, "volume": rng.uniform(50, 150, n),
        }
    )
    snapshot = IndicatorEngine().compute(frame, Timeframe.M5)
    assert snapshot.complete is True
    assert snapshot.ema200 is not None and snapshot.rsi14 is not None and snapshot.atr14 is not None
    # JSON-serialisable, so it can be persisted alongside the signal.
    import json

    json.dumps(snapshot.to_dict())


def test_candles_to_frame_deduplicates_and_sorts():
    from datetime import UTC, datetime
    from decimal import Decimal

    from app.exchanges.base import OHLCV

    t1 = datetime(2026, 1, 1, tzinfo=UTC)
    t2 = datetime(2026, 1, 1, 0, 5, tzinfo=UTC)
    d = Decimal
    candles = [
        OHLCV(t2, d("2"), d("2"), d("2"), d("2"), d("1")),
        OHLCV(t1, d("1"), d("1"), d("1"), d("1"), d("1")),
        OHLCV(t2, d("3"), d("3"), d("3"), d("3"), d("1")),  # duplicate timestamp
    ]
    frame = candles_to_frame(candles)
    assert len(frame) == 2
    assert list(frame["open_time"]) == [t1, t2]
    assert frame["close"].iloc[-1] == 3.0  # last write wins
