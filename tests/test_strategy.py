"""Multi-timeframe strategy scoring and explainability."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pandas as pd

from app.core.enums import SignalDecision, StopLossMode, Timeframe
from app.indicators.engine import IndicatorEngine
from app.services.strategy.base import MarketContext, MarketRegime
from app.services.strategy.multi_timeframe_momentum import MultiTimeframeMomentumStrategy

STRATEGY = MultiTimeframeMomentumStrategy()
ENGINE = IndicatorEngine()


def build_frame(n: int = 260, drift: float = 0.0, volume_spike: bool = False, seed: int = 1):
    rng = np.random.default_rng(seed)
    closes = 100 + np.arange(n) * drift + rng.normal(0, 0.05, n).cumsum()
    volume = rng.uniform(90, 110, n)
    if volume_spike:
        volume[-1] = 400
    return pd.DataFrame(
        {
            "open_time": pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC"),
            "open": closes, "high": closes + 0.3, "low": closes - 0.3,
            "close": closes, "volume": volume,
        }
    )


def make_context(settings, *, drift: float, volume_spike: bool = False, fresh: bool = True,
                 spread=Decimal("0.05"), regime_label: str = "BULLISH", seed: int = 1):
    snapshots = {}
    for timeframe in (Timeframe.H1, Timeframe.M15, Timeframe.M5):
        frame = build_frame(drift=drift, volume_spike=volume_spike, seed=seed)
        snapshots[timeframe] = ENGINE.compute(frame, timeframe)
    return MarketContext(
        symbol="ETH_THB",
        evaluated_at=datetime.now(UTC),
        snapshots=snapshots,
        settings=settings,
        last_price=Decimal(str(round(float(snapshots[Timeframe.M5].last_close), 4))),
        spread_pct=spread,
        quote_volume_24h=Decimal("50000000"),
        data_age_seconds=5 if fresh else 900,
        data_fresh=fresh,
        regime=MarketRegime(label=regime_label, detail="test"),
    )


def test_uptrend_scores_higher_than_downtrend(settings):
    up = STRATEGY.evaluate(make_context(settings, drift=0.06, volume_spike=True))
    down = STRATEGY.evaluate(make_context(settings, drift=-0.06))
    assert up.score > down.score
    assert down.score < 60


def test_score_is_bounded(settings):
    for drift in (-0.2, -0.05, 0.0, 0.05, 0.2):
        signal = STRATEGY.evaluate(make_context(settings, drift=drift))
        assert 0 <= signal.score <= 100


def test_stale_data_suppresses_scoring_entirely(settings):
    """Stale data must not produce a tradeable score under any circumstances."""
    signal = STRATEGY.evaluate(make_context(settings, drift=0.1, fresh=False))
    assert signal.score == 0
    assert signal.decision is SignalDecision.WAIT
    assert any("stale" in r.lower() for r in signal.risks)


def test_missing_timeframe_produces_wait(settings):
    context = make_context(settings, drift=0.06)
    del context.snapshots[Timeframe.H1]
    signal = STRATEGY.evaluate(context)
    assert signal.decision is SignalDecision.WAIT
    assert signal.score == 0
    assert any("Insufficient candle history" in r for r in signal.risks)


def test_no_single_indicator_can_reach_the_threshold(settings):
    """Any one block maxes out well below the 80-point entry threshold."""
    from app.services.strategy.multi_timeframe_momentum import (
        CONFIRM_MAX,
        CONTEXT_MAX,
        TIMING_MAX,
        TREND_MAX,
    )
    assert TREND_MAX + CONFIRM_MAX + TIMING_MAX + CONTEXT_MAX == 100
    for block in (TREND_MAX, CONFIRM_MAX, TIMING_MAX, CONTEXT_MAX):
        assert block < settings.min_signal_score


def test_wide_spread_is_recorded_as_a_risk(settings):
    signal = STRATEGY.evaluate(
        make_context(settings, drift=0.06, spread=Decimal("5.0"))
    )
    assert any("Spread" in r for r in signal.risks)


def test_bearish_regime_is_recorded_as_a_risk(settings):
    signal = STRATEGY.evaluate(make_context(settings, drift=0.06, regime_label="BEARISH"))
    assert any("bearish" in r.lower() for r in signal.risks)


def test_every_signal_explains_itself(settings):
    signal = STRATEGY.evaluate(make_context(settings, drift=0.06, volume_spike=True))
    assert signal.reasons or signal.risks
    assert signal.components
    assert set(signal.components) >= {"trend_1h", "confirmation_15m", "timing_5m", "context"}
    for block in signal.components.values():
        assert 0 <= block["score"] <= block["max"]


def test_suggested_stop_is_below_entry_and_target_above(settings):
    settings.stop_loss.mode = StopLossMode.ATR
    signal = STRATEGY.evaluate(make_context(settings, drift=0.06, volume_spike=True))
    assert signal.suggested_stop is not None
    assert signal.suggested_stop < signal.price
    assert signal.suggested_take_profit > signal.price
    assert signal.reward_risk is not None and signal.reward_risk > 0


def test_stop_distance_is_capped(settings):
    settings.stop_loss.mode = StopLossMode.PERCENT
    settings.stop_loss.percent = Decimal("40")
    settings.stop_loss.max_stop_distance_pct = Decimal("5")
    signal = STRATEGY.evaluate(make_context(settings, drift=0.06))
    distance_pct = (signal.price - signal.suggested_stop) / signal.price * 100
    assert distance_pct <= Decimal("5.001")


def test_reward_risk_matches_configuration(settings):
    settings.take_profit.use_reward_risk_target = True
    settings.take_profit.reward_risk_target = Decimal("3")
    signal = STRATEGY.evaluate(make_context(settings, drift=0.06))
    assert signal.reward_risk is not None
    assert abs(signal.reward_risk - Decimal("3")) < Decimal("0.01")


def test_decision_bands_follow_runtime_thresholds(settings):
    settings.min_signal_score = 80
    settings.watch_score_threshold = 60
    assert STRATEGY.decide(85, settings) is SignalDecision.BUY_CANDIDATE
    assert STRATEGY.decide(70, settings) is SignalDecision.WATCH
    assert STRATEGY.decide(30, settings) is SignalDecision.WAIT

    settings.min_signal_score = 95
    assert STRATEGY.decide(85, settings) is SignalDecision.WATCH


def test_strategy_is_deterministic(settings):
    a = STRATEGY.evaluate(make_context(settings, drift=0.06, seed=42))
    b = STRATEGY.evaluate(make_context(settings, drift=0.06, seed=42))
    assert a.score == b.score
    assert a.reasons == b.reasons


def test_signal_serialises_for_the_dashboard(settings):
    import json

    signal = STRATEGY.evaluate(make_context(settings, drift=0.06))
    payload = signal.to_dict()
    json.dumps(payload)
    assert payload["signal"] in {"BUY_CANDIDATE", "WATCH", "WAIT"}
    # The dashboard must never render an unexplained verdict.
    assert "reasons" in payload and "risks" in payload
