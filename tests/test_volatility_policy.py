"""AUTO ATR policy: volatility regimes, stop selection, hard gates, policy lock."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from app.core.enums import PolicyMode, RiskReasonCode, Timeframe, TradingMode, VolatilityRegime
from app.indicators.engine import IndicatorEngine
from app.schemas.trading_settings import EntryGates, TradingSettings
from app.services.risk_policy import atr_stop, gates, volatility
from app.services.risk_policy.policy import (
    AUTO_POLICY_VERSION,
    PolicyProfile,
    profile_for,
    resolve_policy,
)

D = Decimal
COST_PCT = D("0.7")  # default round trip: 2 x 0.25% fee + 2 x 0.1% slippage


def classify(atr="1", price="100", ratio="1.0", wick="0.5", age=10, max_age=180):
    return volatility.classify(
        atr=D(atr) if atr is not None else None, price=D(price) if price else None,
        atr_ratio=D(ratio) if ratio is not None else None,
        wick_ratio=D(wick) if wick is not None else None,
        atr_age_seconds=age, max_age_seconds=max_age,
    )


# --- regimes ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("atr", "regime"),
    [("0.20", VolatilityRegime.LOW), ("0.34", VolatilityRegime.LOW),
     ("0.35", VolatilityRegime.NORMAL), ("1.99", VolatilityRegime.NORMAL),
     ("2.0", VolatilityRegime.HIGH), ("3.99", VolatilityRegime.HIGH),
     ("4.0", VolatilityRegime.EXTREME)],
)
def test_absolute_bands(atr, regime):
    result = classify(atr=atr)
    assert result.regime is regime
    assert result.inputs["base_regime"] == regime.value


def test_extreme_volatility_is_a_rejection():
    result = classify(atr="4.5")
    assert result.reject_code is RiskReasonCode.EXTREME_VOLATILITY
    assert result.ok is False


def test_atr_missing_is_no_trade():
    assert classify(atr=None).reject_code is RiskReasonCode.ATR_UNAVAILABLE
    assert classify(atr="0").reject_code is RiskReasonCode.ATR_UNAVAILABLE


def test_atr_stale_is_no_trade():
    result = classify(age=900, max_age=180)
    assert result.reject_code is RiskReasonCode.ATR_STALE
    assert classify(age=None).reject_code is RiskReasonCode.ATR_STALE


def test_atr_spike_is_extreme_even_in_a_low_band():
    result = classify(atr="0.2", ratio="2.1")
    assert result.regime is VolatilityRegime.EXTREME
    assert result.reject_code is RiskReasonCode.EXTREME_VOLATILITY


def test_atr_expansion_raises_one_level():
    assert classify(atr="1.0", ratio="1.5").regime is VolatilityRegime.HIGH
    assert classify(atr="0.2", ratio="1.5").regime is VolatilityRegime.NORMAL


def test_wick_noise_raises_one_level_and_does_not_stack_with_expansion():
    assert classify(atr="1.0", wick="0.7").regime is VolatilityRegime.HIGH
    # expansion + wick = still one level, not two
    assert classify(atr="0.2", ratio="1.5", wick="0.7").regime is VolatilityRegime.NORMAL


def test_atr_contraction_never_lowers_the_regime():
    assert classify(atr="1.0", ratio="0.5").regime is VolatilityRegime.NORMAL


def test_same_inputs_same_regime_and_inputs_are_recorded():
    a, b = classify(atr="1.3", ratio="1.2"), classify(atr="1.3", ratio="1.2")
    assert a.regime is b.regime and a.inputs == b.inputs
    assert a.inputs["atr_pct"] == "1.3000"


# --- stop selection ---------------------------------------------------------------


def test_atr_stop_used_without_structure():
    sel = atr_stop.select_stop(entry=D("100"), atr=D("1.5"), stop_multiplier=D("1.8"), support=None,
                               round_trip_cost_pct=COST_PCT, max_stop_distance_pct=D("6"))
    assert sel.ok and sel.method == "ATR"
    assert sel.stop == D("97.30")


def test_structure_beats_blind_atr_stop():
    """ATR says 97, but clear support sits at 98.5: stop goes just under support."""
    sel = atr_stop.select_stop(entry=D("100"), atr=D("1.0"), stop_multiplier=D("3.0"), support=D("98.5"),
                               round_trip_cost_pct=COST_PCT, max_stop_distance_pct=D("6"))
    assert sel.method == "STRUCTURE"
    assert sel.stop == D("98.25")  # 98.5 - 0.25 x ATR
    assert any("support" in r.lower() for r in sel.reasons)


def test_structure_outside_band_falls_back_to_atr():
    sel = atr_stop.select_stop(entry=D("100"), atr=D("1.0"), stop_multiplier=D("1.8"), support=D("99.6"),
                               round_trip_cost_pct=COST_PCT, max_stop_distance_pct=D("6"))
    assert sel.method == "ATR"  # 0.65 ATR — too tight to be meaningful structure
    assert sel.stop == D("98.2")


def test_stop_inside_trading_costs_is_widened():
    """BTC-like: 15m ATR 0.23% x 1.5 = 0.345% < 0.7% round-trip cost."""
    sel = atr_stop.select_stop(entry=D("100"), atr=D("0.23"), stop_multiplier=D("1.5"), support=None,
                               round_trip_cost_pct=COST_PCT, max_stop_distance_pct=D("6"))
    assert sel.method == "ATR+COST_FLOOR"
    assert sel.stop == D("98.95")  # 1.5 x 0.7% = 1.05%


def test_too_wide_stop_is_rejected_not_tightened():
    sel = atr_stop.select_stop(entry=D("100"), atr=D("3.5"), stop_multiplier=D("2.2"), support=None,
                               round_trip_cost_pct=COST_PCT, max_stop_distance_pct=D("6"))
    assert sel.reject_code is RiskReasonCode.STOP_TOO_WIDE
    assert sel.stop == D("92.30")  # reported honestly, not moved


# --- gates -------------------------------------------------------------------------


def test_btc_crash_veto():
    cfg = EntryGates()
    assert gates.btc_crash("BEARISH", -3.5, cfg).code is RiskReasonCode.BTC_CRASH
    assert gates.btc_crash("BEARISH", -2.0, cfg).ok is True
    assert gates.btc_crash("BULLISH", 1.0, cfg).ok is True


def test_unverifiable_btc_regime_fails_closed():
    cfg = EntryGates()
    assert gates.btc_crash("UNKNOWN", None, cfg).code is RiskReasonCode.BTC_REGIME_UNKNOWN
    assert gates.btc_crash("NEUTRAL", None, cfg).code is RiskReasonCode.BTC_REGIME_UNKNOWN


def test_pump_filter():
    cfg = EntryGates()
    pump = gates.abnormal_pump(momentum_pct_3_5m=2.0, atr_pct_5m=0.5, change_24h_pct=D("3"), cfg=cfg)
    assert pump.code is RiskReasonCode.ABNORMAL_PUMP  # 4 ATR in 15 minutes
    ok = gates.abnormal_pump(momentum_pct_3_5m=0.6, atr_pct_5m=0.5, change_24h_pct=D("3"), cfg=cfg)
    assert ok.ok is True
    extended = gates.abnormal_pump(momentum_pct_3_5m=0.2, atr_pct_5m=0.5, change_24h_pct=D("40"), cfg=cfg)
    assert extended.code is RiskReasonCode.ABNORMAL_PUMP
    missing = gates.abnormal_pump(momentum_pct_3_5m=None, atr_pct_5m=0.5, change_24h_pct=None, cfg=cfg)
    assert missing.code is RiskReasonCode.STALE_DATA


def test_resistance_headroom():
    gate, _, rr = gates.realistic_reward_risk(entry=D("100"), stop=D("98"), resistance=D("101"),
                                              min_reward_risk=D("1.5"))
    assert gate.code is RiskReasonCode.RESISTANCE_TOO_CLOSE and rr == D("0.5")
    gate, target, rr = gates.realistic_reward_risk(entry=D("100"), stop=D("98"), resistance=D("106"),
                                                   min_reward_risk=D("1.5"))
    assert gate.ok and target == D("106") and rr == D("3")
    gate, _, rr = gates.realistic_reward_risk(entry=D("100"), stop=D("98"), resistance=None,
                                              min_reward_risk=D("1.5"))
    assert gate.ok and rr is None


def test_btc_size_multiplier_never_above_one():
    cfg = EntryGates()
    assert gates.btc_size_multiplier("BULLISH", cfg)[0] == 1
    assert gates.btc_size_multiplier("BEARISH", cfg)[0] == D("0.5")
    assert gates.btc_size_multiplier("UNKNOWN", cfg)[0] == D("0.7")


# --- policy resolution & profiles --------------------------------------------------


def test_live_stays_legacy_unless_env_and_setting_both_allow():
    s = TradingSettings(live_policy=PolicyMode.AUTO)
    assert resolve_policy(TradingMode.LIVE, s, live_allowed=False) is PolicyMode.LEGACY
    assert resolve_policy(TradingMode.LIVE, TradingSettings(), live_allowed=True) is PolicyMode.LEGACY
    assert resolve_policy(TradingMode.LIVE, s, live_allowed=True) is PolicyMode.AUTO


def test_paper_defaults_to_auto():
    assert resolve_policy(TradingMode.PAPER, TradingSettings(), live_allowed=False) is PolicyMode.AUTO


def test_auto_profile_table_is_pinned():
    s = TradingSettings()
    assert AUTO_POLICY_VERSION == "atr-auto-v2-net-profit-trail"
    low = profile_for(PolicyMode.AUTO, VolatilityRegime.LOW, s)
    normal = profile_for(PolicyMode.AUTO, VolatilityRegime.NORMAL, s)
    high = profile_for(PolicyMode.AUTO, VolatilityRegime.HIGH, s)
    assert (low.atr_stop_multiplier, low.atr_trail_multiplier, low.size_multiplier) == (D("1.5"), D("2.0"), D("1.0"))
    assert (normal.atr_stop_multiplier, normal.atr_trail_multiplier, normal.size_multiplier) == (D("1.8"), D("2.5"), D("1.0"))
    assert (high.atr_stop_multiplier, high.atr_trail_multiplier, high.size_multiplier) == (D("2.2"), D("3.0"), D("0.7"))
    assert normal.partial_enabled is False
    assert (normal.net_profit_trigger_pct, normal.net_profit_floor_pct, normal.trail_drawdown_pct) == (D("0.7"), D("0.6"), D("1.0"))
    assert profile_for(PolicyMode.AUTO, VolatilityRegime.EXTREME, s) is None
    assert profile_for(PolicyMode.LEGACY, VolatilityRegime.NORMAL, s) is None


def test_manual_uses_operator_values_but_keeps_regime_size_reduction():
    s = TradingSettings(manual_policy={"atr_stop_multiplier": "2.5", "atr_trail_multiplier": "3.5"})
    high = profile_for(PolicyMode.MANUAL, VolatilityRegime.HIGH, s)
    assert high.atr_stop_multiplier == D("2.5")
    assert high.size_multiplier == D("0.7")
    assert profile_for(PolicyMode.MANUAL, VolatilityRegime.EXTREME, s) is None


def test_profile_round_trips_for_the_position_snapshot():
    p = profile_for(PolicyMode.AUTO, VolatilityRegime.HIGH, TradingSettings())
    assert PolicyProfile.from_dict(p.to_dict()) == p


# --- indicator fields ----------------------------------------------------------------


def test_indicator_engine_reports_atr_ratio_and_wick_ratio():
    n = 160
    closes = np.full(n, 100.0)
    highs, lows = closes + 0.5, closes - 0.5
    highs[-1], lows[-1] = 102.0, 98.0  # last bar range 4 vs 1 before
    frame = pd.DataFrame({
        "open_time": pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"),
        "open": closes, "high": highs, "low": lows, "close": closes, "volume": np.full(n, 10.0),
    })
    snap = IndicatorEngine().compute(frame, Timeframe.M15)
    assert snap.atr_ratio_100 is not None and snap.atr_ratio_100 > 1.2
    # open == close on every bar: the whole range is wick
    assert snap.wick_ratio_20 == pytest.approx(1.0)
