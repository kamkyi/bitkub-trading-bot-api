"""Adaptive-risk settings: backward-compatible defaults and unsafe-value rejection."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.core.enums import PolicyMode, RiskBasis
from app.schemas.trading_settings import TradingSettings

NEW_KEYS = {
    "risk_basis",
    "paper_policy",
    "live_policy",
    "drawdown_protection",
    "manual_policy",
    "entry_gates",
    "stop_slippage_multiplier",
    "exchange_min_order_thb_fallback",
    "position_check_interval_seconds",
    "legacy_fee_inclusive_risk",
    "legacy_enforce_entry_gates",
}


def test_previously_stored_settings_load_with_safe_defaults():
    """A settings row written before this change has none of the new keys."""
    stored = TradingSettings(max_risk_per_trade_pct=Decimal("1.0")).to_storage()
    for key in NEW_KEYS:
        stored.pop(key)
    loaded = TradingSettings.from_storage(stored)

    # Existing values are preserved exactly — nothing is silently migrated.
    assert loaded.max_risk_per_trade_pct == Decimal("1.0")
    # Live keeps legacy behaviour; paper is where the adaptive policy starts.
    assert loaded.live_policy is PolicyMode.LEGACY
    assert loaded.paper_policy is PolicyMode.AUTO
    assert loaded.risk_basis is RiskBasis.ALLOCATED_CAPITAL
    assert loaded.trading_enabled is False
    # Legacy (live default) behaviour is only recorded, never changed, by default.
    assert loaded.legacy_fee_inclusive_risk is False
    assert loaded.legacy_enforce_entry_gates is False


def test_default_drawdown_tiers_only_reduce_risk():
    tiers = TradingSettings().drawdown_protection.tiers
    assert [t.min_drawdown_pct for t in tiers] == [Decimal("0"), Decimal("3"), Decimal("5")]
    assert [t.risk_multiplier for t in tiers] == [Decimal("1.0"), Decimal("0.7"), Decimal("0.4")]
    assert TradingSettings().drawdown_protection.max_drawdown_pct == Decimal("8")


@pytest.mark.parametrize(
    "tiers",
    [
        # risk rising as drawdown deepens (martingale-like) — must be refused
        [{"min_drawdown_pct": "0", "risk_multiplier": "0.7"}, {"min_drawdown_pct": "3", "risk_multiplier": "1.0"}],
        # multiplier above 1
        [{"min_drawdown_pct": "0", "risk_multiplier": "1.5"}],
        # first tier not starting at 0
        [{"min_drawdown_pct": "1", "risk_multiplier": "1.0"}],
        # non-ascending thresholds
        [
            {"min_drawdown_pct": "0", "risk_multiplier": "1.0"},
            {"min_drawdown_pct": "5", "risk_multiplier": "0.7"},
            {"min_drawdown_pct": "3", "risk_multiplier": "0.4"},
        ],
        # a tier starting beyond the max drawdown
        [{"min_drawdown_pct": "0", "risk_multiplier": "1.0"}, {"min_drawdown_pct": "9", "risk_multiplier": "0.5"}],
    ],
)
def test_unsafe_drawdown_tiers_are_rejected(tiers):
    with pytest.raises(ValidationError):
        TradingSettings(drawdown_protection={"tiers": tiers, "max_drawdown_pct": "8"})


@pytest.mark.parametrize(
    "manual",
    [
        {"atr_stop_multiplier": "0.5"},          # below bound
        {"atr_trail_multiplier": "9"},            # above bound
        {"partial_fraction": "0.9"},              # above bound
        {"profit_lock_r": "1.0", "profit_lock_trigger_r": "1.0"},
        {"trail_trigger_r": "1.0", "profit_lock_trigger_r": "2.0"},
        {"min_reward_risk": "0.5"},
    ],
)
def test_unsafe_manual_policy_values_are_rejected(manual):
    with pytest.raises(ValidationError):
        TradingSettings(manual_policy=manual)


def test_unsafe_gate_values_are_rejected():
    with pytest.raises(ValidationError):
        TradingSettings(entry_gates={"bearish_size_multiplier": "1.5"})
    with pytest.raises(ValidationError):
        TradingSettings(entry_gates={"btc_crash_momentum_pct": "2"})
    with pytest.raises(ValidationError):
        TradingSettings(stop_slippage_multiplier="0.5")
    with pytest.raises(ValidationError):
        TradingSettings(exchange_min_order_thb_fallback="0")


def test_unknown_keys_are_still_forbidden():
    with pytest.raises(ValidationError):
        TradingSettings(manual_policy={"bypass_daily_loss_limit": True})
