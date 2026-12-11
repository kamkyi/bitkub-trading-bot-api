"""Policy resolution and the versioned AUTO profile table.

AUTO adapts only by choosing among these fixed, reviewed profiles. It never
learns or mutates parameters from live results. Any change to this table must
bump ``AUTO_POLICY_VERSION`` so every decision stays traceable to the exact
profile that produced it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any

from app.core.enums import ExitPolicy, PolicyMode, TradingMode, VolatilityRegime
from app.schemas.trading_settings import TradingSettings

AUTO_POLICY_VERSION = "atr-auto-v2-net-profit-trail"


@dataclass(frozen=True, slots=True)
class PolicyProfile:
    """Everything the entry sizing and adaptive exits need, frozen per trade."""

    name: str
    regime: str | None
    atr_stop_multiplier: Decimal
    atr_trail_multiplier: Decimal
    size_multiplier: Decimal
    profit_lock_trigger_r: Decimal
    profit_lock_r: Decimal
    partial_enabled: bool
    partial_trigger_r: Decimal
    partial_fraction: Decimal
    trail_trigger_r: Decimal
    max_trail_distance_pct: Decimal
    min_reward_risk: Decimal
    trend_exit_enabled: bool
    # Optional percentage-based AUTO exit. Percentages are NET of the frozen
    # round-trip fee/slippage estimate. ``trail_drawdown_pct`` is measured in
    # percentage points from entry, so a +9% peak with a 1% trail exits near
    # +8%, matching the operator-facing rule.
    net_profit_trigger_pct: Decimal | None = None
    net_profit_floor_pct: Decimal | None = None
    trail_drawdown_pct: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: (str(v) if isinstance(v, Decimal) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PolicyProfile:
        decimals = {
            "atr_stop_multiplier", "atr_trail_multiplier", "size_multiplier", "profit_lock_trigger_r",
            "profit_lock_r", "partial_trigger_r", "partial_fraction", "trail_trigger_r",
            "max_trail_distance_pct", "min_reward_risk", "net_profit_trigger_pct",
            "net_profit_floor_pct", "trail_drawdown_pct",
        }
        values = {k: (Decimal(v) if k in decimals and v is not None else v) for k, v in data.items()}
        # Profiles are immutable per position. Old open positions intentionally
        # keep the v1 R-based behavior when these newer keys are absent.
        values.setdefault("net_profit_trigger_pct", None)
        values.setdefault("net_profit_floor_pct", None)
        values.setdefault("trail_drawdown_pct", None)
        return cls(**values)


# Exit parameters shared by every AUTO profile (in R = initial risk per unit).
_AUTO_EXITS = {
    "profit_lock_trigger_r": Decimal("1.0"),
    "profit_lock_r": Decimal("0"),
    "partial_enabled": False,
    "partial_trigger_r": Decimal("1.5"),
    "partial_fraction": Decimal("0.33"),
    "trail_trigger_r": Decimal("2.0"),
    "trend_exit_enabled": True,
    "net_profit_trigger_pct": Decimal("0.7"),
    "net_profit_floor_pct": Decimal("0.6"),
    "trail_drawdown_pct": Decimal("1.0"),
}

# (stop ATR x, trail ATR x, size multiplier, max trail distance %)
_AUTO_TABLE: dict[VolatilityRegime, tuple[Decimal, Decimal, Decimal, Decimal]] = {
    VolatilityRegime.LOW: (Decimal("1.5"), Decimal("2.0"), Decimal("1.0"), Decimal("4")),
    VolatilityRegime.NORMAL: (Decimal("1.8"), Decimal("2.5"), Decimal("1.0"), Decimal("8")),
    VolatilityRegime.HIGH: (Decimal("2.2"), Decimal("3.0"), Decimal("0.7"), Decimal("12")),
    # EXTREME: no profile — the trade is rejected.
}

# MANUAL still honours the measured regime's size reduction and EXTREME
# rejection: manual tuning may not make a volatile market riskier.
_MANUAL_SIZE: dict[VolatilityRegime, Decimal] = {
    VolatilityRegime.LOW: Decimal("1.0"),
    VolatilityRegime.NORMAL: Decimal("1.0"),
    VolatilityRegime.HIGH: Decimal("0.7"),
}


def resolve_policy(mode: TradingMode, settings: TradingSettings, *, live_allowed: bool) -> PolicyMode:
    """The policy actually in force for ``mode``.

    LIVE is LEGACY unless BOTH the shell-level environment switch and the
    runtime setting select an adaptive policy. Paper follows its setting.
    """
    if mode is TradingMode.PAPER:
        return settings.paper_policy
    if not live_allowed:
        return PolicyMode.LEGACY
    return settings.live_policy


def exit_policy_for(policy: PolicyMode) -> ExitPolicy:
    return ExitPolicy.LEGACY if policy is PolicyMode.LEGACY else ExitPolicy.ADAPTIVE


def profile_for(
    policy: PolicyMode, regime: VolatilityRegime, settings: TradingSettings
) -> PolicyProfile | None:
    """The frozen profile for this policy and regime; ``None`` means reject."""
    if policy is PolicyMode.LEGACY or regime is VolatilityRegime.EXTREME:
        return None

    if policy is PolicyMode.AUTO:
        stop_x, trail_x, size_x, max_trail = _AUTO_TABLE[regime]
        return PolicyProfile(
            name=f"AUTO_{regime.value}",
            regime=regime.value,
            atr_stop_multiplier=stop_x,
            atr_trail_multiplier=trail_x,
            size_multiplier=size_x,
            max_trail_distance_pct=max_trail,
            min_reward_risk=settings.min_reward_risk,
            **_AUTO_EXITS,
        )

    manual = settings.manual_policy
    return PolicyProfile(
        name=f"MANUAL_{regime.value}",
        regime=regime.value,
        atr_stop_multiplier=manual.atr_stop_multiplier,
        atr_trail_multiplier=manual.atr_trail_multiplier,
        size_multiplier=_MANUAL_SIZE[regime],
        profit_lock_trigger_r=manual.profit_lock_trigger_r,
        profit_lock_r=manual.profit_lock_r,
        partial_enabled=manual.partial_enabled,
        partial_trigger_r=manual.partial_trigger_r,
        partial_fraction=manual.partial_fraction,
        trail_trigger_r=manual.trail_trigger_r,
        max_trail_distance_pct=manual.max_trail_distance_pct,
        min_reward_risk=manual.min_reward_risk,
        trend_exit_enabled=manual.trend_exit_enabled,
    )
