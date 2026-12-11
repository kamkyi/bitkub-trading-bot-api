"""Hard entry vetoes and BTC-backdrop sizing.

A veto is not a score penalty: when one fires the trade is rejected outright,
however strong the signal. Inputs that cannot be verified fail closed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import RiskReasonCode
from app.schemas.trading_settings import EntryGates


@dataclass(slots=True)
class GateResult:
    ok: bool
    code: RiskReasonCode | None = None
    message: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)


def _d(value: float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    return value if isinstance(value, Decimal) else Decimal(str(value))


def btc_crash(regime_label: str, btc_momentum_pct: float | Decimal | None, cfg: EntryGates) -> GateResult:
    """No new longs while BTC is falling hard — or while BTC cannot be read."""
    momentum = _d(btc_momentum_pct)
    inputs = {
        "btc_regime": regime_label,
        "btc_momentum_pct_10x1h": str(momentum) if momentum is not None else None,
        "crash_threshold_pct": str(cfg.btc_crash_momentum_pct),
    }
    if momentum is None or regime_label == "UNKNOWN":
        return GateResult(
            ok=False, code=RiskReasonCode.BTC_REGIME_UNKNOWN, inputs=inputs,
            message="The BTC market regime could not be verified; no new position is opened blind.",
        )
    if momentum <= cfg.btc_crash_momentum_pct:
        return GateResult(
            ok=False, code=RiskReasonCode.BTC_CRASH, inputs=inputs,
            message=(
                f"BTC is falling hard ({momentum:.2f}% over 10 hourly bars, crash threshold "
                f"{cfg.btc_crash_momentum_pct}%); no new long positions."
            ),
        )
    return GateResult(ok=True, inputs=inputs)


def abnormal_pump(
    *,
    momentum_pct_3_5m: float | Decimal | None,
    atr_pct_5m: float | Decimal | None,
    change_24h_pct: Decimal | None,
    cfg: EntryGates,
) -> GateResult:
    """Refuse to chase a vertical move."""
    mom, atr_pct = _d(momentum_pct_3_5m), _d(atr_pct_5m)
    inputs = {
        "momentum_pct_3x5m": str(mom) if mom is not None else None,
        "atr_pct_5m": str(atr_pct) if atr_pct is not None else None,
        "change_24h_pct": str(change_24h_pct) if change_24h_pct is not None else None,
        "max_atr_move_5m": str(cfg.pump_max_atr_move_5m),
        "max_change_24h_pct": str(cfg.max_change_24h_pct),
    }
    if not cfg.pump_filter_enabled:
        return GateResult(ok=True, inputs=inputs)
    if mom is None or atr_pct is None or atr_pct <= 0:
        return GateResult(
            ok=False, code=RiskReasonCode.STALE_DATA, inputs=inputs,
            message="Recent 5m momentum/ATR is unavailable, so a pump cannot be ruled out; no trade.",
        )
    move_in_atr = mom / atr_pct
    inputs["move_in_atr"] = str(move_in_atr.quantize(Decimal("0.01")))
    if move_in_atr > cfg.pump_max_atr_move_5m:
        return GateResult(
            ok=False, code=RiskReasonCode.ABNORMAL_PUMP, inputs=inputs,
            message=(
                f"Price moved {move_in_atr:.1f} ATR in the last three 5m bars (limit "
                f"{cfg.pump_max_atr_move_5m}); refusing to chase an abnormal pump."
            ),
        )
    if change_24h_pct is not None and change_24h_pct > cfg.max_change_24h_pct:
        return GateResult(
            ok=False, code=RiskReasonCode.ABNORMAL_PUMP, inputs=inputs,
            message=(
                f"Price is up {change_24h_pct:.1f}% in 24h (limit {cfg.max_change_24h_pct}%); "
                "refusing to chase an extended move."
            ),
        )
    return GateResult(ok=True, inputs=inputs)


def realistic_reward_risk(
    *,
    entry: Decimal,
    stop: Decimal,
    resistance: Decimal | None,
    min_reward_risk: Decimal,
) -> tuple[GateResult, Decimal | None, Decimal | None]:
    """Reward measured to the nearest overhead resistance, not an assumed target.

    Returns (gate, reference_target, reward_risk). With no resistance above
    entry there is no structural cap, and the check passes with R:R unknown.
    """
    risk = entry - stop
    inputs = {
        "entry": str(entry), "stop": str(stop),
        "resistance": str(resistance) if resistance is not None else None,
        "min_reward_risk": str(min_reward_risk),
    }
    if risk <= 0:
        return (
            GateResult(ok=False, code=RiskReasonCode.STOP_INVALID, inputs=inputs,
                       message="Stop is not below entry; reward:risk is undefined."),
            None, None,
        )
    if resistance is None or resistance <= entry:
        inputs["note"] = "no overhead resistance within lookback"
        return GateResult(ok=True, inputs=inputs), None, None

    reward_risk = (resistance - entry) / risk
    inputs["reward_risk_to_resistance"] = str(reward_risk.quantize(Decimal("0.01")))
    if reward_risk < min_reward_risk:
        return (
            GateResult(
                ok=False, code=RiskReasonCode.RESISTANCE_TOO_CLOSE, inputs=inputs,
                message=(
                    f"Resistance at {resistance} leaves a reward:risk of only {reward_risk:.2f} "
                    f"(minimum {min_reward_risk}); major resistance is immediately above."
                ),
            ),
            resistance, reward_risk,
        )
    return GateResult(ok=True, inputs=inputs), resistance, reward_risk


def btc_size_multiplier(regime_label: str, cfg: EntryGates) -> tuple[Decimal, str]:
    """Risk-only sizing modifier for the BTC backdrop. Never above 1."""
    if regime_label == "BEARISH":
        return cfg.bearish_size_multiplier, f"BTC bearish: size x{cfg.bearish_size_multiplier}."
    if regime_label in {"BULLISH", "NEUTRAL"}:
        return Decimal("1"), f"BTC {regime_label.lower()}: no BTC size reduction."
    return cfg.unknown_regime_size_multiplier, f"BTC regime unknown: size x{cfg.unknown_regime_size_multiplier}."
