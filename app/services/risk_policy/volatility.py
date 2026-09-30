"""Volatility regime classification for the AUTO policy.

Thresholds were calibrated on the bot's own stored 15m candles (26 THB/USDT
pairs, Aug–Sep 2026; see ``scripts/volatility_distribution.py``):

* 15m ATR% is strongly bimodal — majors sit around 0.1–1.1%, small caps
  around 1.7–5%. Absolute bands follow that distribution.
* ``atr_ratio_100`` (ATR / its own trailing-100 median) measures a spike
  relative to the coin's normal: >= 1.4 occurs ~12% of the time, >= 2.0 ~2.4%.
* ``wick_ratio_20`` >= 0.65 is the noisiest ~10% of bars.

The regime is a pure function of those measured inputs; the same inputs always
give the same regime. Contraction never lowers the regime: a quiet market is
not evidence that the next move will be small.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import RiskReasonCode, VolatilityRegime

# Absolute 15m ATR% bands (upper bound exclusive).
LOW_BELOW_ATR_PCT = Decimal("0.35")
NORMAL_BELOW_ATR_PCT = Decimal("2.0")
HIGH_BELOW_ATR_PCT = Decimal("4.0")

SPIKE_BUMP_RATIO = Decimal("1.4")
SPIKE_EXTREME_RATIO = Decimal("2.0")
WICK_BUMP_RATIO = Decimal("0.65")

_ORDER = [VolatilityRegime.LOW, VolatilityRegime.NORMAL, VolatilityRegime.HIGH, VolatilityRegime.EXTREME]


@dataclass(slots=True)
class VolatilityAssessment:
    regime: VolatilityRegime | None
    reasons: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    reject_code: RiskReasonCode | None = None

    @property
    def ok(self) -> bool:
        return self.regime is not None and self.reject_code is None


def _bump(regime: VolatilityRegime) -> VolatilityRegime:
    return _ORDER[min(_ORDER.index(regime) + 1, len(_ORDER) - 1)]


def _d(value: float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    return value if isinstance(value, Decimal) else Decimal(str(value))


def classify(
    *,
    atr: float | Decimal | None,
    price: Decimal | None,
    atr_ratio: float | Decimal | None,
    wick_ratio: float | Decimal | None,
    atr_age_seconds: int | None,
    max_age_seconds: int,
) -> VolatilityAssessment:
    """Classify the market's volatility. Missing or stale ATR is a rejection."""
    atr_d, ratio_d, wick_d = _d(atr), _d(atr_ratio), _d(wick_ratio)
    inputs: dict[str, Any] = {
        "atr": str(atr_d) if atr_d is not None else None,
        "price": str(price) if price is not None else None,
        "atr_ratio_100": str(ratio_d) if ratio_d is not None else None,
        "wick_ratio_20": str(wick_d) if wick_d is not None else None,
        "atr_age_seconds": atr_age_seconds,
        "max_age_seconds": max_age_seconds,
        "bands_atr_pct": [str(LOW_BELOW_ATR_PCT), str(NORMAL_BELOW_ATR_PCT), str(HIGH_BELOW_ATR_PCT)],
        "spike_bump_ratio": str(SPIKE_BUMP_RATIO),
        "spike_extreme_ratio": str(SPIKE_EXTREME_RATIO),
        "wick_bump_ratio": str(WICK_BUMP_RATIO),
    }

    if atr_d is None or atr_d <= 0 or price is None or price <= 0:
        return VolatilityAssessment(
            regime=None, inputs=inputs, reject_code=RiskReasonCode.ATR_UNAVAILABLE,
            reasons=["ATR could not be calculated; volatility is unknown, so no trade."],
        )
    if atr_age_seconds is None or atr_age_seconds > max_age_seconds:
        return VolatilityAssessment(
            regime=None, inputs=inputs, reject_code=RiskReasonCode.ATR_STALE,
            reasons=[
                f"ATR is based on a candle {atr_age_seconds}s old (limit {max_age_seconds}s); "
                "stale volatility is not trusted, so no trade."
            ],
        )

    atr_pct = atr_d / price * Decimal("100")
    inputs["atr_pct"] = str(atr_pct.quantize(Decimal("0.0001")))
    reasons: list[str] = []

    if atr_pct < LOW_BELOW_ATR_PCT:
        regime = VolatilityRegime.LOW
    elif atr_pct < NORMAL_BELOW_ATR_PCT:
        regime = VolatilityRegime.NORMAL
    elif atr_pct < HIGH_BELOW_ATR_PCT:
        regime = VolatilityRegime.HIGH
    else:
        regime = VolatilityRegime.EXTREME
    inputs["base_regime"] = regime.value
    reasons.append(f"15m ATR is {atr_pct:.2f}% of price ({regime.value.lower()} band).")

    if ratio_d is not None and ratio_d >= SPIKE_EXTREME_RATIO:
        regime = VolatilityRegime.EXTREME
        reasons.append(
            f"ATR is {ratio_d:.2f}x its recent median — a volatility spike; treated as extreme."
        )
    else:
        bumped = False
        if ratio_d is not None and ratio_d >= SPIKE_BUMP_RATIO:
            bumped = True
            reasons.append(f"ATR is {ratio_d:.2f}x its recent median (expanding volatility).")
        if wick_d is not None and wick_d >= WICK_BUMP_RATIO:
            bumped = True
            reasons.append(f"Candles are wick-heavy ({wick_d:.2f} of range); price action is noisy.")
        if bumped:
            regime = _bump(regime)
            reasons.append(f"Volatility regime raised one level to {regime.value}.")

    if regime is VolatilityRegime.EXTREME:
        return VolatilityAssessment(
            regime=regime, inputs=inputs, reasons=reasons + ["Extreme volatility: no new position."],
            reject_code=RiskReasonCode.EXTREME_VOLATILITY,
        )
    return VolatilityAssessment(regime=regime, inputs=inputs, reasons=reasons)
