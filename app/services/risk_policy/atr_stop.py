"""Stop selection: volatility (ATR) and market structure together.

Rules, in order:

1. ATR stop:        entry - k x ATR (k from the policy profile).
2. Structure stop:  just under 15m support (support - 0.25 x ATR), used when it
                    lies between ``min_atr_multiple`` and ``max_atr_multiple``
                    ATRs below entry — i.e. when structure gives a sensible
                    place to be proven wrong.
3. Cost floor:      the stop is never closer than ``cost_floor_multiple`` x the
                    round-trip cost. A stop inside trading costs is noise; it is
                    widened (and position size shrinks to keep money-at-risk
                    unchanged — that is sizing's job).
4. Maximum:         a stop farther than ``max_stop_distance_pct`` is REJECTED.
                    It is never silently tightened into the noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import RiskReasonCode

STRUCTURE_BUFFER_ATR = Decimal("0.25")
MIN_ATR_MULTIPLE = Decimal("1.0")
MAX_ATR_MULTIPLE = Decimal("3.0")
COST_FLOOR_MULTIPLE = Decimal("1.5")
HUNDRED = Decimal("100")


@dataclass(slots=True)
class StopSelection:
    stop: Decimal | None
    method: str | None
    distance: Decimal | None = None
    distance_pct: Decimal | None = None
    atr_multiple: Decimal | None = None
    reasons: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    reject_code: RiskReasonCode | None = None

    @property
    def ok(self) -> bool:
        return self.stop is not None and self.reject_code is None


def select_stop(
    *,
    entry: Decimal,
    atr: Decimal,
    stop_multiplier: Decimal,
    support: Decimal | None,
    round_trip_cost_pct: Decimal,
    max_stop_distance_pct: Decimal,
) -> StopSelection:
    inputs = {
        "entry": str(entry),
        "atr": str(atr),
        "stop_multiplier": str(stop_multiplier),
        "support": str(support) if support is not None else None,
        "round_trip_cost_pct": str(round_trip_cost_pct),
        "max_stop_distance_pct": str(max_stop_distance_pct),
        "structure_buffer_atr": str(STRUCTURE_BUFFER_ATR),
        "structure_band_atr": [str(MIN_ATR_MULTIPLE), str(MAX_ATR_MULTIPLE)],
        "cost_floor_multiple": str(COST_FLOOR_MULTIPLE),
    }
    if entry <= 0 or atr <= 0:
        return StopSelection(
            stop=None, method=None, inputs=inputs, reject_code=RiskReasonCode.STOP_INVALID,
            reasons=["Entry price or ATR is not positive; a stop cannot be placed."],
        )

    reasons: list[str] = []
    distance = atr * stop_multiplier
    method = "ATR"
    reasons.append(f"ATR stop: {stop_multiplier}x ATR ({atr}) = {distance:.8f} below entry.")

    if support is not None and Decimal("0") < support < entry:
        structural = support - atr * STRUCTURE_BUFFER_ATR
        structural_distance = entry - structural
        lo, hi = atr * MIN_ATR_MULTIPLE, atr * MAX_ATR_MULTIPLE
        if lo <= structural_distance <= hi:
            distance = structural_distance
            method = "STRUCTURE"
            reasons.append(
                f"Support at {support} gives a structural stop {structural_distance / atr:.2f} ATR "
                "below entry, within the accepted band; the stop sits just under support."
            )
        else:
            reasons.append(
                f"Support at {support} is {structural_distance / atr:.2f} ATR away, outside the "
                f"{MIN_ATR_MULTIPLE}-{MAX_ATR_MULTIPLE} ATR band; the ATR stop is used."
            )

    floor = entry * round_trip_cost_pct * COST_FLOOR_MULTIPLE / HUNDRED
    if distance < floor:
        reasons.append(
            f"The stop would sit inside trading costs ({distance / entry * HUNDRED:.3f}% vs a "
            f"{round_trip_cost_pct:.3f}% round trip); widened to {COST_FLOOR_MULTIPLE}x costs. "
            "Position size shrinks so money at risk is unchanged."
        )
        distance = floor
        method = f"{method}+COST_FLOOR"

    stop = entry - distance
    distance_pct = distance / entry * HUNDRED
    selection = StopSelection(
        stop=stop,
        method=method,
        distance=distance,
        distance_pct=distance_pct,
        atr_multiple=distance / atr,
        reasons=reasons,
        inputs=inputs,
    )
    if stop <= 0:
        selection.reject_code = RiskReasonCode.STOP_INVALID
        selection.reasons.append("The computed stop is not above zero.")
    elif distance_pct > max_stop_distance_pct:
        selection.reject_code = RiskReasonCode.STOP_TOO_WIDE
        selection.reasons.append(
            f"The required stop is {distance_pct:.2f}% away, beyond the {max_stop_distance_pct}% "
            "maximum. The trade is rejected rather than squeezing the stop into the noise."
        )
    return selection
