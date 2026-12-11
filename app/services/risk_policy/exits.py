"""Adaptive exit state machine — pure and deterministic.

    INITIAL_RISK ──high >= trigger──► TRAILING

New AUTO profiles use cost-aware net-profit percentages: at the configured net
trigger they install a net-profit floor and then follow the peak by a fixed
number of percentage points. Frozen v1 and MANUAL profiles retain the R/ATR
stages and optional one-time partial exit.

Guarantees, each covered by tests:

* The stop only ever ratchets up: ``new_stop = max(old_stop, candidates)``.
  A volatility (ATR) expansion can never reopen protected downside.
* The stage is computed ONCE from the highest price reached, so a jump from
  +2% to +10% moves straight to the right stage instead of replaying every
  step; at most ONE exit action is produced per evaluation.
* Exit priority: stop hit (incl. a gap through it) > trend invalidation while
  trailing > an optional one-time partial. There is no fixed full take-profit
  in AUTO — a winner runs until the trailing stop or trend says otherwise.
* All parameters come from the position's frozen profile, never from the
  current settings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import ExitReason, ExitStage
from app.services.risk_policy.policy import PolicyProfile

HUNDRED = Decimal("100")
_RANK = {
    ExitStage.INITIAL_RISK: 0,
    ExitStage.PROFIT_PROTECTION: 1,
    ExitStage.PARTIAL_TAKEN: 1,  # legacy value; treated as protected
    ExitStage.TRAILING: 2,
}


@dataclass(slots=True)
class ExitInputs:
    entry: Decimal
    initial_stop: Decimal
    current_stop: Decimal | None
    highest_price: Decimal | None
    stage: ExitStage
    partial_done: bool
    price: Decimal
    atr: Decimal | None
    trend_ok: bool | None          # 1h EMA20 > EMA50; None = unknown
    round_trip_cost_rate: Decimal  # e.g. 0.007


@dataclass(slots=True)
class ExitDecision:
    stop: Decimal | None
    stage: ExitStage
    highest_price: Decimal
    action: str | None = None            # "FULL" | "PARTIAL"
    reason: ExitReason | None = None
    fraction: Decimal | None = None
    stage_changes: list[tuple[str, str]] = field(default_factory=list)
    stop_changed: bool = False
    explanation: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)


def ratchet(old: Decimal | None, *candidates: Decimal | None) -> Decimal | None:
    """The one place a stop is combined. It can only go up."""
    values = [c for c in (old, *candidates) if c is not None]
    return max(values) if values else None


def evaluate(inputs: ExitInputs, profile: PolicyProfile) -> ExitDecision:
    entry, price = inputs.entry, inputs.price
    high = max(inputs.highest_price or price, price)
    risk = entry - inputs.initial_stop
    explanation: list[str] = []
    record = {
        "entry": str(entry), "initial_stop": str(inputs.initial_stop),
        "current_stop": str(inputs.current_stop) if inputs.current_stop is not None else None,
        "highest_price": str(high), "price": str(price),
        "atr": str(inputs.atr) if inputs.atr is not None else None,
        "trend_ok": inputs.trend_ok, "stage": inputs.stage.value, "partial_done": inputs.partial_done,
        "profile": profile.name,
    }

    stage = inputs.stage
    stop = inputs.current_stop
    changes: list[tuple[str, str]] = []

    if risk > 0:
        gain_r_high = (high - entry) / risk
        record["gain_r_at_high"] = str(gain_r_high.quantize(Decimal("0.01")))
        candidates: list[Decimal] = []

        # -- profit protection -------------------------------------------------
        percentage_exit = all(
            value is not None
            for value in (
                profile.net_profit_trigger_pct,
                profile.net_profit_floor_pct,
                profile.trail_drawdown_pct,
            )
        )
        if percentage_exit:
            trigger = entry * (
                Decimal("1")
                + inputs.round_trip_cost_rate
                + profile.net_profit_trigger_pct / HUNDRED
            )
            record["net_profit_trigger_price"] = str(trigger)
            if high >= trigger:
                floor = entry * (
                    Decimal("1")
                    + inputs.round_trip_cost_rate
                    + profile.net_profit_floor_pct / HUNDRED
                )
                peak_trail = high - entry * profile.trail_drawdown_pct / HUNDRED
                candidates.extend((floor, peak_trail))
                if _RANK[stage] < _RANK[ExitStage.TRAILING]:
                    changes.append((stage.value, ExitStage.TRAILING.value))
                    stage = ExitStage.TRAILING
                    explanation.append(
                        f"Estimated net profit reached {profile.net_profit_trigger_pct}%: "
                        f"locking at least {profile.net_profit_floor_pct}% net and trailing "
                        f"{profile.trail_drawdown_pct} percentage point(s) below the peak."
                    )
        elif gain_r_high >= profile.profit_lock_trigger_r:
            lock = entry * (Decimal("1") + inputs.round_trip_cost_rate) + profile.profit_lock_r * risk
            candidates.append(lock)
            if _RANK[stage] < _RANK[ExitStage.PROFIT_PROTECTION]:
                changes.append((stage.value, ExitStage.PROFIT_PROTECTION.value))
                stage = ExitStage.PROFIT_PROTECTION
                explanation.append(
                    f"Price reached {gain_r_high:.2f}R: stop lifted to break-even plus costs ({lock:.8f})."
                )

        # -- trailing --------------------------------------------------------------
        if not percentage_exit and gain_r_high >= profile.trail_trigger_r:
            cap = high * (Decimal("1") - profile.max_trail_distance_pct / HUNDRED)
            if inputs.atr is not None and inputs.atr > 0:
                trail = max(high - inputs.atr * profile.atr_trail_multiplier, cap)
                method = f"{profile.atr_trail_multiplier}x ATR below the high"
            else:
                trail = cap
                method = f"{profile.max_trail_distance_pct}% below the high (ATR unavailable)"
            candidates.append(trail)
            if _RANK[stage] < _RANK[ExitStage.TRAILING]:
                changes.append((stage.value, ExitStage.TRAILING.value))
                stage = ExitStage.TRAILING
                explanation.append(f"Price reached {gain_r_high:.2f}R: trailing activated ({method}).")

        new_stop = ratchet(stop, *candidates)
        stop_changed = new_stop != stop
        if stop_changed:
            explanation.append(f"Stop raised from {stop} to {new_stop:.8f}.")
        stop = new_stop
    else:
        stop_changed = False
        explanation.append("Initial risk is not positive; stages are frozen, the stop still applies.")

    decision = ExitDecision(
        stop=stop, stage=stage, highest_price=high, stage_changes=changes,
        stop_changed=stop_changed, explanation=explanation, inputs=record,
    )

    # -- one action at most, in priority order ----------------------------------------
    if stop is not None and price <= stop:
        decision.action = "FULL"
        decision.reason = ExitReason.STOP_LOSS if stage is ExitStage.INITIAL_RISK else ExitReason.TRAILING_STOP
        gap = (stop - price) / stop * HUNDRED
        decision.explanation.append(
            f"Price {price} is at/below the stop {stop:.8f}"
            + (f" — gapped {gap:.2f}% through it; exiting at market." if gap > Decimal("0.5") else "; exiting.")
        )
        return decision

    if stage is ExitStage.TRAILING and profile.trend_exit_enabled and inputs.trend_ok is False:
        decision.action = "FULL"
        decision.reason = ExitReason.STRATEGY_EXIT
        decision.explanation.append("While trailing, the 1h trend turned down (EMA20 < EMA50); exiting.")
        return decision

    if profile.partial_enabled and not inputs.partial_done and risk > 0:
        gain_r_now = (price - entry) / risk
        if gain_r_now >= profile.partial_trigger_r:
            decision.action = "PARTIAL"
            decision.reason = ExitReason.PARTIAL_TAKE_PROFIT
            decision.fraction = profile.partial_fraction
            decision.explanation.append(
                f"At {gain_r_now:.2f}R, realising {profile.partial_fraction * 100:.0f}% once; "
                "the rest keeps running."
            )
    return decision
