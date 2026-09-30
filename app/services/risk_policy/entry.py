"""AUTO / MANUAL entry planning — the adaptive decision flow, as pure code.

Order of evaluation (any failure stops the flow with a reason code; there is
no fallback that could still produce a trade):

 1. fresh market data
 2. BTC regime (crash / unverifiable => no trade)
 3. coin volatility regime (ATR missing, stale, extreme => no trade)
 4. ATR (and profile for the regime)
 5. abnormal-pump veto
 6. stop from ATR + market structure, bounded
 7. realistic reward:risk to overhead resistance
 8. BTC / volatility / drawdown multipliers (each <= 1)
 9. risk budget and position size from the fee-inclusive stop loss
10. caps and exchange minimum, re-check of expected loss after rounding

The plan is then handed to the Risk Manager, which re-validates everything
independently. This module proposes; it never authorises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import PolicyMode, RiskReasonCode
from app.schemas.trading_settings import TradingSettings
from app.services.fees import FeeModel
from app.services.risk_policy import atr_stop, gates, volatility
from app.services.risk_policy.drawdown import DrawdownAssessment
from app.services.risk_policy.policy import AUTO_POLICY_VERSION, PolicyProfile, profile_for
from app.services.risk_policy.sizing import SizingOutcome, risk_sized_order


@dataclass(slots=True)
class EntryInputs:
    symbol: str
    reference: Decimal | None
    data_fresh: bool
    spread_pct: Decimal | None
    change_24h_pct: Decimal | None
    # 15m
    atr: float | None
    atr_ratio_100: float | None
    wick_ratio_20: float | None
    atr_age_seconds: int | None
    support_15m: float | None
    # 1h
    resistance_1h: float | None
    # 5m
    momentum_pct_3_5m: float | None
    atr_pct_5m: float | None
    # market
    btc_regime: str
    btc_momentum_pct: float | None
    # account
    drawdown: DrawdownAssessment
    basis_value: Decimal
    remaining_daily_loss_budget: Decimal
    caps: dict[str, Decimal]
    exchange_min_order_thb: Decimal


@dataclass(slots=True)
class EntryPlan:
    ok: bool
    policy: PolicyMode
    reject_code: RiskReasonCode | None = None
    reject_message: str | None = None
    regime: str | None = None
    profile: PolicyProfile | None = None
    stop: Decimal | None = None
    stop_method: str | None = None
    target: Decimal | None = None
    reward_risk: Decimal | None = None
    atr: Decimal | None = None
    atr_pct: Decimal | None = None
    volatility_multiplier: Decimal | None = None
    btc_multiplier: Decimal | None = None
    sizing: SizingOutcome | None = None
    gates: list[gates.GateResult] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return AUTO_POLICY_VERSION if self.policy is PolicyMode.AUTO else f"manual-{AUTO_POLICY_VERSION}"


def _d(value: float | Decimal | None) -> Decimal | None:
    if value is None:
        return None
    return value if isinstance(value, Decimal) else Decimal(str(value))


def plan_entry(policy: PolicyMode, inputs: EntryInputs, settings: TradingSettings) -> EntryPlan:
    if policy is PolicyMode.LEGACY:
        raise ValueError("plan_entry is for adaptive policies only")

    plan = EntryPlan(ok=False, policy=policy)
    recorded: dict[str, Any] = {"symbol": inputs.symbol}
    plan.inputs = recorded

    def stop_here(code: RiskReasonCode, message: str) -> EntryPlan:
        plan.reject_code, plan.reject_message = code, message
        plan.reasons.append(message)
        return plan

    # 1. fresh data -------------------------------------------------------------
    recorded["data_fresh"] = inputs.data_fresh
    if not inputs.data_fresh or inputs.reference is None or inputs.reference <= 0:
        return stop_here(RiskReasonCode.STALE_DATA, "Market data is stale or the price is unknown; no trade.")

    # 2. BTC regime -------------------------------------------------------------
    btc_gate = gates.btc_crash(inputs.btc_regime, inputs.btc_momentum_pct, settings.entry_gates)
    plan.gates.append(btc_gate)
    recorded["btc"] = btc_gate.inputs
    if not btc_gate.ok:
        return stop_here(btc_gate.code, btc_gate.message)  # type: ignore[arg-type]

    # 3-4. volatility regime & profile ------------------------------------------
    vol = volatility.classify(
        atr=inputs.atr, price=inputs.reference, atr_ratio=inputs.atr_ratio_100,
        wick_ratio=inputs.wick_ratio_20, atr_age_seconds=inputs.atr_age_seconds,
        max_age_seconds=settings.market_data_max_age_seconds,
    )
    recorded["volatility"] = vol.inputs
    plan.reasons.extend(vol.reasons)
    plan.regime = vol.regime.value if vol.regime else None
    plan.atr = _d(inputs.atr)
    if plan.atr is not None and inputs.reference:
        plan.atr_pct = plan.atr / inputs.reference * Decimal("100")
    if not vol.ok:
        plan.reject_code = vol.reject_code
        plan.reject_message = vol.reasons[-1]
        return plan
    profile = profile_for(policy, vol.regime, settings)  # type: ignore[arg-type]
    if profile is None:
        return stop_here(RiskReasonCode.EXTREME_VOLATILITY, "No risk profile exists for this regime; no trade.")
    plan.profile = profile
    plan.volatility_multiplier = profile.size_multiplier

    # 5. pump veto ----------------------------------------------------------------
    pump = gates.abnormal_pump(
        momentum_pct_3_5m=inputs.momentum_pct_3_5m, atr_pct_5m=inputs.atr_pct_5m,
        change_24h_pct=inputs.change_24h_pct, cfg=settings.entry_gates,
    )
    plan.gates.append(pump)
    recorded["pump"] = pump.inputs
    if not pump.ok:
        return stop_here(pump.code, pump.message)  # type: ignore[arg-type]

    # 6. stop -------------------------------------------------------------------------
    cost_pct = FeeModel(
        fee_rate=settings.trading_fee_rate, slippage_rate=settings.estimated_slippage_rate
    ).breakeven_move_pct()
    stop_sel = atr_stop.select_stop(
        entry=inputs.reference, atr=plan.atr, stop_multiplier=profile.atr_stop_multiplier,  # type: ignore[arg-type]
        support=_d(inputs.support_15m), round_trip_cost_pct=cost_pct,
        max_stop_distance_pct=settings.stop_loss.max_stop_distance_pct,
    )
    recorded["stop"] = stop_sel.inputs
    plan.reasons.extend(stop_sel.reasons)
    plan.stop, plan.stop_method = stop_sel.stop, stop_sel.method
    if not stop_sel.ok:
        plan.reject_code = stop_sel.reject_code
        plan.reject_message = stop_sel.reasons[-1]
        return plan

    # 7. reward:risk to resistance ------------------------------------------------------
    rr_gate, resistance, rr = gates.realistic_reward_risk(
        entry=inputs.reference, stop=stop_sel.stop,  # type: ignore[arg-type]
        resistance=_d(inputs.resistance_1h), min_reward_risk=profile.min_reward_risk,
    )
    plan.gates.append(rr_gate)
    recorded["reward_risk"] = rr_gate.inputs
    if not rr_gate.ok:
        return stop_here(rr_gate.code, rr_gate.message)  # type: ignore[arg-type]
    risk_per_unit = inputs.reference - stop_sel.stop  # type: ignore[operator]
    if resistance is not None:
        plan.target, plan.reward_risk = resistance, rr
        plan.reasons.append(f"Reward measured to 1h resistance at {resistance}: R:R {rr:.2f}.")
    else:
        # No structural cap: a nominal reference target for the R:R/fee checks.
        # Adaptive exits never sell at it — winners are allowed to run.
        nominal_r = max(profile.min_reward_risk, settings.take_profit.reward_risk_target)
        plan.target = inputs.reference + risk_per_unit * nominal_r
        plan.reward_risk = nominal_r
        plan.reasons.append(
            f"No overhead resistance in range; nominal reference target at {nominal_r}R "
            "(not an exit — the position trails)."
        )

    # 8. multipliers --------------------------------------------------------------------
    btc_mult, btc_why = gates.btc_size_multiplier(inputs.btc_regime, settings.entry_gates)
    plan.btc_multiplier = btc_mult
    plan.reasons.append(btc_why)
    dd_mult = inputs.drawdown.multiplier if not inputs.drawdown.paused else Decimal("0")
    if inputs.drawdown.paused:
        return stop_here(RiskReasonCode.DRAWDOWN_PAUSE, inputs.drawdown.reason)

    # 9-10. sizing ------------------------------------------------------------------------
    sizing = risk_sized_order(
        reference=inputs.reference, stop=stop_sel.stop,  # type: ignore[arg-type]
        spread_pct=inputs.spread_pct,
        fee_rate=settings.trading_fee_rate, slippage_rate=settings.estimated_slippage_rate,
        stop_slippage_multiplier=settings.stop_slippage_multiplier,
        basis_value=inputs.basis_value, base_risk_pct=settings.max_risk_per_trade_pct,
        drawdown_multiplier=dd_mult, volatility_multiplier=profile.size_multiplier,
        btc_multiplier=btc_mult, remaining_daily_loss_budget=inputs.remaining_daily_loss_budget,
        caps=inputs.caps, min_position_thb=settings.min_position_thb,
        exchange_min_order_thb=inputs.exchange_min_order_thb,
    )
    plan.sizing = sizing
    recorded["sizing"] = sizing.inputs
    if not sizing.ok:
        return stop_here(sizing.reject_code, sizing.reject_message or "Sizing failed.")  # type: ignore[arg-type]
    plan.reasons.extend(sizing.reasons)
    plan.ok = True
    return plan
