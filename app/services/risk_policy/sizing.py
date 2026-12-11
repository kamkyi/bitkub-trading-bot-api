"""Risk-budget position sizing with fee-inclusive expected loss.

    effective_risk% = base_risk% x drawdown_mult x volatility_mult x btc_mult   (each <= 1)
    risk_budget     = min(basis x effective_risk% / 100, remaining daily loss budget)

    entry_fill      = reference x (1 + slippage + spread/2)
    stop_fill       = stop x (1 - slippage x stop_slippage_multiplier)
    loss_per_unit   = (entry_fill - stop_fill) + fee x entry_fill + fee x stop_fill

    notional        = floor_THB(risk_budget / loss_per_unit x entry_fill)
                      then capped by every limit, floored again
    expected_loss   = notional / entry_fill x loss_per_unit   (must be <= risk_budget)

A wider stop therefore always means a smaller position, never a larger loss.
Nothing here rounds up; if a safe size cannot be produced the result is a
rejection, never a "closest" order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import RiskReasonCode
from app.services.risk_policy.precision import floor_thb

HUNDRED = Decimal("100")
ONE = Decimal("1")


@dataclass(frozen=True, slots=True)
class LossModel:
    entry_fill: Decimal
    stop_fill: Decimal
    loss_per_unit: Decimal
    fee_per_unit: Decimal
    slippage_per_unit: Decimal

    @property
    def loss_fraction(self) -> Decimal:
        """Expected loss per 1 THB of notional if the stop is hit."""
        return self.loss_per_unit / self.entry_fill


def loss_model(
    *,
    reference: Decimal,
    stop: Decimal,
    fee_rate: Decimal,
    slippage_rate: Decimal,
    stop_slippage_multiplier: Decimal,
    spread_pct: Decimal,
) -> LossModel:
    if reference <= 0 or stop <= 0 or stop >= reference:
        raise ValueError("stop must be positive and below the reference price")
    if spread_pct < 0:
        raise ValueError("spread must not be negative")
    entry_fill = reference * (ONE + slippage_rate + spread_pct / HUNDRED / 2)
    stop_fill = stop * (ONE - slippage_rate * stop_slippage_multiplier)
    fees = fee_rate * entry_fill + fee_rate * stop_fill
    slippage = (entry_fill - reference) + (stop - stop_fill)
    return LossModel(
        entry_fill=entry_fill,
        stop_fill=stop_fill,
        loss_per_unit=(entry_fill - stop_fill) + fees,
        fee_per_unit=fees,
        slippage_per_unit=slippage,
    )


@dataclass(slots=True)
class SizingOutcome:
    ok: bool
    notional: Decimal = Decimal("0")
    base_qty_estimate: Decimal = Decimal("0")
    risk_budget: Decimal = Decimal("0")
    effective_risk_pct: Decimal = Decimal("0")
    expected_max_loss: Decimal = Decimal("0")
    estimated_fees: Decimal = Decimal("0")
    estimated_slippage: Decimal = Decimal("0")
    binding_limit: str | None = None
    reasons: list[str] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    reject_code: RiskReasonCode | None = None
    reject_message: str | None = None
    loss: LossModel | None = None


def risk_sized_order(
    *,
    reference: Decimal,
    stop: Decimal,
    spread_pct: Decimal | None,
    fee_rate: Decimal,
    slippage_rate: Decimal,
    stop_slippage_multiplier: Decimal,
    basis_value: Decimal,
    base_risk_pct: Decimal,
    drawdown_multiplier: Decimal,
    volatility_multiplier: Decimal,
    btc_multiplier: Decimal,
    remaining_daily_loss_budget: Decimal,
    caps: dict[str, Decimal],
    min_position_thb: Decimal,
    exchange_min_order_thb: Decimal,
) -> SizingOutcome:
    """Size one entry. ``caps`` maps a limit name to the maximum THB notional."""
    multipliers = (drawdown_multiplier, volatility_multiplier, btc_multiplier)
    inputs: dict[str, Any] = {
        "reference": str(reference), "stop": str(stop),
        "spread_pct": str(spread_pct) if spread_pct is not None else None,
        "fee_rate": str(fee_rate), "slippage_rate": str(slippage_rate),
        "stop_slippage_multiplier": str(stop_slippage_multiplier),
        "basis_value": str(basis_value), "base_risk_pct": str(base_risk_pct),
        "drawdown_multiplier": str(drawdown_multiplier),
        "volatility_multiplier": str(volatility_multiplier),
        "btc_multiplier": str(btc_multiplier),
        "remaining_daily_loss_budget": str(remaining_daily_loss_budget),
        "caps": {k: str(v) for k, v in caps.items()},
        "min_position_thb": str(min_position_thb),
        "exchange_min_order_thb": str(exchange_min_order_thb),
    }

    def reject(code: RiskReasonCode, message: str, **extra: Any) -> SizingOutcome:
        return SizingOutcome(ok=False, inputs=inputs, reject_code=code, reject_message=message, **extra)

    if spread_pct is None:
        return reject(RiskReasonCode.SPREAD_UNKNOWN, "Spread is unknown, so expected loss cannot be sized.")
    if any(m < 0 or m > 1 for m in multipliers):
        # Defensive: risk multipliers may only reduce risk.
        return reject(RiskReasonCode.RISK_EVALUATION_ERROR, "A risk multiplier was outside 0-1; refusing.")
    if basis_value <= 0 or base_risk_pct <= 0:
        return reject(RiskReasonCode.RISK_BUDGET, "The risk basis or base risk is not positive.")

    try:
        loss = loss_model(
            reference=reference, stop=stop, fee_rate=fee_rate, slippage_rate=slippage_rate,
            stop_slippage_multiplier=stop_slippage_multiplier, spread_pct=spread_pct,
        )
    except ValueError as exc:
        return reject(RiskReasonCode.STOP_INVALID, f"Expected loss cannot be computed: {exc}.")

    effective_pct = base_risk_pct * drawdown_multiplier * volatility_multiplier * btc_multiplier
    budget_from_pct = basis_value * effective_pct / HUNDRED
    risk_budget = min(budget_from_pct, remaining_daily_loss_budget)
    reasons = [
        f"Effective risk {effective_pct.normalize()}% = base {base_risk_pct}% x drawdown "
        f"{drawdown_multiplier} x volatility {volatility_multiplier} x BTC {btc_multiplier}.",
    ]
    if remaining_daily_loss_budget < budget_from_pct:
        reasons.append(
            f"Risk budget limited to the {remaining_daily_loss_budget:,.2f} THB left in today's loss budget."
        )
    if risk_budget <= 0:
        return reject(RiskReasonCode.DAILY_RISK_BUDGET, "No risk budget remains for today.",
                      effective_risk_pct=effective_pct, loss=loss)

    notional = floor_thb(risk_budget / loss.loss_per_unit * loss.entry_fill)
    binding = "risk_budget"
    for name, cap in caps.items():
        if cap < notional:
            notional = floor_thb(max(Decimal("0"), cap))
            binding = name
    if binding != "risk_budget":
        reasons.append(f"Size capped by {binding.replace('_', ' ')}.")

    expected = notional / loss.entry_fill * loss.loss_per_unit
    if expected > risk_budget:  # pragma: no cover - guaranteed by flooring; kept as a hard stop
        return reject(RiskReasonCode.RISK_BUDGET, "Rounded size would exceed the risk budget.", loss=loss)

    minimum = max(min_position_thb, exchange_min_order_thb)
    common = {
        "notional": notional, "risk_budget": risk_budget, "effective_risk_pct": effective_pct,
        "expected_max_loss": expected, "binding_limit": binding, "loss": loss,
    }
    if notional < exchange_min_order_thb:
        return reject(
            RiskReasonCode.BELOW_EXCHANGE_MINIMUM,
            f"The safe size of {notional:,.2f} THB is below the exchange minimum order of "
            f"{exchange_min_order_thb:,.2f} THB.", **common,
        )
    if notional < minimum:
        return reject(
            RiskReasonCode.BELOW_MIN_POSITION,
            f"The safe size of {notional:,.2f} THB is below the {min_position_thb:,.2f} THB minimum "
            "position; the trade is too small to take at this risk.", **common,
        )

    qty = notional / loss.entry_fill
    return SizingOutcome(
        ok=True,
        notional=notional,
        base_qty_estimate=qty,
        risk_budget=risk_budget,
        effective_risk_pct=effective_pct,
        expected_max_loss=expected,
        estimated_fees=qty * loss.fee_per_unit,
        estimated_slippage=qty * loss.slippage_per_unit,
        binding_limit=binding,
        reasons=reasons,
        inputs=inputs,
        loss=loss,
    )
