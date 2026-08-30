"""Target feasibility analysis.

Answers "what would this daily target actually require?" using measurable
inputs — fees, slippage, expected trade count, win rate, volatility, the
configured risk ceiling — and classifies the difficulty.

These are ESTIMATES derived from assumptions the user supplies. Nothing here
is a forecast and nothing here is a guarantee. The classification exists to make
an unrealistic target obvious *before* someone tries to force the bot to hit it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import TargetDifficulty
from app.services.fees import ZERO, FeeModel, infrastructure_cost_for_period, q_money

DISCLAIMER = (
    "All figures are estimates derived from the assumptions supplied. They are not "
    "predictions, and no trading outcome is guaranteed. A day with zero trades and "
    "zero profit is a valid and often correct result."
)


@dataclass(slots=True)
class FeasibilityInputs:
    capital_thb: Decimal
    daily_target_thb: Decimal
    trades_per_day: int = 3
    expected_win_move_pct: Decimal = Decimal("1.5")
    stop_loss_pct: Decimal = Decimal("1.0")
    expected_win_rate_pct: Decimal = Decimal("50")
    fee_rate: Decimal = Decimal("0.0025")
    slippage_rate: Decimal = Decimal("0.001")
    position_size_thb: Decimal | None = None
    max_risk_per_trade_pct: Decimal = Decimal("1.0")
    server_monthly_cost_thb: Decimal = Decimal("600")
    observed_volatility_pct: Decimal | None = None
    historical_win_rate_pct: Decimal | None = None
    historical_expectancy_thb: Decimal | None = None


@dataclass(slots=True)
class FeasibilityResult:
    difficulty: TargetDifficulty
    target_return_pct: Decimal
    required_gross_return_pct: Decimal
    breakeven_move_pct: Decimal
    round_trip_cost_pct: Decimal
    estimated_fees_per_day_thb: Decimal
    estimated_slippage_per_day_thb: Decimal
    required_move_per_trade_pct: Decimal
    expected_value_per_trade_thb: Decimal
    expected_daily_net_thb: Decimal
    daily_infrastructure_cost_thb: Decimal
    required_daily_net_incl_costs_thb: Decimal
    implied_risk_per_day_thb: Decimal
    position_size_thb: Decimal
    achievable_with_assumptions: bool
    reasoning: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty.value,
            "target_return_pct": str(self.target_return_pct),
            "required_gross_return_pct": str(self.required_gross_return_pct),
            "breakeven_move_pct": str(self.breakeven_move_pct),
            "round_trip_cost_pct": str(self.round_trip_cost_pct),
            "estimated_fees_per_day_thb": str(self.estimated_fees_per_day_thb),
            "estimated_slippage_per_day_thb": str(self.estimated_slippage_per_day_thb),
            "required_move_per_trade_pct": str(self.required_move_per_trade_pct),
            "expected_value_per_trade_thb": str(self.expected_value_per_trade_thb),
            "expected_daily_net_thb": str(self.expected_daily_net_thb),
            "daily_infrastructure_cost_thb": str(self.daily_infrastructure_cost_thb),
            "required_daily_net_incl_costs_thb": str(self.required_daily_net_incl_costs_thb),
            "implied_risk_per_day_thb": str(self.implied_risk_per_day_thb),
            "position_size_thb": str(self.position_size_thb),
            "achievable_with_assumptions": self.achievable_with_assumptions,
            "reasoning": self.reasoning,
            "warnings": self.warnings,
            "disclaimer": self.disclaimer,
        }


def analyse(inputs: FeasibilityInputs) -> FeasibilityResult:
    if inputs.capital_thb <= 0:
        raise ValueError("capital must be greater than zero")

    fee_model = FeeModel(fee_rate=inputs.fee_rate, slippage_rate=inputs.slippage_rate)
    reasoning: list[str] = []
    warnings: list[str] = []

    target_return_pct = q_money(inputs.daily_target_thb / inputs.capital_thb * Decimal("100"))
    round_trip_pct = q_money(fee_model.round_trip_cost_rate * Decimal("100"))
    breakeven_pct = q_money(fee_model.breakeven_move_pct())

    position = inputs.position_size_thb or (inputs.capital_thb / Decimal("5"))
    trades = max(1, inputs.trades_per_day)

    daily_notional = position * Decimal(trades)
    fees_per_day = q_money(daily_notional * inputs.fee_rate * 2)
    slippage_per_day = q_money(daily_notional * inputs.slippage_rate * 2)

    infra_daily = infrastructure_cost_for_period(inputs.server_monthly_cost_thb, 1)
    required_net_incl_costs = q_money(inputs.daily_target_thb + infra_daily)

    # Gross return the strategy must produce before costs are taken out.
    required_gross_thb = required_net_incl_costs + fees_per_day + slippage_per_day
    required_gross_return_pct = q_money(required_gross_thb / inputs.capital_thb * Decimal("100"))

    required_move_per_trade_pct = q_money(
        required_gross_thb / daily_notional * Decimal("100") if daily_notional > 0 else ZERO
    )

    # Expected value per trade under the supplied win rate.
    win_rate = inputs.historical_win_rate_pct or inputs.expected_win_rate_pct
    p_win = win_rate / Decimal("100")
    gross_win = position * inputs.expected_win_move_pct / Decimal("100")
    gross_loss = position * inputs.stop_loss_pct / Decimal("100")
    cost_per_trade = position * fee_model.round_trip_cost_rate
    ev_per_trade = q_money(p_win * gross_win - (Decimal("1") - p_win) * gross_loss - cost_per_trade)
    expected_daily_net = q_money(ev_per_trade * Decimal(trades))

    implied_risk_per_day = q_money(gross_loss * Decimal(trades))
    max_risk_thb = inputs.capital_thb * inputs.max_risk_per_trade_pct / Decimal("100")

    reasoning.append(
        f"A {inputs.daily_target_thb:,.0f} THB target on {inputs.capital_thb:,.0f} THB of capital "
        f"is a {target_return_pct}% daily return."
    )
    reasoning.append(
        f"At a {inputs.fee_rate * 100}% fee and {inputs.slippage_rate * 100}% slippage per side, a "
        f"round trip costs {round_trip_pct}% — price must move {breakeven_pct}% just to break even."
    )
    reasoning.append(
        f"{trades} trade(s)/day at {position:,.0f} THB each turns over {daily_notional:,.0f} THB, "
        f"costing roughly {fees_per_day:,.0f} THB in fees and {slippage_per_day:,.0f} THB in slippage."
    )
    reasoning.append(
        f"Including {infra_daily:,.2f} THB/day of infrastructure, the strategy must generate about "
        f"{required_gross_return_pct}% gross daily, i.e. an average {required_move_per_trade_pct}% "
        f"move captured on every trade."
    )
    reasoning.append(
        f"At a {win_rate}% win rate with {inputs.expected_win_move_pct}% winners and "
        f"{inputs.stop_loss_pct}% losers, expected value is {ev_per_trade:,.2f} THB per trade "
        f"({expected_daily_net:,.2f} THB/day)."
    )

    if ev_per_trade <= 0:
        warnings.append(
            "Expected value per trade is zero or negative under these assumptions. This target "
            "cannot be reached by trading more often — more trades would lose money faster."
        )
    if implied_risk_per_day > max_risk_thb * Decimal(trades):
        warnings.append(
            f"The implied risk of {implied_risk_per_day:,.0f} THB/day exceeds the configured "
            f"per-trade risk ceiling of {max_risk_thb:,.0f} THB across {trades} trades."
        )
    if inputs.expected_win_move_pct <= breakeven_pct:
        warnings.append(
            f"The expected winning move of {inputs.expected_win_move_pct}% does not clear the "
            f"{breakeven_pct}% break-even cost. Every 'winner' would still be a loss."
        )
    if inputs.observed_volatility_pct is not None and inputs.observed_volatility_pct > 0:
        if required_move_per_trade_pct > inputs.observed_volatility_pct * Decimal("2"):
            warnings.append(
                f"The required {required_move_per_trade_pct}% move per trade is more than twice the "
                f"observed {inputs.observed_volatility_pct}% volatility; such moves are rare."
            )
        reasoning.append(
            f"Observed market volatility is {inputs.observed_volatility_pct}% per bar, against a "
            f"required {required_move_per_trade_pct}% capture per trade."
        )
    if inputs.historical_expectancy_thb is not None:
        reasoning.append(
            f"Historically this strategy has produced {inputs.historical_expectancy_thb:,.2f} THB "
            f"per trade, implying {inputs.historical_expectancy_thb * Decimal(trades):,.2f} THB/day "
            f"at {trades} trades."
        )

    difficulty = _classify(
        target_return_pct=target_return_pct,
        required_move_per_trade_pct=required_move_per_trade_pct,
        breakeven_pct=breakeven_pct,
        ev_per_trade=ev_per_trade,
        expected_daily_net=expected_daily_net,
        daily_target=inputs.daily_target_thb,
        volatility_pct=inputs.observed_volatility_pct,
    )
    reasoning.append(
        f"Classified as {difficulty.value}: a {target_return_pct}% daily return requiring a "
        f"{required_move_per_trade_pct}% average capture against a {breakeven_pct}% cost floor."
    )

    return FeasibilityResult(
        difficulty=difficulty,
        target_return_pct=target_return_pct,
        required_gross_return_pct=required_gross_return_pct,
        breakeven_move_pct=breakeven_pct,
        round_trip_cost_pct=round_trip_pct,
        estimated_fees_per_day_thb=fees_per_day,
        estimated_slippage_per_day_thb=slippage_per_day,
        required_move_per_trade_pct=required_move_per_trade_pct,
        expected_value_per_trade_thb=ev_per_trade,
        expected_daily_net_thb=expected_daily_net,
        daily_infrastructure_cost_thb=infra_daily,
        required_daily_net_incl_costs_thb=required_net_incl_costs,
        implied_risk_per_day_thb=implied_risk_per_day,
        position_size_thb=q_money(position),
        achievable_with_assumptions=expected_daily_net >= required_net_incl_costs,
        reasoning=reasoning,
        warnings=warnings,
    )


def _classify(
    *,
    target_return_pct: Decimal,
    required_move_per_trade_pct: Decimal,
    breakeven_pct: Decimal,
    ev_per_trade: Decimal,
    expected_daily_net: Decimal,
    daily_target: Decimal,
    volatility_pct: Decimal | None,
) -> TargetDifficulty:
    """Score the target on measurable inputs, then band the score."""
    score = 0

    # Daily return demanded of the capital.
    if target_return_pct >= Decimal("5"):
        score += 4
    elif target_return_pct >= Decimal("3"):
        score += 3
    elif target_return_pct >= Decimal("1.5"):
        score += 2
    elif target_return_pct >= Decimal("0.75"):
        score += 1

    # How much of the required move is pure cost.
    if breakeven_pct > 0:
        cost_ratio = required_move_per_trade_pct / breakeven_pct
        if cost_ratio >= Decimal("4"):
            score += 3
        elif cost_ratio >= Decimal("2"):
            score += 2
        elif cost_ratio >= Decimal("1"):
            score += 1

    # Does the assumed edge actually reach the target?
    if ev_per_trade <= 0:
        score += 4
    elif expected_daily_net < daily_target:
        score += 2

    if volatility_pct is not None and volatility_pct > 0:
        if required_move_per_trade_pct > volatility_pct * Decimal("2"):
            score += 2
        elif required_move_per_trade_pct > volatility_pct:
            score += 1

    if score >= 9:
        return TargetDifficulty.EXTREME
    if score >= 7:
        return TargetDifficulty.VERY_AGGRESSIVE
    if score >= 5:
        return TargetDifficulty.AGGRESSIVE
    if score >= 3:
        return TargetDifficulty.MODERATE
    return TargetDifficulty.CONSERVATIVE
