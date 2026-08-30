"""Position sizing.

Produces a *proposal*. Whatever comes out of here the risk manager may reduce or
reject outright — sizing is an opinion, risk is the authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.core.enums import PositionSizingMode
from app.schemas.trading_settings import TradingSettings
from app.services.fees import ZERO, q_money


@dataclass(slots=True)
class SizingResult:
    quote_amount: Decimal
    mode: PositionSizingMode
    reasoning: list[str]
    capped_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "quote_amount": str(self.quote_amount),
            "mode": self.mode.value,
            "reasoning": self.reasoning,
            "capped_by": self.capped_by,
        }


def size_position(
    settings: TradingSettings,
    *,
    score: int,
    entry_price: Decimal,
    stop_price: Decimal | None,
    available_capital: Decimal,
    max_position_override: Decimal | None = None,
) -> SizingResult:
    """Compute a proposed THB notional for one entry."""
    mode = settings.position_sizing_mode
    reasoning: list[str] = []
    ceiling = max_position_override or settings.max_position_thb

    if mode is PositionSizingMode.FIXED_AMOUNT:
        amount = settings.default_position_thb
        reasoning.append(f"Fixed sizing: {amount:,.2f} THB per position.")

    elif mode is PositionSizingMode.PERCENT_OF_CAPITAL:
        amount = settings.allocated_capital_thb * settings.position_pct_of_capital / Decimal("100")
        reasoning.append(
            f"{settings.position_pct_of_capital}% of {settings.allocated_capital_thb:,.2f} THB "
            f"allocated capital = {amount:,.2f} THB."
        )

    elif mode is PositionSizingMode.RISK_BASED:
        # Size so that a stop-out costs exactly the configured risk budget.
        risk_budget = settings.max_risk_per_trade_thb
        if stop_price is None or stop_price >= entry_price or entry_price <= 0:
            amount = settings.min_position_thb
            reasoning.append(
                "Risk-based sizing needs a valid stop below entry; none was available, "
                "so the minimum position size was used."
            )
        else:
            stop_distance_pct = (entry_price - stop_price) / entry_price
            amount = risk_budget / stop_distance_pct
            reasoning.append(
                f"Risking {risk_budget:,.2f} THB over a {stop_distance_pct * 100:.2f}% stop "
                f"distance implies a {amount:,.2f} THB position."
            )

    elif mode is PositionSizingMode.SIGNAL_WEIGHTED:
        fraction = Decimal("0")
        for tier in settings.signal_weighted_tiers:  # pre-sorted descending
            if score >= tier.min_score:
                fraction = tier.fraction_of_max_position
                reasoning.append(
                    f"Score {score} meets the >={tier.min_score} tier: "
                    f"{fraction * 100:.0f}% of the maximum position."
                )
                break
        if fraction == 0:
            reasoning.append(f"Score {score} did not reach any configured tier; size is zero.")
        amount = ceiling * fraction

    else:  # pragma: no cover - exhaustive over the enum
        amount = settings.min_position_thb
        reasoning.append("Unknown sizing mode; fell back to the minimum position.")

    capped_by: str | None = None
    if amount > ceiling:
        amount = ceiling
        capped_by = "max_position_thb"
        reasoning.append(f"Capped at the maximum position size of {ceiling:,.2f} THB.")

    if amount > available_capital:
        amount = available_capital
        capped_by = "available_capital"
        reasoning.append(f"Capped at {available_capital:,.2f} THB of remaining bot allocation.")

    if amount < settings.min_position_thb:
        reasoning.append(
            f"Resulting size {max(amount, ZERO):,.2f} THB is below the "
            f"{settings.min_position_thb:,.2f} THB minimum; no position can be opened."
        )
        return SizingResult(
            quote_amount=ZERO, mode=mode, reasoning=reasoning, capped_by=capped_by or "min_position_thb"
        )

    return SizingResult(quote_amount=q_money(amount), mode=mode, reasoning=reasoning, capped_by=capped_by)
