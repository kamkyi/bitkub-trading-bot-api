"""Capital Allocation Advisor.

Answers "how much of the allocated capital is it sensible to have deployed right
now, given what the market currently looks like?" — and nothing more.

    Advisor      = ADVISES
    Risk Manager = AUTHORISES / REJECTS

The advisor cannot raise a limit, bypass a check or overrule a rejection. Its
output is an input to risk, never a substitute for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import RiskLevel
from app.schemas.trading_settings import TradingSettings
from app.services.fees import ZERO, q_money
from app.services.pnl import DailyRiskState
from app.services.strategy.base import MarketRegime, StrategySignal


@dataclass(slots=True)
class AllocationAdvice:
    allocated_capital: Decimal
    currently_deployed: Decimal
    recommended_deployable_capital: Decimal
    recommended_cash_reserve: Decimal
    remaining_headroom: Decimal
    risk_level: RiskLevel
    reasoning: list[str] = field(default_factory=list)
    suggested_position_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocated_capital": str(self.allocated_capital),
            "currently_deployed": str(self.currently_deployed),
            "recommended_deployable_capital": str(self.recommended_deployable_capital),
            "recommended_cash_reserve": str(self.recommended_cash_reserve),
            "remaining_headroom": str(self.remaining_headroom),
            "risk_level": self.risk_level.value,
            "reasoning": self.reasoning,
            "suggested_position_count": self.suggested_position_count,
        }


class CapitalAllocationAdvisor:
    """Deterministic, explainable heuristics. No hidden model, no black box."""

    def advise(
        self,
        *,
        settings: TradingSettings,
        signals: list[StrategySignal],
        currently_deployed: Decimal,
        open_position_count: int,
        daily: DailyRiskState,
        regime: MarketRegime,
        wallet_balance_known: bool = True,
    ) -> AllocationAdvice:
        allocated = settings.allocated_capital_thb
        reasoning: list[str] = []

        # Start from the configured exposure ceiling, then shade it down for risk.
        base = settings.max_portfolio_exposure_thb
        reasoning.append(
            f"Configured maximum portfolio exposure is {settings.max_portfolio_exposure_pct}% "
            f"of {allocated:,.0f} THB = {base:,.0f} THB."
        )

        candidates = [s for s in signals if s.is_candidate]
        strong = [s for s in candidates if s.score >= 90]
        multiplier = Decimal("1")

        if not candidates:
            multiplier *= Decimal("0")
            reasoning.append(
                "No signals currently meet the entry threshold. Doing nothing is the "
                "correct action; recommended deployment is zero."
            )
        elif len(candidates) == 1:
            multiplier *= Decimal("0.6")
            reasoning.append("Only one qualifying opportunity; concentrating is avoided.")
        else:
            reasoning.append(f"{len(candidates)} qualifying opportunities detected.")
            if strong:
                reasoning.append(f"{len(strong)} of them score 90 or above.")

        # Volatility: use the median ATR% across candidates.
        atr_pcts = [
            float(s.indicators.get("15m", {}).get("atr_pct") or 0)
            for s in candidates
            if s.indicators.get("15m")
        ]
        atr_pcts = [a for a in atr_pcts if a > 0]
        median_atr = sorted(atr_pcts)[len(atr_pcts) // 2] if atr_pcts else None
        if median_atr is not None and median_atr > 3.0:
            multiplier *= Decimal("0.7")
            reasoning.append(
                f"Market volatility is elevated (median ATR {median_atr:.2f}% of price); "
                "deploying less protects capital."
            )
        elif median_atr is not None:
            reasoning.append(f"Volatility is moderate (median ATR {median_atr:.2f}% of price).")

        # Correlation: THB-quoted alts move with BTC; several at once is one bet.
        if len(candidates) >= 3:
            multiplier *= Decimal("0.8")
            reasoning.append(
                "Signals across THB pairs are strongly correlated with BTC; treating them "
                "as independent would understate the real exposure."
            )

        if regime.is_bearish:
            multiplier *= Decimal("0.5")
            reasoning.append("BTC regime is bearish; halving the recommended deployment.")
        elif regime.label == "UNKNOWN":
            multiplier *= Decimal("0.7")
            reasoning.append("BTC regime is unknown; being conservative until it is established.")

        # The day's own results feed back into how much risk is sensible.
        if daily.daily_loss_limit_hit:
            multiplier *= Decimal("0")
            reasoning.append("The daily loss limit has been reached; no further deployment is advised.")
        elif daily.realized_net_pnl < 0:
            multiplier *= Decimal("0.7")
            reasoning.append(
                f"The day is down {abs(daily.realized_net_pnl):,.2f} THB; reducing size while "
                "conditions are unfavourable."
            )
        elif daily.milestone_reached:
            reasoning.append(
                f"The daily milestone of {settings.daily_profit_milestone_thb:,.0f} THB has been "
                "reached. Trading may continue, but only on setups that stand on their own merit."
            )
            if daily.protected_floor is not None:
                multiplier *= Decimal("0.6")
                reasoning.append(
                    f"Profit protection is active with a floor of {daily.protected_floor:,.2f} THB; "
                    "new risk is reduced to preserve it."
                )

        if daily.consecutive_losses >= settings.max_consecutive_losses:
            multiplier *= Decimal("0")
            reasoning.append(
                f"{daily.consecutive_losses} consecutive losses reached the configured limit; "
                "stopping is the correct response."
            )

        if not wallet_balance_known:
            multiplier *= Decimal("0")
            reasoning.append(
                "The exchange wallet balance is unknown. Capital that cannot be verified "
                "must not be deployed."
            )

        recommended = q_money(min(base * multiplier, allocated))
        headroom = q_money(max(ZERO, recommended - currently_deployed))
        reserve = q_money(max(ZERO, allocated - recommended))

        remaining_slots = max(0, settings.max_simultaneous_positions - open_position_count)
        suggested_positions = min(remaining_slots, len(candidates))

        risk_level = self._classify(
            multiplier=multiplier, median_atr=median_atr, regime=regime, daily=daily
        )
        reasoning.append(
            f"Recommended deployable capital {recommended:,.0f} THB with a "
            f"{reserve:,.0f} THB cash reserve."
        )

        return AllocationAdvice(
            allocated_capital=allocated,
            currently_deployed=q_money(currently_deployed),
            recommended_deployable_capital=recommended,
            recommended_cash_reserve=reserve,
            remaining_headroom=headroom,
            risk_level=risk_level,
            reasoning=reasoning,
            suggested_position_count=suggested_positions,
        )

    @staticmethod
    def _classify(
        *, multiplier: Decimal, median_atr: float | None, regime: MarketRegime, daily: DailyRiskState
    ) -> RiskLevel:
        if multiplier == 0 or daily.daily_loss_limit_hit:
            return RiskLevel.CONSERVATIVE
        score = 0
        if median_atr is not None and median_atr > 3.0:
            score += 2
        elif median_atr is not None and median_atr > 1.5:
            score += 1
        if regime.is_bearish:
            score += 2
        elif regime.label == "UNKNOWN":
            score += 1
        if daily.consecutive_losses >= 2:
            score += 1
        if score >= 4:
            return RiskLevel.HIGH
        if score >= 2:
            return RiskLevel.ELEVATED
        if score >= 1:
            return RiskLevel.MODERATE
        return RiskLevel.CONSERVATIVE


capital_allocation_advisor = CapitalAllocationAdvisor()
