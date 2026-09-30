"""High-water-mark drawdown tiers.

The one rule this module exists to guarantee: risk never rises because the
account is losing. The tier multiplier is non-increasing in drawdown (the
settings model refuses anything else), and at the maximum drawdown new entries
stop altogether.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from app.schemas.trading_settings import DrawdownProtection

ZERO = Decimal("0")
HUNDRED = Decimal("100")


@dataclass(frozen=True, slots=True)
class DrawdownAssessment:
    drawdown_pct: Decimal
    tier_index: int
    multiplier: Decimal
    paused: bool
    latched: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "drawdown_pct": str(self.drawdown_pct),
            "tier_index": self.tier_index,
            "multiplier": str(self.multiplier),
            "paused": self.paused,
            "latched": self.latched,
            "reason": self.reason,
        }


def drawdown_pct(equity: Decimal, high_water_mark: Decimal) -> Decimal:
    """Percentage below the high-water mark; zero at or above it."""
    if high_water_mark <= 0:
        return ZERO
    if equity >= high_water_mark:
        return ZERO
    return (high_water_mark - equity) / high_water_mark * HUNDRED


def assess(
    current_drawdown_pct: Decimal, cfg: DrawdownProtection, *, latched: bool = False
) -> DrawdownAssessment:
    """Map a drawdown onto its tier, multiplier and pause state."""
    dd = max(ZERO, current_drawdown_pct)

    tier_index = 0
    multiplier = Decimal("1")
    if cfg.enabled:
        for index, tier in enumerate(cfg.tiers):
            if dd >= tier.min_drawdown_pct:
                tier_index = index
                multiplier = tier.risk_multiplier

    breached = dd >= cfg.max_drawdown_pct
    paused = breached or latched
    if breached:
        reason = (
            f"Drawdown of {dd:.2f}% has reached the {cfg.max_drawdown_pct}% maximum; "
            "new entries are paused."
        )
    elif latched:
        reason = (
            f"Entries remain paused after an earlier max-drawdown breach (now {dd:.2f}%). "
            "An operator must clear the pause."
        )
    elif multiplier < 1:
        reason = (
            f"Drawdown of {dd:.2f}% is in tier {tier_index}; risk is scaled to {multiplier}x."
        )
    else:
        reason = f"Drawdown of {dd:.2f}% is within normal limits; full configured risk."

    return DrawdownAssessment(
        drawdown_pct=dd,
        tier_index=tier_index,
        multiplier=ZERO if paused else multiplier,
        paused=paused,
        latched=latched,
        reason=reason,
    )
