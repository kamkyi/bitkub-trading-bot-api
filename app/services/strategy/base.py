"""Strategy contracts.

A strategy *proposes*. It has no access to balances, no reference to an order
manager, and no way to reach an exchange client — enforced by the fact that
:class:`MarketContext` simply does not carry those things. Authorisation belongs
to the risk manager and execution to the order manager.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from app.core.enums import SignalDecision, Timeframe
from app.indicators.engine import IndicatorSnapshot
from app.schemas.trading_settings import TradingSettings


@dataclass(slots=True)
class MarketRegime:
    """Whole-market backdrop, derived from BTC. Correlation is not diversification."""

    label: str = "UNKNOWN"  # BULLISH | NEUTRAL | BEARISH | UNKNOWN
    btc_above_ema50_1h: bool | None = None
    btc_momentum_pct: float | None = None
    detail: str = "BTC regime unavailable."

    @property
    def is_bearish(self) -> bool:
        return self.label == "BEARISH"


@dataclass(slots=True)
class MarketContext:
    """Everything a strategy is allowed to see."""

    symbol: str
    evaluated_at: datetime
    snapshots: dict[Timeframe, IndicatorSnapshot]
    settings: TradingSettings

    last_price: Decimal | None = None
    spread_pct: Decimal | None = None
    quote_volume_24h: Decimal | None = None
    percent_change_24h: Decimal | None = None
    orderbook_liquidity_thb: Decimal | None = None
    data_age_seconds: int | None = None
    data_fresh: bool = False
    regime: MarketRegime = field(default_factory=MarketRegime)

    def snapshot(self, timeframe: Timeframe) -> IndicatorSnapshot | None:
        return self.snapshots.get(timeframe)


@dataclass(slots=True)
class StrategySignal:
    """A scored, explained proposal. Never an instruction to trade."""

    symbol: str
    strategy: str
    score: int
    decision: SignalDecision
    reasons: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    components: dict[str, Any] = field(default_factory=dict)
    indicators: dict[str, Any] = field(default_factory=dict)

    price: Decimal | None = None
    atr: Decimal | None = None
    suggested_stop: Decimal | None = None
    suggested_take_profit: Decimal | None = None
    reward_risk: Decimal | None = None
    spread_pct: Decimal | None = None
    volatility_pct: Decimal | None = None
    data_age_seconds: int | None = None

    @property
    def is_candidate(self) -> bool:
        """A candidate, not an order. The risk manager still has to authorise it."""
        return self.decision is SignalDecision.BUY_CANDIDATE

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "strategy": self.strategy,
            "score": self.score,
            "signal": self.decision.value,
            "reasons": self.reasons,
            "risks": self.risks,
            "components": self.components,
            "price": str(self.price) if self.price is not None else None,
            "suggested_stop": str(self.suggested_stop) if self.suggested_stop is not None else None,
            "suggested_take_profit": (
                str(self.suggested_take_profit) if self.suggested_take_profit is not None else None
            ),
            "reward_risk": str(self.reward_risk) if self.reward_risk is not None else None,
        }


class Strategy(ABC):
    """Base class. Implementations must be pure functions of the context."""

    name: str = "abstract"
    display_name: str = "Abstract Strategy"
    description: str = ""
    required_timeframes: tuple[Timeframe, ...] = ()

    @abstractmethod
    def evaluate(self, context: MarketContext) -> StrategySignal: ...

    def decide(self, score: int, settings: TradingSettings) -> SignalDecision:
        """Map a score onto a decision band using runtime-configured thresholds."""
        if score >= settings.min_signal_score:
            return SignalDecision.BUY_CANDIDATE
        if score >= settings.watch_score_threshold:
            return SignalDecision.WATCH
        return SignalDecision.WAIT
