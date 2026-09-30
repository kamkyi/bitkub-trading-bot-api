"""In-process fakes for driving the trading engine in tests.

No network, no exchange: market data is whatever the test sets. The engine's
real risk manager, order manager, paper executor and persistence all run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.orm import Session

from app.core.enums import SignalDecision
from app.db.models import Signal
from app.exchanges.base import OrderBook, OrderBookLevel, Ticker
from app.services.market_data import FreshnessReport
from app.services.strategy.base import MarketRegime, StrategySignal


class FakeMarketData:
    def __init__(self) -> None:
        self.prices: dict[str, Decimal] = {}
        self.spread_pct: Decimal = Decimal("0.05")
        self.fresh: bool = True
        self.book_size: Decimal = Decimal("100000")
        self.quote_volume_24h: Decimal = Decimal("50000000")

    def set_price(self, symbol: str, price: str | Decimal) -> None:
        self.prices[symbol] = Decimal(str(price))

    # -- interface used by engine / scanner / paper executor --------------
    def reference_price(self, session: Session, symbol: str) -> Decimal | None:
        return self.prices.get(symbol)

    def stale_symbols(self, symbols: list[str], max_age_seconds: int) -> list[str]:
        return [symbol for symbol in symbols if symbol not in self.prices]

    def frozen_symbols(self) -> list[str]:
        return []

    def get_cached_ticker(self, symbol: str) -> Ticker | None:
        price = self.prices.get(symbol)
        if price is None:
            return None
        half = price * self.spread_pct / Decimal("200")
        return Ticker(
            symbol=symbol, last=price, highest_bid=price - half, lowest_ask=price + half,
            percent_change_24h=Decimal("1"), base_volume_24h=None,
            quote_volume_24h=self.quote_volume_24h, high_24h=None, low_24h=None,
            fetched_at=datetime.now(UTC),
        )

    def assess_freshness(self, session: Session, symbol: str, *, max_age_seconds: int, timeframe=None):  # noqa: ANN001
        return FreshnessReport(
            symbol=symbol, fresh=self.fresh,
            reasons=[] if self.fresh else ["Latest candle is too old."],
            candle_age_seconds=5 if self.fresh else 9999, ticker_age_seconds=1,
            max_age_seconds=max_age_seconds,
        )

    async def get_orderbook(self, symbol: str, limit: int = 20, **_: object) -> OrderBook:
        price = self.prices[symbol]
        return OrderBook(
            symbol=symbol,
            bids=[OrderBookLevel(price=price, size=self.book_size)],
            asks=[OrderBookLevel(price=price, size=self.book_size)],
            fetched_at=datetime.now(UTC),
        )


def auto_indicators(
    *,
    atr: float = 1.1,
    atr_ratio: float = 1.0,
    wick: float = 0.5,
    age: int = 30,
    support: float | None = None,
    resistance: float | None = 106.0,
    mom3_5m: float = 0.2,
    atr_pct_5m: float = 0.5,
) -> dict:
    """Indicator dicts as the scanner stores them on a signal."""
    return {
        "15m": {"atr14": atr, "atr_ratio_100": atr_ratio, "wick_ratio_20": wick,
                "age_seconds": age, "support": support},
        "1h": {"resistance": resistance},
        "5m": {"momentum_pct_3": mom3_5m, "atr_pct": atr_pct_5m},
    }


@dataclass
class FakeScan:
    signals: list[tuple[StrategySignal, int]]
    regime: MarketRegime = field(
        default_factory=lambda: MarketRegime(label="BULLISH", btc_momentum_pct=0.8)
    )

    @property
    def candidates(self) -> list[tuple[StrategySignal, int]]:
        return [(s, i) for s, i in self.signals if s.is_candidate]


def candidate(
    session: Session,
    symbol: str = "ETH_THB",
    *,
    price: str = "100",
    stop: str | None = "98",
    target: str | None = "104",
    score: int = 90,
    atr: str | None = "1.1",
    indicators: dict | None = None,
) -> tuple[StrategySignal, int]:
    """Persist a BUY_CANDIDATE signal row and return (signal, id)."""
    signal = StrategySignal(
        symbol=symbol,
        strategy="multi_timeframe_momentum",
        score=score,
        decision=SignalDecision.BUY_CANDIDATE,
        price=Decimal(price),
        atr=Decimal(atr) if atr else None,
        suggested_stop=Decimal(stop) if stop else None,
        suggested_take_profit=Decimal(target) if target else None,
        reward_risk=(
            (Decimal(target) - Decimal(price)) / (Decimal(price) - Decimal(stop))
            if stop and target else None
        ),
        spread_pct=Decimal("0.05"),
        indicators=indicators if indicators is not None else auto_indicators(),
    )
    row = Signal(
        symbol=symbol, strategy=signal.strategy, mode="paper", score=score,
        decision=signal.decision.value, price=signal.price, suggested_stop=signal.suggested_stop,
        suggested_take_profit=signal.suggested_take_profit,
    )
    session.add(row)
    session.commit()
    return signal, row.id
