"""Exchange-agnostic interfaces and data transfer objects.

Bitkub is the first implementation, but nothing above this layer imports the
word "bitkub". Adding Binance/OKX/Kraken later means writing three classes, not
touching the strategy, risk or order layers.

Split into three narrow clients on purpose:

* :class:`ExchangeMarketDataClient` — public, works with no credentials.
* :class:`ExchangeAccountClient`     — private, read-only.
* :class:`ExchangeTradingClient`     — private, *moves money*.

Paper mode constructs only the first. There is deliberately no interface method
anywhere in this module for withdrawing funds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any

from app.core.enums import OrderSide, OrderStatus, OrderType, Timeframe


@dataclass(frozen=True, slots=True)
class MarketInfo:
    symbol: str  # canonical BASE_QUOTE, uppercase
    base_asset: str
    quote_asset: str
    status: str
    price_step: Decimal | None = None
    quantity_step: Decimal | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Ticker:
    symbol: str
    last: Decimal
    highest_bid: Decimal | None
    lowest_ask: Decimal | None
    percent_change_24h: Decimal | None
    base_volume_24h: Decimal | None
    quote_volume_24h: Decimal | None
    high_24h: Decimal | None
    low_24h: Decimal | None
    fetched_at: datetime
    # Only the websocket ticker reports this; None means "not reported", not "open".
    is_frozen: bool | None = None

    @property
    def spread(self) -> Decimal | None:
        if self.highest_bid is None or self.lowest_ask is None:
            return None
        return self.lowest_ask - self.highest_bid

    @property
    def spread_pct(self) -> Decimal | None:
        """Spread as a percentage of the mid price. A key liquidity gate."""
        if self.highest_bid is None or self.lowest_ask is None:
            return None
        mid = (self.highest_bid + self.lowest_ask) / Decimal("2")
        if mid <= 0:
            return None
        return (self.lowest_ask - self.highest_bid) / mid * Decimal("100")


@dataclass(frozen=True, slots=True)
class OrderBookLevel:
    price: Decimal
    size: Decimal


@dataclass(frozen=True, slots=True)
class OrderBook:
    symbol: str
    bids: list[OrderBookLevel]  # descending price
    asks: list[OrderBookLevel]  # ascending price
    fetched_at: datetime

    @property
    def best_bid(self) -> Decimal | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Decimal | None:
        return self.asks[0].price if self.asks else None

    @property
    def mid_price(self) -> Decimal | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / Decimal("2")

    def quote_liquidity(self, side: OrderSide, depth: int = 10) -> Decimal:
        """Quote-currency value resting on one side of the book."""
        levels = self.asks if side is OrderSide.BUY else self.bids
        return sum((lv.price * lv.size for lv in levels[:depth]), Decimal("0"))


@dataclass(frozen=True, slots=True)
class OHLCV:
    open_time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    is_closed: bool = True


@dataclass(frozen=True, slots=True)
class Balance:
    currency: str
    available: Decimal
    reserved: Decimal

    @property
    def total(self) -> Decimal:
        return self.available + self.reserved


@dataclass(frozen=True, slots=True)
class ExchangeFill:
    fill_id: str
    price: Decimal
    base_qty: Decimal
    quote_amount: Decimal
    fee: Decimal
    is_maker: bool
    filled_at: datetime


@dataclass(frozen=True, slots=True)
class ExchangeOrder:
    """Normalised view of an order as the exchange currently sees it."""

    exchange_order_id: str
    symbol: str
    side: OrderSide
    order_type: OrderType
    status: OrderStatus
    requested_quote_amount: Decimal | None
    requested_base_qty: Decimal | None
    filled_base_qty: Decimal
    filled_quote_amount: Decimal
    fee: Decimal
    client_order_id: str | None = None
    avg_fill_price: Decimal | None = None
    fills: list[ExchangeFill] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ExchangeStatus:
    ok: bool
    detail: str
    server_time: datetime | None = None


# --- interfaces ---------------------------------------------------------------


class ExchangeMarketDataClient(ABC):
    """Public data. Must be usable with no API credentials whatsoever."""

    name: str = "abstract"

    @abstractmethod
    async def get_status(self) -> ExchangeStatus: ...

    @abstractmethod
    async def get_markets(self) -> list[MarketInfo]: ...

    @abstractmethod
    async def get_tickers(self, symbols: list[str] | None = None) -> dict[str, Ticker]: ...

    @abstractmethod
    async def get_orderbook(self, symbol: str, limit: int = 20) -> OrderBook: ...

    @abstractmethod
    async def get_candles(
        self,
        symbol: str,
        timeframe: Timeframe,
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int = 400,
    ) -> list[OHLCV]: ...

    async def aclose(self) -> None:  # pragma: no cover - trivial
        return None


class ExchangeAccountClient(ABC):
    """Private, read-only. Never places orders."""

    @abstractmethod
    async def get_balances(self) -> dict[str, Balance]: ...


class ExchangeTradingClient(ABC):
    """Private, order-placing. Every implementation must call the live guard."""

    @abstractmethod
    async def place_market_buy(
        self, symbol: str, quote_amount: Decimal, *, client_order_id: str
    ) -> ExchangeOrder: ...

    @abstractmethod
    async def place_market_sell(
        self, symbol: str, base_qty: Decimal, *, client_order_id: str
    ) -> ExchangeOrder: ...

    @abstractmethod
    async def place_limit_buy(
        self, symbol: str, quote_amount: Decimal, price: Decimal, *, client_order_id: str
    ) -> ExchangeOrder: ...

    @abstractmethod
    async def place_limit_sell(
        self, symbol: str, base_qty: Decimal, price: Decimal, *, client_order_id: str
    ) -> ExchangeOrder: ...

    @abstractmethod
    async def cancel_order(self, symbol: str, exchange_order_id: str, side: OrderSide) -> bool: ...

    @abstractmethod
    async def get_order(
        self, symbol: str, exchange_order_id: str, side: OrderSide
    ) -> ExchangeOrder: ...

    @abstractmethod
    async def get_open_orders(self, symbol: str) -> list[ExchangeOrder]: ...
