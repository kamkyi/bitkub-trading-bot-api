"""Order execution abstraction.

The order manager talks only to this interface. Whether an order is simulated or
real is a construction-time decision made in one place
(:func:`app.services.execution.factory.build_executor`), not a branch scattered
through the trading logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.core.enums import OrderSide, OrderStatus, OrderType, TradingMode
from app.exchanges.base import ExchangeFill
from app.services.fees import ZERO


@dataclass(slots=True)
class ExecutionRequest:
    symbol: str
    side: OrderSide
    order_type: OrderType
    client_order_id: str
    reference_price: Decimal
    # BUY orders are sized in quote (THB); SELL orders in base (crypto).
    quote_amount: Decimal | None = None
    base_qty: Decimal | None = None
    limit_price: Decimal | None = None


@dataclass(slots=True)
class ExecutionResult:
    status: OrderStatus
    filled_base_qty: Decimal = ZERO
    filled_quote_amount: Decimal = ZERO
    fee: Decimal = ZERO
    slippage_cost: Decimal = ZERO
    avg_fill_price: Decimal | None = None
    exchange_order_id: str | None = None
    fills: list[ExchangeFill] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    requires_reconciliation: bool = False
    # Safe category (OrderErrorCode value) for the user interface.
    error_code: str | None = None

    @property
    def is_partial(self) -> bool:
        return self.status is OrderStatus.PARTIAL_FILL

    @property
    def any_fill(self) -> bool:
        return self.filled_base_qty > 0


class OrderExecutionService(ABC):
    """Executes an already-authorised order. Never decides *whether* to trade."""

    mode: TradingMode

    @abstractmethod
    async def execute(self, request: ExecutionRequest) -> ExecutionResult: ...

    @abstractmethod
    async def cancel(self, symbol: str, exchange_order_id: str, side: OrderSide) -> bool: ...

    @abstractmethod
    async def fetch_order(
        self, symbol: str, exchange_order_id: str, side: OrderSide
    ) -> ExecutionResult: ...

    @abstractmethod
    async def available_quote_balance(self, quote_asset: str = "THB") -> Decimal | None:
        """Return available quote balance, or ``None`` when it cannot be determined.

        ``None`` means UNKNOWN and is treated by the risk manager as a hard
        rejection — never as zero.
        """
