"""Live Bitkub execution.

Two invariants:

1. Every method that can move money awaits the live-trading guard first, via the
   guard injected into :class:`BitkubTradingClient`. A rejection propagates as
   :class:`LiveTradingNotAllowedError` — it is never converted into a paper
   order or swallowed.
2. A placement response is treated as provisional. The authoritative fill state
   comes from a follow-up ``order-info`` read; if that read fails, the result is
   marked ``requires_reconciliation`` rather than assumed filled, because "we
   don't know what happened" must not be recorded as "nothing happened".
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

from app.core.enums import OrderErrorCode, OrderSide, OrderStatus, OrderType, TradingMode
from app.core.errors import (
    ExchangeAuthError,
    ExchangeError,
    InsufficientBalanceError,
    LiveTradingNotAllowedError,
    ValidationError,
)
from app.core.logging import get_logger
from app.exchanges.base import ExchangeOrder
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.account import BitkubAccountClient
from app.exchanges.bitkub.trading import BitkubTradingClient
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.fees import ZERO, FeeModel

logger = get_logger(__name__)

# Give the exchange a moment to register the fill before reading it back.
ORDER_CONFIRM_DELAY_SECONDS = 0.75
ORDER_CONFIRM_ATTEMPTS = 3


def _exchange_definitely_refused(exc: Exception) -> bool:
    """True only when we KNOW the order was not placed.

    * the exchange answered with a Bitkub error code;
    * the exchange answered with an HTTP 4xx status (the request was refused);
    * insufficient balance / validation / auth — refusals, not ambiguity.
    Timeouts, transport errors, 5xx and unreadable 2xx bodies are ambiguous.
    """
    details = getattr(exc, "details", None) or {}
    if details.get("bitkub_error_code") is not None:
        return True
    if isinstance(exc, InsufficientBalanceError | ValidationError | ExchangeAuthError):
        return True
    status = details.get("status")
    return isinstance(status, int) and 400 <= status < 500


class BitkubOrderExecutionService(OrderExecutionService):
    mode = TradingMode.LIVE

    def __init__(
        self,
        trading_client: BitkubTradingClient,
        account_client: BitkubAccountClient,
        fee_model: FeeModel | None = None,
    ) -> None:
        self._trading = trading_client
        self._account = account_client
        self._fee_model = fee_model or FeeModel()

    def with_fee_model(self, fee_model: FeeModel) -> BitkubOrderExecutionService:
        return BitkubOrderExecutionService(self._trading, self._account, fee_model)

    # -- balances ------------------------------------------------------------

    async def available_quote_balance(self, quote_asset: str = "THB") -> Decimal | None:
        """Return ``None`` on any failure — UNKNOWN, never zero."""
        try:
            balances = await self._account.get_balances()
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "live.balance_unavailable",
                extra={"error_type": type(exc).__name__, "asset": quote_asset},
            )
            return None
        balance = balances.get(quote_asset.upper())
        return balance.available if balance else None

    async def available_base_balance(self, base_asset: str) -> Decimal | None:
        try:
            balances = await self._account.get_balances()
        except Exception as exc:  # noqa: BLE001
            logger.error("live.balance_unavailable", extra={"error_type": type(exc).__name__})
            return None
        balance = balances.get(base_asset.upper())
        return balance.available if balance else None

    # -- execution -----------------------------------------------------------

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        canonical = sym.normalize(request.symbol)
        try:
            placed = await self._place(request, canonical)
        except LiveTradingNotAllowedError:
            # Deliberately NOT caught here — the caller must see the refusal.
            raise
        except (ExchangeError, ValidationError, InsufficientBalanceError) as exc:
            definitive = _exchange_definitely_refused(exc)
            logger.error(
                "live.placement_failed",
                extra={
                    "symbol": canonical, "side": request.side.value,
                    "error_type": type(exc).__name__, "definitive": definitive,
                },
            )
            if definitive:
                # The exchange answered "no" (or nothing was sent): not placed.
                return ExecutionResult(
                    status=OrderStatus.REJECTED,
                    error=f"{type(exc).__name__}: {exc}",
                    error_code=(
                        OrderErrorCode.INSUFFICIENT_BALANCE.value
                        if isinstance(exc, InsufficientBalanceError)
                        else OrderErrorCode.EXCHANGE_REJECTED.value
                    ),
                )
            # A timeout, transport error, 5xx or unreadable success response
            # may still have reached the exchange: the outcome is UNKNOWN.
            return ExecutionResult(
                status=OrderStatus.UNKNOWN,
                error=f"{type(exc).__name__}: {exc}",
                error_code=OrderErrorCode.TIMEOUT_UNKNOWN.value,
                requires_reconciliation=True,
            )

        confirmed = await self._confirm(canonical, placed, request.side)
        result = self._to_result(confirmed or placed, request)
        if confirmed is None:
            result.requires_reconciliation = True
            result.error = (
                "Order was placed but its fill state could not be confirmed. "
                "Flagged for reconciliation."
            )
            logger.error(
                "live.confirmation_failed",
                extra={"symbol": canonical, "exchange_order_id": placed.exchange_order_id},
            )
        return result

    async def _place(self, request: ExecutionRequest, symbol: str) -> ExchangeOrder:
        if request.side is OrderSide.BUY:
            amount = request.quote_amount or ZERO
            if request.order_type is OrderType.LIMIT and request.limit_price:
                return await self._trading.place_limit_buy(
                    symbol, amount, request.limit_price, client_order_id=request.client_order_id
                )
            return await self._trading.place_market_buy(
                symbol, amount, client_order_id=request.client_order_id
            )
        qty = request.base_qty or ZERO
        if request.order_type is OrderType.LIMIT and request.limit_price:
            return await self._trading.place_limit_sell(
                symbol, qty, request.limit_price, client_order_id=request.client_order_id
            )
        return await self._trading.place_market_sell(
            symbol, qty, client_order_id=request.client_order_id
        )

    async def _confirm(
        self, symbol: str, placed: ExchangeOrder, side: OrderSide
    ) -> ExchangeOrder | None:
        """Read authoritative order state. Returns ``None`` if it cannot be read."""
        for attempt in range(ORDER_CONFIRM_ATTEMPTS):
            await asyncio.sleep(ORDER_CONFIRM_DELAY_SECONDS * (attempt + 1))
            try:
                order = await self._trading.get_order(symbol, placed.exchange_order_id, side)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "live.confirm_attempt_failed",
                    extra={"symbol": symbol, "attempt": attempt + 1, "error_type": type(exc).__name__},
                )
                continue
            if order.status.is_terminal or order.filled_base_qty > 0:
                return order
        return None

    def _to_result(self, order: ExchangeOrder, request: ExecutionRequest) -> ExecutionResult:
        avg = order.avg_fill_price
        slippage = ZERO
        if avg and order.filled_base_qty > 0:
            slippage = self._fee_model.slippage_cost(request.reference_price, avg, order.filled_base_qty)
        return ExecutionResult(
            status=order.status,
            filled_base_qty=order.filled_base_qty,
            filled_quote_amount=order.filled_quote_amount,
            fee=order.fee,
            slippage_cost=slippage,
            avg_fill_price=avg,
            exchange_order_id=order.exchange_order_id,
            fills=list(order.fills),
            raw=order.raw,
        )

    # -- lifecycle -----------------------------------------------------------

    async def cancel(self, symbol: str, exchange_order_id: str, side: OrderSide) -> bool:
        try:
            return await self._trading.cancel_order(symbol, exchange_order_id, side)
        except LiveTradingNotAllowedError:
            raise
        except ExchangeError as exc:
            # Code 21 ("order not found") means it is already gone: treat as cancelled.
            if exc.details.get("bitkub_error_code") == 21:
                logger.info(
                    "live.cancel_already_gone",
                    extra={"symbol": symbol, "exchange_order_id": exchange_order_id},
                )
                return True
            logger.error(
                "live.cancel_failed",
                extra={"symbol": symbol, "exchange_order_id": exchange_order_id,
                       "error_type": type(exc).__name__},
            )
            return False

    async def fetch_order(
        self, symbol: str, exchange_order_id: str, side: OrderSide
    ) -> ExecutionResult:
        order = await self._trading.get_order(symbol, exchange_order_id, side)
        return ExecutionResult(
            status=order.status,
            filled_base_qty=order.filled_base_qty,
            filled_quote_amount=order.filled_quote_amount,
            fee=order.fee,
            avg_fill_price=order.avg_fill_price,
            exchange_order_id=order.exchange_order_id,
            fills=list(order.fills),
            raw=order.raw,
        )

    async def open_orders(self, symbol: str) -> list[ExchangeOrder]:
        return await self._trading.get_open_orders(symbol)
