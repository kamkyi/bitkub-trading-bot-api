"""Bitkub private trading client — the only code in the project that can move
real money.

Two hard rules are enforced here rather than by convention:

1. Every order-placing method awaits the injected live-trading guard *first*.
   The guard raises :class:`LiveTradingNotAllowedError`, which is never caught
   and converted into a paper order anywhere in the codebase.
2. Order placement is never retried on a timeout. A ``place-bid`` that times out
   may already have been accepted; retrying it would open a second position.
   The call fails closed and the order is left for reconciliation.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from app.core.enums import OrderSide, OrderStatus, OrderType
from app.core.errors import ExchangeResponseError, ValidationError
from app.core.logging import get_logger
from app.exchanges.base import ExchangeFill, ExchangeOrder, ExchangeTradingClient
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.client import BitkubHTTPClient
from app.exchanges.bitkub.public import to_decimal

logger = get_logger(__name__)

PLACE_BID_PATH = "/api/v3/market/place-bid"
PLACE_ASK_PATH = "/api/v3/market/place-ask"
CANCEL_ORDER_PATH = "/api/v3/market/cancel-order"
OPEN_ORDERS_PATH = "/api/v3/market/my-open-orders"
ORDER_INFO_PATH = "/api/v3/market/order-info"

LiveGuard = Callable[[], Awaitable[None]]

# Bitkub order-info `status` values, mapped onto our lifecycle.
_STATUS_MAP: dict[str, OrderStatus] = {
    "filled": OrderStatus.FILLED,
    "closed": OrderStatus.FILLED,
    "unfilled": OrderStatus.OPEN,
    "open": OrderStatus.OPEN,
    "partially_filled": OrderStatus.PARTIAL_FILL,
    "partial_filled": OrderStatus.PARTIAL_FILL,
    "cancelled": OrderStatus.CANCELLED,
    "canceled": OrderStatus.CANCELLED,
    "rejected": OrderStatus.REJECTED,
    "expired": OrderStatus.EXPIRED,
}


async def _no_guard() -> None:  # pragma: no cover - replaced at construction
    raise RuntimeError(
        "BitkubTradingClient was constructed without a live-trading guard. Refusing to trade."
    )


class BitkubTradingClient(ExchangeTradingClient):
    def __init__(
        self,
        http: BitkubHTTPClient | None = None,
        *,
        guard: LiveGuard | None = None,
    ) -> None:
        self._http = http or BitkubHTTPClient()
        # Default is a guard that always refuses, so forgetting to inject one
        # disables trading rather than enabling it.
        self._guard: LiveGuard = guard or _no_guard

    # -- helpers -------------------------------------------------------------

    @staticmethod
    def _require_positive(name: str, value: Decimal) -> None:
        if value is None or value <= 0:
            raise ValidationError(f"{name} must be greater than zero", details={name: str(value)})

    def _parse_placement(
        self,
        raw: Any,
        *,
        symbol: str,
        side: OrderSide,
        order_type: OrderType,
        client_order_id: str,
        requested_quote_amount: Decimal | None,
        requested_base_qty: Decimal | None,
    ) -> ExchangeOrder:
        """Parse a place-bid / place-ask result.

        The placement response is treated as *provisional*. The order manager
        immediately re-reads authoritative state via ``get_order``; if that read
        fails the order is flagged for reconciliation rather than assumed filled.
        """
        if not isinstance(raw, dict):
            raise ExchangeResponseError(
                "Bitkub order placement returned an unexpected shape",
                details={"symbol": symbol, "side": side.value},
            )
        order_id = str(raw.get("id") or "")
        if not order_id:
            raise ExchangeResponseError(
                "Bitkub order placement returned no order id",
                details={"symbol": symbol, "side": side.value},
            )

        amt = to_decimal(raw.get("amt"), Decimal("0")) or Decimal("0")
        rec = to_decimal(raw.get("rec"), Decimal("0")) or Decimal("0")
        fee = to_decimal(raw.get("fee"), Decimal("0")) or Decimal("0")
        rate = to_decimal(raw.get("rat"))

        if side is OrderSide.BUY:
            # BUY: amt is THB spent, rec is crypto received.
            filled_quote, filled_base = amt, rec
        else:
            # SELL: amt is crypto sold, rec is THB received.
            filled_quote, filled_base = rec, amt

        avg_price: Decimal | None = None
        if filled_base > 0 and filled_quote > 0:
            avg_price = filled_quote / filled_base
        elif rate and rate > 0:
            avg_price = rate

        return ExchangeOrder(
            exchange_order_id=order_id,
            symbol=symbol,
            side=side,
            order_type=order_type,
            # Provisional: never claim FILLED from a placement response alone.
            status=OrderStatus.SUBMITTED,
            requested_quote_amount=requested_quote_amount,
            requested_base_qty=requested_base_qty,
            filled_base_qty=filled_base,
            filled_quote_amount=filled_quote,
            fee=fee,
            client_order_id=str(raw.get("ci") or client_order_id),
            avg_fill_price=avg_price,
            raw=raw,
        )

    async def _place(
        self,
        path: str,
        *,
        symbol: str,
        side: OrderSide,
        order_type: OrderType,
        amount: Decimal,
        rate: Decimal,
        client_order_id: str,
    ) -> ExchangeOrder:
        # ---- the single choke point for every real-money order --------------
        await self._guard()

        canonical = sym.normalize(symbol)
        payload: dict[str, Any] = {
            "sym": sym.to_private_body(canonical),
            # Exact decimals (see auth.encode_body) — never float.
            "amt": amount,
            "rat": rate,
            "typ": order_type.value,
            "client_id": client_order_id,
        }
        logger.info(
            "bitkub.place_order",
            extra={
                "symbol": canonical,
                "side": side.value,
                "type": order_type.value,
                "amount": str(amount),
                "rate": str(rate),
                "client_order_id": client_order_id,
            },
        )
        # retry=False: a duplicated order is far worse than a failed one.
        raw = await self._http.request("POST", path, payload=payload, signed=True, retry=False)
        return self._parse_placement(
            raw,
            symbol=canonical,
            side=side,
            order_type=order_type,
            client_order_id=client_order_id,
            requested_quote_amount=amount if side is OrderSide.BUY else None,
            requested_base_qty=amount if side is OrderSide.SELL else None,
        )

    # -- placement -----------------------------------------------------------

    async def place_market_buy(
        self, symbol: str, quote_amount: Decimal, *, client_order_id: str
    ) -> ExchangeOrder:
        self._require_positive("quote_amount", quote_amount)
        return await self._place(
            PLACE_BID_PATH,
            symbol=symbol,
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            amount=quote_amount,
            rate=Decimal("0"),  # documented: rat = 0 for a market order
            client_order_id=client_order_id,
        )

    async def place_market_sell(
        self, symbol: str, base_qty: Decimal, *, client_order_id: str
    ) -> ExchangeOrder:
        self._require_positive("base_qty", base_qty)
        return await self._place(
            PLACE_ASK_PATH,
            symbol=symbol,
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            amount=base_qty,
            rate=Decimal("0"),
            client_order_id=client_order_id,
        )

    async def place_limit_buy(
        self, symbol: str, quote_amount: Decimal, price: Decimal, *, client_order_id: str
    ) -> ExchangeOrder:
        self._require_positive("quote_amount", quote_amount)
        self._require_positive("price", price)
        return await self._place(
            PLACE_BID_PATH,
            symbol=symbol,
            side=OrderSide.BUY,
            order_type=OrderType.LIMIT,
            amount=quote_amount,
            rate=price,
            client_order_id=client_order_id,
        )

    async def place_limit_sell(
        self, symbol: str, base_qty: Decimal, price: Decimal, *, client_order_id: str
    ) -> ExchangeOrder:
        self._require_positive("base_qty", base_qty)
        self._require_positive("price", price)
        return await self._place(
            PLACE_ASK_PATH,
            symbol=symbol,
            side=OrderSide.SELL,
            order_type=OrderType.LIMIT,
            amount=base_qty,
            rate=price,
            client_order_id=client_order_id,
        )

    # -- management ----------------------------------------------------------

    async def cancel_order(self, symbol: str, exchange_order_id: str, side: OrderSide) -> bool:
        """POST /api/v3/market/cancel-order. Idempotent from our perspective:
        "order not found" (code 21) is surfaced by the transport as an error,
        and callers treat it as already-cancelled."""
        await self._guard()
        canonical = sym.normalize(symbol)
        payload = {
            "sym": sym.to_private_body(canonical),
            "id": str(exchange_order_id),
            "sd": side.value,
        }
        await self._http.request("POST", CANCEL_ORDER_PATH, payload=payload, signed=True, retry=False)
        logger.info(
            "bitkub.cancel_order",
            extra={"symbol": canonical, "exchange_order_id": exchange_order_id, "side": side.value},
        )
        return True

    async def get_order(self, symbol: str, exchange_order_id: str, side: OrderSide) -> ExchangeOrder:
        """GET /api/v3/market/order-info — the authoritative fill state."""
        canonical = sym.normalize(symbol)
        raw = await self._http.request(
            "GET",
            ORDER_INFO_PATH,
            params={"sym": sym.to_rest_v3(canonical), "id": str(exchange_order_id), "sd": side.value},
            signed=True,
        )
        if not isinstance(raw, dict):
            raise ExchangeResponseError(
                "Bitkub order-info returned an unexpected shape",
                details={"symbol": canonical, "exchange_order_id": exchange_order_id},
            )

        status_text = str(raw.get("status") or "").lower()
        status = _STATUS_MAP.get(status_text)
        if status is None:
            status = (
                OrderStatus.PARTIAL_FILL if raw.get("partial_filled") else OrderStatus.OPEN
            )
        elif status is OrderStatus.OPEN and raw.get("partial_filled"):
            status = OrderStatus.PARTIAL_FILL

        total = to_decimal(raw.get("total"), Decimal("0")) or Decimal("0")
        filled = to_decimal(raw.get("filled"), Decimal("0")) or Decimal("0")
        fee = to_decimal(raw.get("fee"), Decimal("0")) or Decimal("0")
        rate = to_decimal(raw.get("rate"))

        fills: list[ExchangeFill] = []
        filled_base = Decimal("0")
        filled_quote = Decimal("0")
        for entry in raw.get("history") or []:
            if not isinstance(entry, dict):
                continue
            fill_rate = to_decimal(entry.get("rate")) or rate or Decimal("0")
            fill_amount = to_decimal(entry.get("amount"), Decimal("0")) or Decimal("0")
            fill_fee = to_decimal(entry.get("fee"), Decimal("0")) or Decimal("0")
            ts = entry.get("timestamp")
            filled_at = (
                datetime.fromtimestamp(int(ts) / 1000, tz=UTC) if ts else datetime.now(UTC)
            )
            if side is OrderSide.BUY:
                # history `amount` is quote (THB) for a bid
                quote_amount = fill_amount
                base_qty = (fill_amount / fill_rate) if fill_rate > 0 else Decimal("0")
            else:
                base_qty = fill_amount
                quote_amount = fill_amount * fill_rate
            filled_base += base_qty
            filled_quote += quote_amount
            fills.append(
                ExchangeFill(
                    fill_id=str(entry.get("txn_id") or entry.get("id") or f"{exchange_order_id}-{len(fills)}"),
                    price=fill_rate,
                    base_qty=base_qty,
                    quote_amount=quote_amount,
                    fee=fill_fee,
                    is_maker=bool(entry.get("is_maker", False)),
                    filled_at=filled_at,
                )
            )

        if not fills and filled > 0:
            # No history array: fall back to the aggregate fields.
            if side is OrderSide.BUY:
                filled_quote = filled
                filled_base = (filled / rate) if rate and rate > 0 else Decimal("0")
            else:
                filled_base = filled
                filled_quote = filled * rate if rate else Decimal("0")

        avg_price = (filled_quote / filled_base) if filled_base > 0 else rate

        return ExchangeOrder(
            exchange_order_id=str(raw.get("id") or exchange_order_id),
            symbol=canonical,
            side=side,
            order_type=OrderType.LIMIT if rate and rate > 0 else OrderType.MARKET,
            status=status,
            requested_quote_amount=total if side is OrderSide.BUY else None,
            requested_base_qty=total if side is OrderSide.SELL else None,
            filled_base_qty=filled_base,
            filled_quote_amount=filled_quote,
            fee=fee,
            client_order_id=str(raw.get("client_id") or "") or None,
            avg_fill_price=avg_price,
            fills=fills,
            raw=raw,
        )

    async def get_open_orders(self, symbol: str) -> list[ExchangeOrder]:
        """GET /api/v3/market/my-open-orders — used by restart reconciliation."""
        canonical = sym.normalize(symbol)
        raw = await self._http.request(
            "GET", OPEN_ORDERS_PATH, params={"sym": sym.to_rest_v3(canonical)}, signed=True
        )
        if not isinstance(raw, list):
            raise ExchangeResponseError(
                "Bitkub my-open-orders returned an unexpected shape", details={"symbol": canonical}
            )
        orders: list[ExchangeOrder] = []
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            side = OrderSide.SELL if str(entry.get("side", "")).lower() == "sell" else OrderSide.BUY
            rate = to_decimal(entry.get("rate"))
            amount = to_decimal(entry.get("amount"), Decimal("0")) or Decimal("0")
            orders.append(
                ExchangeOrder(
                    exchange_order_id=str(entry.get("id") or ""),
                    symbol=canonical,
                    side=side,
                    order_type=OrderType.LIMIT if rate and rate > 0 else OrderType.MARKET,
                    status=OrderStatus.OPEN,
                    requested_quote_amount=amount if side is OrderSide.BUY else None,
                    requested_base_qty=amount if side is OrderSide.SELL else None,
                    filled_base_qty=Decimal("0"),
                    filled_quote_amount=Decimal("0"),
                    fee=to_decimal(entry.get("fee"), Decimal("0")) or Decimal("0"),
                    client_order_id=str(entry.get("client_id") or "") or None,
                    avg_fill_price=rate,
                    raw=entry,
                )
            )
        return orders
