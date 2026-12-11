"""Paper execution.

A paper fill that assumes the full size trades instantly at the last price is
worse than useless: it produces a backtest-flattering equity curve that live
trading cannot reproduce. This executor therefore walks the real order book:

* fills level by level, so large orders pay a worse average price;
* takes only a fraction of each level's resting size, simulating competition;
* leaves the remainder unfilled — producing genuine partial fills;
* charges the configured fee, deducted from the quote side;
* records the difference from the reference price as slippage cost.

The virtual wallet lives in PostgreSQL (``paper_balances``) so it survives
restarts and is transactional with the orders it funds.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import OrderSide, OrderStatus, TradingMode
from app.core.errors import InsufficientBalanceError
from app.core.logging import get_logger
from app.db.session import run_db
from app.exchanges.base import ExchangeFill, OrderBook
from app.exchanges.bitkub import symbols as sym
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.fees import ZERO, FeeModel, max_buy_debit, q_down, q_money

logger = get_logger(__name__)

# Fraction of each visible book level we assume we can take. Below 1.0 so that
# a large order is forced to walk deeper into the book, as it would live.
LEVEL_PARTICIPATION = Decimal("0.5")
# Depth used when no order book is available at all.
FALLBACK_LEVELS = 10


class PaperOrderExecutionService(OrderExecutionService):
    mode = TradingMode.PAPER

    def __init__(self, market_data, fee_model: FeeModel | None = None) -> None:  # noqa: ANN001
        self._market_data = market_data
        self._fee_model = fee_model or FeeModel()

    def with_fee_model(self, fee_model: FeeModel) -> PaperOrderExecutionService:
        """Return a view using current runtime fee settings."""
        return PaperOrderExecutionService(self._market_data, fee_model)

    # -- balances ------------------------------------------------------------

    @staticmethod
    def _get_balance_row(session: Session, currency: str):  # noqa: ANN205
        from app.db.models import PaperBalance

        row = session.execute(
            select(PaperBalance).where(PaperBalance.currency == currency)
        ).scalars().first()
        if row is None:
            row = PaperBalance(currency=currency, available=ZERO, reserved=ZERO)
            session.add(row)
            session.flush()
        return row

    @staticmethod
    def ensure_wallet(session: Session, initial_thb: Decimal, quote_asset: str = "THB") -> None:
        """Create the virtual wallet on first boot. Never overwrites an existing balance."""
        from app.db.models import PaperBalance

        exists = session.execute(select(PaperBalance).limit(1)).scalars().first()
        if exists is None:
            session.add(PaperBalance(currency=quote_asset, available=initial_thb, reserved=ZERO))
            logger.info("paper.wallet_created", extra={"initial_balance": str(initial_thb)})

    @staticmethod
    def reset_wallet(session: Session, initial_thb: Decimal, quote_asset: str = "THB") -> None:
        """Deliberate reset. Callers must audit it; this only touches balances."""
        from app.db.models import PaperBalance

        for row in session.execute(select(PaperBalance)).scalars().all():
            session.delete(row)
        session.flush()
        session.add(PaperBalance(currency=quote_asset, available=initial_thb, reserved=ZERO))

    async def available_quote_balance(self, quote_asset: str = "THB") -> Decimal | None:
        def _read(session: Session) -> Decimal:
            return self._get_balance_row(session, quote_asset).available

        return await run_db(_read)

    async def balances(self) -> dict[str, Decimal]:
        from app.db.models import PaperBalance

        def _read(session: Session) -> dict[str, Decimal]:
            rows = session.execute(select(PaperBalance)).scalars().all()
            return {r.currency: r.available for r in rows}

        return await run_db(_read)

    # -- book simulation -----------------------------------------------------

    def _synthetic_book(self, request: ExecutionRequest) -> OrderBook:
        """Build a plausible book around the reference price when depth is
        unavailable, so execution still pays a spread instead of filling perfectly."""
        price = request.reference_price
        step = price * self._fee_model.slippage_rate / Decimal(FALLBACK_LEVELS)
        size = (
            (request.quote_amount / price if request.quote_amount else request.base_qty or Decimal("1"))
            / Decimal(FALLBACK_LEVELS)
        ) * Decimal("2")
        from app.exchanges.base import OrderBookLevel

        asks = [OrderBookLevel(price=price + step * Decimal(i + 1), size=size) for i in range(FALLBACK_LEVELS)]
        bids = [OrderBookLevel(price=price - step * Decimal(i + 1), size=size) for i in range(FALLBACK_LEVELS)]
        return OrderBook(symbol=request.symbol, bids=bids, asks=asks, fetched_at=datetime.now(UTC))

    def _walk_buy(
        self, book: OrderBook, quote_budget: Decimal
    ) -> tuple[Decimal, Decimal, list[tuple[Decimal, Decimal]]]:
        """Spend up to ``quote_budget`` walking the ask side.

        Returns ``(base_filled, quote_spent, [(price, qty), ...])``.
        """
        remaining = quote_budget
        base_filled = ZERO
        quote_spent = ZERO
        legs: list[tuple[Decimal, Decimal]] = []
        for level in book.asks:
            if remaining <= 0:
                break
            takeable_base = level.size * LEVEL_PARTICIPATION
            cost_for_level = takeable_base * level.price
            if cost_for_level <= remaining:
                base_filled += takeable_base
                quote_spent += cost_for_level
                remaining -= cost_for_level
                legs.append((level.price, takeable_base))
            else:
                qty = remaining / level.price
                base_filled += qty
                quote_spent += remaining
                legs.append((level.price, qty))
                remaining = ZERO
        return base_filled, quote_spent, legs

    def _walk_sell(
        self, book: OrderBook, base_qty: Decimal
    ) -> tuple[Decimal, Decimal, list[tuple[Decimal, Decimal]]]:
        """Sell up to ``base_qty`` walking the bid side."""
        remaining = base_qty
        base_filled = ZERO
        quote_received = ZERO
        legs: list[tuple[Decimal, Decimal]] = []
        for level in book.bids:
            if remaining <= 0:
                break
            takeable = min(remaining, level.size * LEVEL_PARTICIPATION)
            base_filled += takeable
            quote_received += takeable * level.price
            remaining -= takeable
            legs.append((level.price, takeable))
        return base_filled, quote_received, legs

    # -- execution -----------------------------------------------------------

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        canonical = sym.normalize(request.symbol)
        base_asset, quote_asset = sym.split(canonical)

        try:
            book = await self._market_data.get_orderbook(canonical, limit=30)
            if not book.asks or not book.bids:
                book = self._synthetic_book(request)
        except Exception as exc:  # noqa: BLE001 - degrade to a synthetic book
            logger.warning(
                "paper.orderbook_unavailable",
                extra={"symbol": canonical, "error_type": type(exc).__name__},
            )
            book = self._synthetic_book(request)

        if request.side is OrderSide.BUY:
            return await self._execute_buy(request, book, canonical, base_asset, quote_asset)
        return await self._execute_sell(request, book, canonical, base_asset, quote_asset)

    async def _execute_buy(
        self,
        request: ExecutionRequest,
        book: OrderBook,
        symbol: str,
        base_asset: str,
        quote_asset: str,
    ) -> ExecutionResult:
        budget = request.quote_amount or ZERO
        if budget <= 0:
            return ExecutionResult(status=OrderStatus.REJECTED, error="Buy budget must be positive.")

        # The fee is taken from the quote side first, so only the remainder buys.
        fee, spendable = self._fee_model.split_buy_budget(budget)
        base_filled, quote_spent, legs = self._walk_buy(book, spendable)
        base_filled = q_down(base_filled)

        if base_filled <= 0:
            return ExecutionResult(
                status=OrderStatus.REJECTED,
                error="The simulated order book had no liquidity to fill against.",
            )

        # Fee is charged only on the portion that actually filled.
        fill_ratio = quote_spent / spendable if spendable > 0 else ZERO
        actual_fee = q_money(fee * fill_ratio)
        total_debit = q_money(quote_spent + actual_fee)
        avg_price = quote_spent / base_filled
        max_debit = max_buy_debit(budget, self._fee_model.fee_rate, TradingMode.PAPER)
        if total_debit > max_debit:
            # Only reachable with a budget finer than satang; never overdraw the commitment.
            return ExecutionResult(
                status=OrderStatus.REJECTED,
                error=f"Simulated debit {total_debit} {quote_asset} exceeds the {max_debit} commitment.",
            )

        def _settle(session: Session) -> tuple[bool, Decimal]:
            quote_row = self._get_balance_row(session, quote_asset)
            if quote_row.available < total_debit:
                return False, quote_row.available
            quote_row.available = quote_row.available - total_debit
            base_row = self._get_balance_row(session, base_asset)
            base_row.available = base_row.available + base_filled
            return True, quote_row.available

        ok, available = await run_db(_settle)
        if not ok:
            raise InsufficientBalanceError(
                f"Paper wallet has {available:,.2f} {quote_asset}, needs {total_debit:,.2f}.",
                details={"symbol": symbol, "required": str(total_debit)},
            )

        status = (
            OrderStatus.FILLED
            if quote_spent >= spendable * Decimal("0.999")
            else OrderStatus.PARTIAL_FILL
        )
        slippage = self._fee_model.slippage_cost(request.reference_price, avg_price, base_filled)
        logger.info(
            "paper.buy_executed",
            extra={
                "symbol": symbol, "status": status.value, "requested_thb": str(budget),
                "filled_thb": str(q_money(quote_spent)), "base_qty": str(base_filled),
                "avg_price": str(avg_price), "fee": str(actual_fee), "levels": len(legs),
            },
        )
        return ExecutionResult(
            status=status,
            filled_base_qty=base_filled,
            filled_quote_amount=q_money(quote_spent),
            fee=actual_fee,
            slippage_cost=slippage,
            avg_fill_price=avg_price,
            exchange_order_id=f"paper-{uuid.uuid4().hex[:16]}",
            fills=self._to_fills(request.client_order_id, legs, OrderSide.BUY, actual_fee),
            raw={"simulated": True, "levels_consumed": len(legs), "requested_quote": str(budget)},
        )

    async def _execute_sell(
        self,
        request: ExecutionRequest,
        book: OrderBook,
        symbol: str,
        base_asset: str,
        quote_asset: str,
    ) -> ExecutionResult:
        qty = request.base_qty or ZERO
        if qty <= 0:
            return ExecutionResult(status=OrderStatus.REJECTED, error="Sell quantity must be positive.")

        base_filled, quote_received, legs = self._walk_sell(book, qty)
        base_filled = q_down(base_filled)
        if base_filled <= 0:
            return ExecutionResult(
                status=OrderStatus.REJECTED,
                error="The simulated order book had no bids to fill against.",
            )

        fee = self._fee_model.exit_fee(quote_received)
        credit = q_money(quote_received - fee)
        avg_price = quote_received / base_filled

        def _settle(session: Session) -> bool:
            base_row = self._get_balance_row(session, base_asset)
            # Never sell more than the virtual wallet holds.
            if base_row.available < base_filled:
                return False
            base_row.available = base_row.available - base_filled
            quote_row = self._get_balance_row(session, quote_asset)
            quote_row.available = quote_row.available + credit
            return True

        ok = await run_db(_settle)
        if not ok:
            raise InsufficientBalanceError(
                f"Paper wallet does not hold {base_filled} {base_asset} to sell.",
                details={"symbol": symbol, "requested": str(base_filled)},
            )

        status = OrderStatus.FILLED if base_filled >= q_down(qty) else OrderStatus.PARTIAL_FILL
        slippage = self._fee_model.slippage_cost(request.reference_price, avg_price, base_filled)
        logger.info(
            "paper.sell_executed",
            extra={
                "symbol": symbol, "status": status.value, "requested_qty": str(qty),
                "filled_qty": str(base_filled), "avg_price": str(avg_price),
                "proceeds": str(credit), "fee": str(fee),
            },
        )
        return ExecutionResult(
            status=status,
            filled_base_qty=base_filled,
            filled_quote_amount=q_money(quote_received),
            fee=fee,
            slippage_cost=slippage,
            avg_fill_price=avg_price,
            exchange_order_id=f"paper-{uuid.uuid4().hex[:16]}",
            fills=self._to_fills(request.client_order_id, legs, OrderSide.SELL, fee),
            raw={"simulated": True, "levels_consumed": len(legs), "requested_base": str(qty)},
        )

    @staticmethod
    def _to_fills(
        client_order_id: str, legs: list[tuple[Decimal, Decimal]], side: OrderSide, total_fee: Decimal
    ) -> list[ExchangeFill]:
        total_base = sum((qty for _, qty in legs), ZERO)
        now = datetime.now(UTC)
        fills: list[ExchangeFill] = []
        for index, (price, qty) in enumerate(legs):
            share = (qty / total_base) if total_base > 0 else ZERO
            fills.append(
                ExchangeFill(
                    fill_id=f"{client_order_id}-{index}",
                    price=price,
                    base_qty=q_down(qty),
                    quote_amount=q_money(price * qty),
                    fee=q_money(total_fee * share),
                    is_maker=False,
                    filled_at=now,
                )
            )
        return fills

    # -- lifecycle -----------------------------------------------------------

    async def cancel(self, symbol: str, exchange_order_id: str, side: OrderSide) -> bool:
        # Simulated market orders complete synchronously; nothing rests on a book.
        return True

    async def fetch_order(
        self, symbol: str, exchange_order_id: str, side: OrderSide
    ) -> ExecutionResult:
        return ExecutionResult(
            status=OrderStatus.FILLED,
            exchange_order_id=exchange_order_id,
            raw={"simulated": True, "note": "Paper orders are settled at execution time."},
        )
