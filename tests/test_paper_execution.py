"""Paper execution: realistic fills, fees, partial fills and balance safety."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.core.enums import OrderSide, OrderStatus, OrderType
from app.core.errors import InsufficientBalanceError
from app.db.models import PaperBalance
from app.exchanges.base import OrderBook, OrderBookLevel
from app.services.execution.base import ExecutionRequest
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel


class StubMarketData:
    """Serves a fixed order book so fills are deterministic."""

    def __init__(self, book: OrderBook | None = None, fail: bool = False) -> None:
        self._book = book
        self._fail = fail

    async def get_orderbook(self, symbol: str, limit: int = 30) -> OrderBook:
        if self._fail:
            raise RuntimeError("order book unavailable")
        assert self._book is not None
        return self._book


def book(bids: list[tuple[str, str]], asks: list[tuple[str, str]], symbol: str = "ETH_THB") -> OrderBook:
    return OrderBook(
        symbol=symbol,
        bids=[OrderBookLevel(price=Decimal(p), size=Decimal(s)) for p, s in bids],
        asks=[OrderBookLevel(price=Decimal(p), size=Decimal(s)) for p, s in asks],
        fetched_at=datetime.now(UTC),
    )


def buy_request(amount: str, price: str = "100") -> ExecutionRequest:
    return ExecutionRequest(
        symbol="ETH_THB", side=OrderSide.BUY, order_type=OrderType.MARKET,
        client_order_id="test-buy", reference_price=Decimal(price),
        quote_amount=Decimal(amount),
    )


def sell_request(qty: str, price: str = "100") -> ExecutionRequest:
    return ExecutionRequest(
        symbol="ETH_THB", side=OrderSide.SELL, order_type=OrderType.MARKET,
        client_order_id="test-sell", reference_price=Decimal(price),
        base_qty=Decimal(qty),
    )


@pytest.fixture
def wallet(db, session_factory):
    PaperOrderExecutionService.ensure_wallet(db, Decimal("50000"))
    db.commit()
    return db


async def test_buy_fills_and_debits_wallet(wallet, session_factory):
    # Deep book. Only 50% of each level is takeable, so 1,000 units at 100
    # gives 50,000 THB of capacity — comfortably more than a 10,000 THB order.
    market = StubMarketData(book(bids=[("99", "1000")], asks=[("100", "1000")]))
    executor = PaperOrderExecutionService(market, FeeModel(Decimal("0.0025"), Decimal("0.001")))

    result = await executor.execute(buy_request("10000"))

    assert result.status is OrderStatus.FILLED
    assert result.filled_base_qty > 0
    # Fee is charged on the quote side, so less than the full 10,000 buys crypto.
    assert result.fee == Decimal("25.00")
    assert result.filled_quote_amount == Decimal("9975.00")
    assert result.avg_fill_price == Decimal("100")

    balances = await executor.balances()
    assert balances["THB"] == Decimal("40000.00")
    assert balances["ETH"] == result.filled_base_qty


async def test_buy_walks_the_book_and_pays_a_worse_average(wallet, session_factory):
    """A large order must not fill entirely at the best ask."""
    market = StubMarketData(
        book(
            bids=[("99", "10")],
            asks=[("100", "20"), ("101", "20"), ("102", "20"), ("103", "100")],
        )
    )
    executor = PaperOrderExecutionService(market, FeeModel(Decimal("0"), Decimal("0.001")))
    result = await executor.execute(buy_request("5000"))

    assert result.avg_fill_price is not None
    assert result.avg_fill_price > Decimal("100")   # paid up through the book
    assert len(result.fills) > 1                    # consumed multiple levels
    assert result.slippage_cost > 0


async def test_thin_book_produces_a_partial_fill(wallet, session_factory):
    """Requested 15,000 THB against a book that can only absorb part of it."""
    market = StubMarketData(book(bids=[("99", "1")], asks=[("100", "20")]))
    executor = PaperOrderExecutionService(market, FeeModel(Decimal("0.0025"), Decimal("0")))

    result = await executor.execute(buy_request("15000"))

    assert result.status is OrderStatus.PARTIAL_FILL
    assert result.is_partial is True
    # Only 50% of the 20 units on the level is takeable => 10 units at 100.
    assert result.filled_quote_amount == Decimal("1000.00")
    assert result.filled_base_qty == Decimal("10.00000000")
    # Fee is charged only on what actually filled.
    assert result.fee < Decimal("37.50")


async def test_position_uses_filled_not_requested_quantity(wallet, session_factory):
    market = StubMarketData(book(bids=[("99", "1")], asks=[("100", "4")]))
    executor = PaperOrderExecutionService(market, FeeModel(Decimal("0"), Decimal("0")))
    result = await executor.execute(buy_request("10000"))
    assert result.filled_base_qty == Decimal("2.00000000")  # 50% of 4 units
    assert result.filled_quote_amount == Decimal("200.00")


async def test_buy_rejected_when_wallet_is_short(db, session_factory):
    PaperOrderExecutionService.reset_wallet(db, Decimal("100"))
    db.commit()
    market = StubMarketData(book(bids=[("99", "1000")], asks=[("100", "1000")]))
    executor = PaperOrderExecutionService(market, FeeModel())
    with pytest.raises(InsufficientBalanceError):
        await executor.execute(buy_request("10000"))


async def test_sell_credits_wallet_net_of_fee(wallet, session_factory):
    market = StubMarketData(book(bids=[("100", "1000")], asks=[("100", "1000")]))
    executor = PaperOrderExecutionService(market, FeeModel(Decimal("0.0025"), Decimal("0")))
    await executor.execute(buy_request("10000"))
    balances = await executor.balances()
    held = balances["ETH"]

    result = await executor.execute(sell_request(str(held)))
    assert result.status is OrderStatus.FILLED
    assert result.filled_base_qty == held
    after = await executor.balances()
    assert after["ETH"] == Decimal("0")
    assert after["THB"] > Decimal("40000")


async def test_cannot_sell_more_than_the_wallet_holds(wallet, session_factory):
    """The paper wallet enforces the same rule as the risk manager."""
    market = StubMarketData(book(bids=[("100", "1000")], asks=[("101", "1000")]))
    executor = PaperOrderExecutionService(market, FeeModel())
    with pytest.raises(InsufficientBalanceError):
        await executor.execute(sell_request("5"))  # holds none


async def test_falls_back_to_a_synthetic_book_when_depth_is_unavailable(wallet, session_factory):
    """A missing order book must still cost a spread, not fill perfectly."""
    executor = PaperOrderExecutionService(
        StubMarketData(fail=True), FeeModel(Decimal("0"), Decimal("0.002"))
    )
    result = await executor.execute(buy_request("5000", price="100"))
    assert result.any_fill
    assert result.avg_fill_price is not None
    assert result.avg_fill_price > Decimal("100")


async def test_wallet_is_not_overwritten_on_second_ensure(db, session_factory):
    PaperOrderExecutionService.ensure_wallet(db, Decimal("50000"))
    db.commit()
    row = db.query(PaperBalance).filter(PaperBalance.currency == "THB").one()
    row.available = Decimal("123")
    db.commit()

    PaperOrderExecutionService.ensure_wallet(db, Decimal("50000"))
    db.commit()
    row = db.query(PaperBalance).filter(PaperBalance.currency == "THB").one()
    assert row.available == Decimal("123")


async def test_reset_wallet_replaces_balance(db, session_factory):
    PaperOrderExecutionService.ensure_wallet(db, Decimal("50000"))
    db.commit()
    PaperOrderExecutionService.reset_wallet(db, Decimal("777"))
    db.commit()
    rows = db.query(PaperBalance).all()
    assert len(rows) == 1
    assert rows[0].available == Decimal("777")


async def test_zero_amount_is_rejected(wallet, session_factory):
    market = StubMarketData(book(bids=[("99", "10")], asks=[("100", "10")]))
    executor = PaperOrderExecutionService(market, FeeModel())
    result = await executor.execute(buy_request("0"))
    assert result.status is OrderStatus.REJECTED
