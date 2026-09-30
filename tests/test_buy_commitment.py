"""One authoritative buy commitment: PAPER validation and execution agree, and a
commitment can never debit more than itself."""

from __future__ import annotations

import random
from decimal import Decimal

import pytest
from sqlalchemy import select, update

from app.core.enums import OrderStatus, TradingMode
from app.db.models import PaperBalance
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel, max_buy_commitment, max_buy_debit, q_money
from tests.test_paper_execution import StubMarketData, book, buy_request
from tests.test_pre_trade_check import approval, env, proposal  # noqa: F401 - fixture

D = Decimal
FEE = D("0.0025")


def test_paper_debit_is_the_commitment_itself():
    assert max_buy_debit(D("5000"), FEE, TradingMode.PAPER) == D("5000")
    assert max_buy_commitment(D("5000"), FEE, TradingMode.PAPER) == D("5000")


def test_live_keeps_the_conservative_fee_on_top_check():
    assert max_buy_debit(D("5000"), FEE, TradingMode.LIVE) == D("5012.5000")
    assert max_buy_commitment(D("5012.5"), FEE, TradingMode.LIVE) == D("5000")


def test_split_buy_budget_sums_exactly_to_the_budget():
    for budget in ("5000", "4999.99", "10.01", "123.45", "0.01"):
        fee, spendable = FeeModel(FEE, D("0")).split_buy_budget(D(budget))
        assert fee + spendable == D(budget)


async def test_5000_commitment_debits_exactly_5000(db, session_factory):
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    db.commit()
    executor = PaperOrderExecutionService(
        StubMarketData(book(bids=[("99", "1000")], asks=[("100", "1000")])), FeeModel(FEE, D("0.001"))
    )
    result = await executor.execute(buy_request("5000"))
    assert result.status is OrderStatus.FILLED
    assert result.fee == D("12.50") and result.filled_quote_amount == D("4987.50")
    assert (await executor.balances())["THB"] == D("45000.00")


async def test_5000_commitment_never_debits_more_than_5000_on_any_book(db, session_factory):
    """Randomised books: awkward prices, many levels, thin depth (partial fills)."""
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    db.commit()
    rng = random.Random(20260929)
    for _ in range(200):
        base = D(rng.randint(1, 10_000_000)) / D(10 ** rng.randint(0, 8))
        asks = [(str(base * (1 + D(i) / 997)), str(D(rng.randint(1, 10**6)) / D(10 ** rng.randint(0, 6))))
                for i in range(rng.randint(1, 8))]
        executor = PaperOrderExecutionService(
            StubMarketData(book(bids=[(str(base * D("0.99")), "1")], asks=asks)),
            FeeModel(D(rng.choice(["0", "0.001", "0.0025", "0.005"])), D("0.001")),
        )
        db.execute(update(PaperBalance).where(PaperBalance.currency == "THB").values(available=D("50000")))
        db.commit()
        result = await executor.execute(buy_request("5000", price=str(base)))
        # SQLite stores Numeric as float in tests; compare at satang precision.
        debit = q_money(D("50000") - (await executor.balances())["THB"])
        assert debit <= D("5000"), (asks, result)
        if result.status in (OrderStatus.FILLED, OrderStatus.PARTIAL_FILL):
            assert result.filled_quote_amount + result.fee - D("0.01") <= debit


async def test_sub_satang_budget_that_would_overdraw_is_refused(db, session_factory):
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    db.commit()
    executor = PaperOrderExecutionService(
        StubMarketData(book(bids=[("99", "1000")], asks=[("100", "1000")])), FeeModel(FEE, D("0"))
    )
    # fee 12.50 + spendable 4987.505 would round to a 5000.01 debit.
    result = await executor.execute(buy_request("5000.005"))
    assert result.status is OrderStatus.REJECTED
    assert (await executor.balances())["THB"] == D("50000")


@pytest.mark.usefixtures("session_factory")
async def test_wallet_of_exactly_the_commitment_passes_pre_trade_and_never_goes_negative(env, settings, db):  # noqa: F811
    """Previously rejected (5,000 x 1.0025 = 5,012.50 required); execution never needed it."""
    manager, _ = env
    db.execute(select(PaperBalance)).scalars().one().available = D("5000")
    db.commit()
    outcome = await manager.open_position(proposal(), approval("5000"), settings)
    assert outcome.status in (OrderStatus.FILLED, OrderStatus.PARTIAL_FILL), outcome.message
    db.expire_all()
    remaining = db.execute(select(PaperBalance).where(PaperBalance.currency == "THB")).scalars().one().available
    assert D("0") <= remaining < D("5000")


async def test_wallet_below_the_commitment_is_still_refused(env, settings, db):  # noqa: F811
    manager, _ = env
    db.execute(select(PaperBalance)).scalars().one().available = D("4999.99")
    db.commit()
    outcome = await manager.open_position(proposal(), approval("5000"), settings)
    assert outcome.status is OrderStatus.FAILED
    assert outcome.error_code == "INSUFFICIENT_BALANCE"
