"""Pre-trade re-validation: an approval is not permission once conditions change."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import (
    BotState,
    OrderErrorCode,
    OrderSide,
    OrderStatus,
    SignalDecision,
    TradingMode,
)
from app.db.models import Market, Order, PaperBalance, Position, Signal
from app.services import bot_state, equity, pnl
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel
from app.services.order_manager import OrderManager
from app.services.risk_manager import RiskDecision, TradeProposal
from app.services.strategy.base import StrategySignal
from tests.engine_fakes import FakeMarketData
from tests.test_exchange_precision import PEPE_RAW
from tests.test_order_manager import StubMarketData

D = Decimal


@pytest.fixture
def env(db, session_factory, fake_cache):
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = BotState.RUNNING.value, False
    for sid in (1, 2):
        db.add(Signal(id=sid, symbol="ETH_THB", strategy="s", mode="paper", score=90,
                      decision="BUY_CANDIDATE", reasons=[], risks=[], components={}, indicators={}))
    db.commit()
    quotes = FakeMarketData()
    quotes.set_price("ETH_THB", "100")
    quotes.set_price("PEPE_THB", "100")
    executor = PaperOrderExecutionService(StubMarketData(), FeeModel(D("0.0025"), D("0")))
    return OrderManager(executor, TradingMode.PAPER, quote_source=quotes), quotes


def proposal(signal_id: int = 1, symbol: str = "ETH_THB", decided_at: datetime | None = None) -> TradeProposal:
    kwargs = {}
    if decided_at is not None:
        kwargs["decided_at"] = decided_at
    return TradeProposal(
        symbol=symbol, side=OrderSide.BUY, mode=TradingMode.PAPER, strategy="s",
        reference_price=D("100"), proposed_quote_amount=D("10000"), stop_price=D("98"),
        take_profit_price=D("104"),
        signal=StrategySignal(symbol=symbol, strategy="s", score=90, decision=SignalDecision.BUY_CANDIDATE),
        signal_id=signal_id, **kwargs,
    )


def approval(amount: str = "10000", budget: str | None = None) -> RiskDecision:
    return RiskDecision(approved=True, approved_quote_amount=D(amount), stop_price=D("98"),
                        take_profit_price=D("104"), risk_budget_thb=D(budget) if budget else None)


async def refused(manager, settings, db, code: OrderErrorCode, **kw) -> Order:
    outcome = await manager.open_position(kw.pop("proposal", proposal()), kw.pop("decision", approval()), settings)
    assert outcome.status is OrderStatus.FAILED, outcome.message
    assert outcome.error_code == code.value, outcome.message
    db.expire_all()
    order = db.get(Order, outcome.order_id)
    assert order.status == "failed" and order.error_code == code.value
    assert db.execute(select(Position)).scalars().first() is None
    # Nothing was sent: the paper wallet is untouched.
    assert db.execute(select(PaperBalance)).scalars().one().available == D("50000")
    return order


async def test_happy_path_sends_the_rounded_amount(env, settings, db):
    manager, _ = env
    outcome = await manager.open_position(proposal(), approval("10000.009"), settings)
    assert outcome.status is OrderStatus.FILLED
    db.expire_all()
    assert db.get(Order, outcome.order_id).requested_quote_amount == D("10000.00")


async def test_emergency_stop_after_approval_blocks_the_order(env, settings, db):
    manager, _ = env
    bot_state.engage_emergency_stop(db, actor="op")
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_bot_paused_after_approval_blocks_the_order(env, settings, db):
    manager, _ = env
    bot_state.pause(db, actor="op")
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_reconciliation_required_blocks_the_order(env, settings, db):
    manager, _ = env
    bot_state.get_state(db).reconciliation_required = True
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_daily_loss_hit_after_approval_blocks_the_order(env, settings, db):
    manager, _ = env
    daily = pnl.get_or_create_daily(db, TradingMode.PAPER)
    daily.realized_net_pnl, daily.daily_loss_limit_hit = D("-600"), True
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_drawdown_pause_after_approval_blocks_the_order(env, settings, db):
    manager, _ = env
    equity.ensure_state(db, TradingMode.PAPER, settings).drawdown_pause_latched = True
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_price_drift_blocks_the_order(env, settings, db):
    manager, quotes = env
    quotes.set_price("ETH_THB", "100.8")  # 0.8% > 0.5% limit
    await refused(manager, settings, db, OrderErrorCode.PRICE_DRIFT)


async def test_price_below_stop_blocks_the_order(env, settings, db):
    manager, quotes = env
    settings.entry_gates.max_price_drift_pct = D("5")
    quotes.set_price("ETH_THB", "97.9")
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)


async def test_stale_quote_blocks_the_order(env, settings, db):
    manager, quotes = env

    class StaleQuotes:
        def get_cached_ticker(self, symbol):  # noqa: ANN001
            return dataclasses.replace(
                quotes.get_cached_ticker(symbol), fetched_at=datetime.now(UTC) - timedelta(minutes=5)
            )

    manager._quotes = StaleQuotes()
    await refused(manager, settings, db, OrderErrorCode.QUOTE_STALE)


async def test_no_quote_source_fails_closed(env, settings, db):
    manager, _ = env
    manager._quotes = None
    await refused(manager, settings, db, OrderErrorCode.QUOTE_STALE)


async def test_expired_approval_blocks_the_order(env, settings, db):
    manager, _ = env
    old = datetime.now(UTC) - timedelta(seconds=120)
    await refused(manager, settings, db, OrderErrorCode.DECISION_EXPIRED, proposal=proposal(decided_at=old))


async def test_insufficient_wallet_blocks_the_order(env, settings, db):
    manager, _ = env
    db.execute(select(PaperBalance)).scalars().one().available = D("5000")
    db.commit()
    outcome = await manager.open_position(proposal(), approval(), settings)
    assert outcome.error_code == OrderErrorCode.INSUFFICIENT_BALANCE.value


async def test_below_exchange_minimum_after_rounding_blocks_the_order(env, settings, db):
    manager, _ = env
    db.add(Market(symbol="PEPE_THB", base_asset="PEPE", quote_asset="THB", status="active", raw=PEPE_RAW))
    db.add(Signal(id=9, symbol="PEPE_THB", strategy="s", mode="paper", score=90, decision="BUY_CANDIDATE",
                  reasons=[], risks=[], components={}, indicators={}))
    db.commit()
    await refused(manager, settings, db, OrderErrorCode.PRECISION_INVALID,
                  proposal=proposal(signal_id=9, symbol="PEPE_THB"), decision=approval("150"))


async def test_expected_loss_at_current_price_must_fit_budget(env, settings, db):
    manager, quotes = env
    from app.core.enums import PolicyMode

    adaptive = proposal()
    adaptive.policy_mode = PolicyMode.AUTO
    quotes.set_price("ETH_THB", "100.4")  # within drift limit, but raises the loss
    # 10,000 THB with a stop at 98 from 100.4 risks ~2.9% incl. costs ≈ 290 THB > 250 budget
    await refused(manager, settings, db, OrderErrorCode.PRICE_DRIFT, proposal=adaptive,
                  decision=approval(budget="250"))


async def test_repeated_scans_cannot_open_a_second_position(env, settings, db):
    manager, _ = env
    first = await manager.open_position(proposal(1), approval(), settings)
    assert first.status is OrderStatus.FILLED
    second = await manager.open_position(proposal(2), approval(), settings)
    assert second.status is OrderStatus.FAILED
    assert second.error_code == OrderErrorCode.DUPLICATE.value
    db.expire_all()
    assert len(db.execute(select(Position)).scalars().all()) == 1


async def test_mode_mismatch_blocks_the_order(env, settings, db):
    manager, _ = env
    manager._mode = TradingMode.LIVE  # paper executor under a live manager
    await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)
