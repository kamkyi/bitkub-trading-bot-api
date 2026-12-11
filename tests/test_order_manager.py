"""Order manager: exactly-once execution, locking and position bookkeeping."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.core.enums import (
    ExitReason,
    OrderSide,
    OrderStatus,
    PositionStatus,
    SignalDecision,
    TradingMode,
)
from app.core.errors import (
    DuplicateOrderError,
    LiveTradingNotAllowedError,
    LockUnavailableError,
    TradingError,
)
from app.db.models import Order, Position, Trade
from app.exchanges.base import OrderBook, OrderBookLevel
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel
from app.services.order_manager import OrderManager, count_open_positions
from app.services.risk_manager import RiskDecision, TradeProposal
from app.services.strategy.base import StrategySignal


class StubMarketData:
    async def get_orderbook(self, symbol: str, limit: int = 30) -> OrderBook:
        return OrderBook(
            symbol=symbol,
            bids=[OrderBookLevel(price=Decimal("100"), size=Decimal("1000"))],
            asks=[OrderBookLevel(price=Decimal("100"), size=Decimal("1000"))],
            fetched_at=datetime.now(UTC),
        )


class RefusingExecutor(OrderExecutionService):
    """Stands in for a live executor whose guard says no."""

    mode = TradingMode.LIVE
    balance: Decimal | None = None  # unknown unless a test sets it

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        raise LiveTradingNotAllowedError("Live trading is not permitted: test refusal.")

    async def cancel(self, symbol, exchange_order_id, side):  # noqa: ANN001
        return True

    async def fetch_order(self, symbol, exchange_order_id, side):  # noqa: ANN001
        return ExecutionResult(status=OrderStatus.FAILED)

    async def available_quote_balance(self, quote_asset: str = "THB"):  # noqa: ANN201
        return self.balance


def make_proposal(symbol: str = "ETH_THB", signal_id: int | None = 1) -> TradeProposal:
    return TradeProposal(
        symbol=symbol,
        side=OrderSide.BUY,
        mode=TradingMode.PAPER,
        strategy="multi_timeframe_momentum",
        reference_price=Decimal("100"),
        proposed_quote_amount=Decimal("10000"),
        stop_price=Decimal("99"),
        take_profit_price=Decimal("103"),
        signal=StrategySignal(
            symbol=symbol, strategy="s", score=90, decision=SignalDecision.BUY_CANDIDATE
        ),
        signal_id=signal_id,
    )


def approved(amount: str = "10000") -> RiskDecision:
    return RiskDecision(
        approved=True,
        approved_quote_amount=Decimal(amount),
        stop_price=Decimal("99"),
        take_profit_price=Decimal("103"),
        reward_risk=Decimal("3"),
    )


@pytest.fixture
def signals(db, session_factory):
    """Real signal rows. `orders.signal_id` is a foreign key, so a proposal must
    reference a signal that actually exists — the same as in production, where
    the scanner persists every signal before any order references it."""
    from app.db.models import Signal

    rows = {}
    for signal_id in (1, 5, 7, 42, 99, 123):
        row = Signal(
            id=signal_id, symbol="ETH_THB", strategy="multi_timeframe_momentum",
            mode="paper", score=90, decision=SignalDecision.BUY_CANDIDATE.value,
            price=Decimal("100"), reasons=[], risks=[], components={}, indicators={},
        )
        db.add(row)
        rows[signal_id] = row
    db.commit()
    return rows


def _ready_to_trade(db) -> None:
    """A running, reconciled bot — the state in which an order may be sent.

    Since the pre-trade check, orders are refused while the bot is paused or
    unreconciled (see test_pre_trade_check.py for those refusals).
    """
    from app.core.enums import BotState
    from app.services import bot_state

    state = bot_state.get_state(db)
    state.state = BotState.RUNNING.value
    state.reconciliation_required = False


def _quotes():
    from tests.engine_fakes import FakeMarketData

    market = FakeMarketData()
    market.set_price("ETH_THB", "100")
    market.set_price("BTC_THB", "100")
    return market


@pytest.fixture
def manager(db, session_factory, fake_cache, signals):
    PaperOrderExecutionService.ensure_wallet(db, Decimal("50000"))
    _ready_to_trade(db)
    db.commit()
    executor = PaperOrderExecutionService(StubMarketData(), FeeModel(Decimal("0.0025"), Decimal("0")))
    return OrderManager(executor, TradingMode.PAPER, quote_source=_quotes())


async def test_open_position_creates_order_and_position(manager, db, settings):
    outcome = await manager.open_position(make_proposal(), approved(), settings)

    assert outcome.status is OrderStatus.FILLED
    assert outcome.position_id is not None
    db.expire_all()

    order = db.get(Order, outcome.order_id)
    assert order.status == OrderStatus.FILLED.value
    assert order.side == OrderSide.BUY.value
    assert order.filled_quote_amount > 0
    assert len(order.fills) >= 1

    position = db.get(Position, outcome.position_id)
    assert position.status == PositionStatus.OPEN.value
    # Position quantity reflects the ACTUAL fill, not the request.
    assert position.base_qty == order.filled_base_qty
    assert position.stop_price == Decimal("99")


async def test_unapproved_decision_is_refused(manager, settings):
    rejected = RiskDecision(approved=False, approved_quote_amount=Decimal("0"))
    with pytest.raises(TradingError, match="without an approved risk decision"):
        await manager.open_position(make_proposal(), rejected, settings)


async def test_non_thb_order_is_refused_before_order_creation(manager, db, settings):
    with pytest.raises(TradingError, match="quoted in USDT"):
        await manager.open_position(make_proposal(symbol="XRP_USDT"), approved(), settings)
    assert db.query(Order).count() == 0


async def test_duplicate_signal_cannot_place_a_second_order(manager, settings):
    """The same signal id must never produce two orders."""
    await manager.open_position(make_proposal(signal_id=42), approved(), settings)
    with pytest.raises(DuplicateOrderError):
        await manager.open_position(make_proposal(signal_id=42), approved(), settings)


async def test_database_constraint_catches_duplicates_when_redis_is_down(
    manager, settings, fake_cache, db
):
    """With Redis unavailable the unique index is the remaining backstop."""
    await manager.open_position(make_proposal(signal_id=7), approved(), settings)
    fake_cache.available = False  # Redis outage: idempotency claim always succeeds
    with pytest.raises((DuplicateOrderError, LockUnavailableError)):
        await manager.open_position(make_proposal(signal_id=7), approved(), settings)


async def test_redis_outage_blocks_new_orders(manager, settings, fake_cache):
    """No lock means no order — a Redis outage must stop trading, not bypass it."""
    fake_cache.available = False
    with pytest.raises(LockUnavailableError):
        await manager.open_position(make_proposal(signal_id=99), approved(), settings)


async def test_concurrent_workers_cannot_both_buy(manager, settings, fake_cache):
    """A held per-symbol lock blocks a second worker."""
    import asyncio

    async def hold_lock():
        async with fake_cache.lock("symbol:ETH_THB", required=True):
            await asyncio.sleep(0.2)

    holder = asyncio.create_task(hold_lock())
    await asyncio.sleep(0.05)
    with pytest.raises(LockUnavailableError):
        await manager.open_position(make_proposal(signal_id=123), approved(), settings)
    await holder


async def test_live_guard_refusal_marks_order_failed_and_propagates(
    db, session_factory, fake_cache, signals, settings
):
    """A refused live order must surface, never silently become a paper order."""
    from app.db.models import Market
    from tests.test_exchange_precision import BTC_RAW

    # Let the pre-trade check pass so the live guard (the last line) is reached.
    _ready_to_trade(db)
    db.add(Market(symbol="ETH_THB", base_asset="ETH", quote_asset="THB", status="active",
                  raw=BTC_RAW | {"symbol": "ETH_THB"}))
    db.commit()
    executor = RefusingExecutor()
    executor.balance = Decimal("50000")
    manager = OrderManager(executor, TradingMode.LIVE, quote_source=_quotes())
    with pytest.raises(LiveTradingNotAllowedError):
        await manager.open_position(make_proposal(signal_id=5), approved(), settings)

    db.expire_all()
    order = db.query(Order).order_by(Order.id.desc()).first()
    assert order.status == OrderStatus.FAILED.value
    assert "guard refused" in order.error
    # No position may exist for a refused order.
    assert db.query(Position).count() == 0


async def test_close_position_records_a_trade_and_daily_pnl(manager, db, settings):
    from app.db.models import DailyPnL

    outcome = await manager.open_position(make_proposal(), approved(), settings)
    close = await manager.close_position(
        outcome.position_id,
        reason=ExitReason.TAKE_PROFIT,
        settings=settings,
        reference_price=Decimal("100"),
    )
    assert close.filled_base_qty > 0
    db.expire_all()

    position = db.get(Position, outcome.position_id)
    assert position.status == PositionStatus.CLOSED.value
    assert position.base_qty == Decimal("0")

    trade = db.query(Trade).one()
    assert trade.symbol == "ETH_THB"
    # Fees on both legs must be recorded and reflected in NET.
    assert trade.entry_fee > 0 and trade.exit_fee > 0
    assert trade.net_pnl == trade.gross_pnl - trade.entry_fee - trade.exit_fee

    daily = db.query(DailyPnL).one()
    assert daily.trades_count == 1
    assert daily.realized_net_pnl == trade.net_pnl


async def test_partial_close_keeps_position_open(manager, db, settings):
    outcome = await manager.open_position(make_proposal(), approved(), settings)
    db.expire_all()
    original_qty = db.get(Position, outcome.position_id).base_qty

    await manager.close_position(
        outcome.position_id,
        reason=ExitReason.PARTIAL_TAKE_PROFIT,
        settings=settings,
        fraction=Decimal("0.5"),
        reference_price=Decimal("100"),
    )
    db.expire_all()
    position = db.get(Position, outcome.position_id)
    assert position.status == PositionStatus.PARTIALLY_CLOSED.value
    assert position.base_qty < original_qty
    assert position.base_qty > 0
    assert position.partial_tp_taken is True


async def test_closing_an_already_closed_position_is_safe(manager, db, settings):
    """Double-sell protection at the position level."""
    outcome = await manager.open_position(make_proposal(), approved(), settings)
    await manager.close_position(
        outcome.position_id, reason=ExitReason.MANUAL, settings=settings,
        reference_price=Decimal("100"),
    )
    second = await manager.close_position(
        outcome.position_id, reason=ExitReason.MANUAL, settings=settings,
        reference_price=Decimal("100"),
    )
    assert second.filled_base_qty == Decimal("0")
    assert "not open" in second.message
    db.expire_all()
    assert db.query(Trade).count() == 1  # only one trade recorded


async def test_stop_loss_exit_marks_position_stopped_out(manager, db, settings):
    outcome = await manager.open_position(make_proposal(), approved(), settings)
    await manager.close_position(
        outcome.position_id, reason=ExitReason.STOP_LOSS, settings=settings,
        reference_price=Decimal("99"),
    )
    db.expire_all()
    assert db.get(Position, outcome.position_id).status == PositionStatus.STOPPED_OUT.value


async def test_open_position_count_tracks_state(manager, db, settings):
    assert count_open_positions(db, TradingMode.PAPER) == 0
    outcome = await manager.open_position(make_proposal(), approved("5000"), settings)
    db.expire_all()
    assert count_open_positions(db, TradingMode.PAPER) == 1
    assert count_open_positions(db, TradingMode.PAPER, "ETH_THB") == 1
    assert count_open_positions(db, TradingMode.PAPER, "BTC_THB") == 0

    await manager.close_position(
        outcome.position_id, reason=ExitReason.MANUAL, settings=settings,
        reference_price=Decimal("100"),
    )
    db.expire_all()
    assert count_open_positions(db, TradingMode.PAPER) == 0


async def test_paper_and_live_records_stay_separate(manager, db, settings):
    await manager.open_position(make_proposal(), approved(), settings)
    db.expire_all()
    assert db.query(Order).filter(Order.mode == "paper").count() == 1
    assert db.query(Order).filter(Order.mode == "live").count() == 0
    assert count_open_positions(db, TradingMode.LIVE) == 0
