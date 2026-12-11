"""Order state machine, unknown outcomes, exchange-error classification, exit dedupe."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import (
    BotState,
    ExitReason,
    OrderErrorCode,
    OrderSide,
    OrderStatus,
    OrderType,
    SignalDecision,
    TradingMode,
)
from app.core.errors import (
    DuplicateOrderError,
    ExchangeResponseError,
    ExchangeUnavailableError,
    InsufficientBalanceError,
    TradingError,
)
from app.db.models import AuditLog, Order, OrderEvent, Position, Signal
from app.services import bot_state, order_state
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService
from app.services.execution.bitkub_live import (
    BitkubOrderExecutionService,
    _exchange_definitely_refused,
)
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel
from app.services.order_manager import OrderManager, entry_idempotency_key
from app.services.risk_manager import RiskDecision, TradeProposal
from app.services.strategy.base import StrategySignal
from tests.engine_fakes import FakeMarketData

D = Decimal
S = OrderStatus


# --- pure state machine ------------------------------------------------------------


def _order(db, status: str = "new", intent: str = "ENTRY") -> Order:
    order = Order(client_order_id=f"c-{status}-{intent}", idempotency_key=f"k-{status}-{intent}",
                  symbol="ETH_THB", side="buy", order_type="market", mode="paper", status=status,
                  intent=intent, reference_price=D("100"))
    db.add(order)
    db.flush()
    return order


@pytest.mark.parametrize(
    ("start", "target", "legal"),
    [
        (S.NEW, S.SUBMITTED, True), (S.NEW, S.FAILED, True), (S.NEW, S.FILLED, False),
        (S.SUBMITTED, S.UNKNOWN, True), (S.SUBMITTED, S.FILLED, True),
        (S.UNKNOWN, S.RECONCILING, True), (S.UNKNOWN, S.FILLED, False), (S.UNKNOWN, S.FAILED, False),
        (S.RECONCILING, S.FILLED, True), (S.PARTIAL_FILL, S.CANCELLED, True),
        (S.FILLED, S.CANCELLED, False), (S.FAILED, S.SUBMITTED, False), (S.REJECTED, S.FILLED, False),
    ],
)
def test_transition_table(start, target, legal):
    assert order_state.can_transition(start, target) is legal


def test_illegal_transition_raises_and_changes_nothing(db):
    order = _order(db, "filled")
    with pytest.raises(order_state.IllegalOrderTransition):
        order_state.transition(db, order, S.CANCELLED)
    assert order.status == "filled"


def test_timeout_can_never_be_recorded_as_failed(db):
    order = _order(db, "unknown")
    with pytest.raises(order_state.IllegalOrderTransition):
        order_state.transition(db, order, S.FAILED)


def test_reconciliation_override_is_recorded_as_critical(db):
    order = _order(db, "failed")
    order_state.transition(db, order, S.FILLED, reconciliation_override=True, detail="exchange says filled")
    db.flush()
    assert order.status == "filled"
    critical = db.execute(select(AuditLog).where(AuditLog.severity == "CRITICAL")).scalars().all()
    assert any("overridden by reconciliation" in a.message for a in critical)


def test_every_transition_appends_an_event(db):
    order = _order(db)
    order_state.record_created(db, order)
    order_state.transition(db, order, S.SUBMITTED)
    order_state.transition(db, order, S.UNKNOWN, reason_code="TIMEOUT_UNKNOWN")
    order_state.transition(db, order, S.RECONCILING)
    order_state.transition(db, order, S.FILLED)
    db.flush()
    events = order_state.events_for(db, order.id)
    assert [(e.from_status, e.to_status) for e in events] == [
        (None, "new"), ("new", "submitted"), ("submitted", "unknown"),
        ("unknown", "reconciling"), ("reconciling", "filled"),
    ]
    assert events[2].reason_code == "TIMEOUT_UNKNOWN"


# --- order manager outcomes ------------------------------------------------------------


class ScriptedExecutor(OrderExecutionService):
    """Executor whose next outcome the test sets."""

    mode = TradingMode.PAPER

    def __init__(self) -> None:
        self.result: ExecutionResult | None = None
        self.exc: Exception | None = None
        self.calls = 0

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        assert self.result is not None
        return self.result

    async def cancel(self, symbol, exchange_order_id, side):  # noqa: ANN001
        return True

    async def fetch_order(self, symbol, exchange_order_id, side):  # noqa: ANN001
        return self.result

    async def available_quote_balance(self, quote_asset: str = "THB"):  # noqa: ANN201
        return D("50000")


@pytest.fixture
def ready(db, session_factory, fake_cache):
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = BotState.RUNNING.value, False
    for sid in (1, 2, 3):
        db.add(Signal(id=sid, symbol="ETH_THB", strategy="s", mode="paper", score=90,
                      decision="BUY_CANDIDATE", reasons=[], risks=[], components={}, indicators={}))
    db.commit()
    quotes = FakeMarketData()
    quotes.set_price("ETH_THB", "100")
    return quotes


def proposal(signal_id: int = 1) -> TradeProposal:
    return TradeProposal(
        symbol="ETH_THB", side=OrderSide.BUY, mode=TradingMode.PAPER, strategy="s",
        reference_price=D("100"), proposed_quote_amount=D("10000"), stop_price=D("98"),
        take_profit_price=D("104"),
        signal=StrategySignal(symbol="ETH_THB", strategy="s", score=90, decision=SignalDecision.BUY_CANDIDATE),
        signal_id=signal_id,
    )


def approval() -> RiskDecision:
    return RiskDecision(approved=True, approved_quote_amount=D("10000"), stop_price=D("98"),
                        take_profit_price=D("104"))


def events(db, order_id: int) -> list[str]:
    return [e.to_status for e in db.execute(
        select(OrderEvent).where(OrderEvent.order_id == order_id).order_by(OrderEvent.id)
    ).scalars()]


async def test_timeout_after_sending_is_unknown_not_failed(db, ready, settings, fake_cache):
    executor = ScriptedExecutor()
    executor.exc = TimeoutError("read timed out")
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    with pytest.raises(TradingError):
        await manager.open_position(proposal(), approval(), settings)

    db.expire_all()
    order = db.execute(select(Order)).scalars().one()
    assert order.status == "unknown"
    assert order.error_code == OrderErrorCode.TIMEOUT_UNKNOWN.value
    assert events(db, order.id) == ["new", "submitted", "unknown"]
    assert bot_state.get_state(db).reconciliation_required is True
    # The idempotency key stays claimed: the same intent cannot be re-sent.
    key = entry_idempotency_key(TradingMode.PAPER, "ETH_THB", 1)
    assert key in fake_cache._keys
    assert db.execute(select(Position)).scalars().first() is None


async def test_unknown_entry_blocks_any_further_entry_on_the_symbol(db, ready, settings, fake_cache):
    executor = ScriptedExecutor()
    executor.exc = TimeoutError("read timed out")
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    with pytest.raises(TradingError):
        await manager.open_position(proposal(1), approval(), settings)
    # A new scan produces a new signal id — the DB still refuses a second live entry.
    state = bot_state.get_state(db)
    state.reconciliation_required = False
    db.commit()
    with pytest.raises(DuplicateOrderError):
        await manager.open_position(proposal(2), approval(), settings)
    assert executor.calls == 1


async def test_exchange_rejection_is_definitive(db, ready, settings, fake_cache):
    executor = ScriptedExecutor()
    executor.result = ExecutionResult(status=S.REJECTED, error="Bitkub: invalid amount",
                                      error_code=OrderErrorCode.EXCHANGE_REJECTED.value)
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    outcome = await manager.open_position(proposal(), approval(), settings)

    db.expire_all()
    order = db.execute(select(Order)).scalars().one()
    assert outcome.status is S.REJECTED and order.status == "rejected"
    assert order.error_code == OrderErrorCode.EXCHANGE_REJECTED.value
    assert bot_state.get_state(db).reconciliation_required is False
    assert not fake_cache._keys  # nothing executed: the key is released


async def test_insufficient_balance_is_a_clean_rejection(db, ready, settings, fake_cache):
    executor = ScriptedExecutor()
    executor.exc = InsufficientBalanceError("Not enough THB.")
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    outcome = await manager.open_position(proposal(), approval(), settings)
    assert outcome.status is S.REJECTED
    assert outcome.error_code == OrderErrorCode.INSUFFICIENT_BALANCE.value


async def test_unconfirmed_partial_fill_stays_open_for_reconciliation(db, ready, settings, fake_cache):
    executor = ScriptedExecutor()
    executor.result = ExecutionResult(
        status=S.OPEN, filled_base_qty=D("40"), filled_quote_amount=D("4000"), avg_fill_price=D("100"),
        exchange_order_id="X1", requires_reconciliation=True, error="fill state unconfirmed",
    )
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    outcome = await manager.open_position(proposal(), approval(), settings)

    db.expire_all()
    order = db.execute(select(Order)).scalars().one()
    assert order.status == "partial_fill"  # non-terminal until reconciled
    assert outcome.position_id is not None  # the confirmed part IS a position, with its stop
    assert db.get(Position, outcome.position_id).stop_price == D("98")
    assert bot_state.get_state(db).reconciliation_required is True


async def test_paper_partial_fill_remainder_is_cancelled(db, ready, settings, fake_cache):
    from app.exchanges.base import OrderBook, OrderBookLevel

    class ThinBook:
        async def get_orderbook(self, symbol, limit=30):  # noqa: ANN001
            level = [OrderBookLevel(price=D("100"), size=D("20"))]
            return OrderBook(symbol=symbol, bids=level, asks=level, fetched_at=datetime.now(UTC))

    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    db.commit()
    executor = PaperOrderExecutionService(ThinBook(), FeeModel(D("0.0025"), D("0")))
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=ready)
    await manager.open_position(proposal(), approval(), settings)

    db.expire_all()
    order = db.execute(select(Order)).scalars().one()
    assert order.status == "cancelled"
    assert order.filled_base_qty > 0
    assert events(db, order.id) == ["new", "submitted", "partial_fill", "cancelled"]


# --- exits ----------------------------------------------------------------------------------


async def test_no_second_exit_while_one_is_unknown(db, ready, settings, fake_cache):
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    db.commit()
    from tests.test_order_manager import StubMarketData

    paper = PaperOrderExecutionService(StubMarketData(), FeeModel(D("0.0025"), D("0")))
    opened = await OrderManager(paper, TradingMode.PAPER, quote_source=ready).open_position(
        proposal(), approval(), settings
    )

    failing = ScriptedExecutor()
    failing.exc = TimeoutError("sell timed out")
    manager = OrderManager(failing, TradingMode.PAPER, quote_source=ready)
    with pytest.raises(TradingError):
        await manager.close_position(opened.position_id, reason=ExitReason.STOP_LOSS, settings=settings,
                                     reference_price=D("97"))
    with pytest.raises(DuplicateOrderError):
        await manager.close_position(opened.position_id, reason=ExitReason.STOP_LOSS, settings=settings,
                                     reference_price=D("96"))
    assert failing.calls == 1
    db.expire_all()
    position = db.get(Position, opened.position_id)
    assert position.is_open and position.base_qty > 0  # unchanged until reconciled


async def test_exit_keys_are_deterministic_per_attempt(db, ready, settings, fake_cache):
    from app.services.order_manager import exit_idempotency_key

    assert exit_idempotency_key(TradingMode.PAPER, 7, "STOP_LOSS", 0) == "exit:paper:pos7:STOP_LOSS:n0"
    assert exit_idempotency_key(TradingMode.PAPER, 7, "STOP_LOSS", 1) != exit_idempotency_key(
        TradingMode.PAPER, 7, "STOP_LOSS", 0
    )


# --- live error classification -------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "definitive"),
    [
        (ExchangeUnavailableError("timed out", details={"path": "/x"}), False),
        (ExchangeUnavailableError("HTTP 503", details={"status": 503}), False),
        (ExchangeResponseError("malformed body", details={"status": 200}), False),
        (ExchangeResponseError("HTTP 400", details={"status": 400}), True),
        (ExchangeResponseError("coded", details={"bitkub_error_code": 18}), True),
        (InsufficientBalanceError("no THB", details={"bitkub_error_code": 18}), True),
    ],
)
def test_live_error_classification(exc, definitive):
    assert _exchange_definitely_refused(exc) is definitive


class _FakeTrading:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def place_market_buy(self, symbol, amount, *, client_order_id):  # noqa: ANN001
        raise self.exc


async def test_live_timeout_returns_unknown_and_coded_error_returns_rejected():
    service = BitkubOrderExecutionService(_FakeTrading(ExchangeUnavailableError("timed out")), None)
    request = ExecutionRequest(symbol="ETH_THB", side=OrderSide.BUY, order_type=OrderType.MARKET,
                               client_order_id="c1", reference_price=D("100"), quote_amount=D("1000"))
    unknown = await service.execute(request)
    assert unknown.status is S.UNKNOWN and unknown.requires_reconciliation is True

    service = BitkubOrderExecutionService(
        _FakeTrading(ExchangeResponseError("bad", details={"bitkub_error_code": 15})), None
    )
    rejected = await service.execute(request)
    assert rejected.status is S.REJECTED and rejected.requires_reconciliation is False
