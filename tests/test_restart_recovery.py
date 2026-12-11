"""Restart and reconciliation: unknown outcomes are resolved from the exchange,
never guessed; discovered fills become managed positions and booked trades."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import OrderSide, OrderStatus, OrderType, TradingMode
from app.db.models import AuditLog, Order, OrderEvent, Position, RiskDecision, Trade
from app.exchanges.base import ExchangeFill, ExchangeOrder
from app.services import bot_state, reconciliation, settings_service
from app.services.execution.base import ExecutionRequest, ExecutionResult, OrderExecutionService

D = Decimal
NOW = datetime(2026, 9, 26, 12, tzinfo=UTC)


class FakeLiveExecutor(OrderExecutionService):
    mode = TradingMode.LIVE

    def __init__(self) -> None:
        self.orders: dict[str, ExecutionResult] = {}
        self.open: list[ExchangeOrder] = []
        self.balance: Decimal | None = D("50000")

    async def execute(self, request: ExecutionRequest) -> ExecutionResult:  # pragma: no cover
        raise AssertionError("reconciliation must never place an order")

    async def cancel(self, symbol, exchange_order_id, side):  # noqa: ANN001 # pragma: no cover
        return True

    async def fetch_order(self, symbol, exchange_order_id, side):  # noqa: ANN001
        return self.orders[exchange_order_id]

    async def available_quote_balance(self, quote_asset: str = "THB"):  # noqa: ANN201
        return self.balance

    async def open_orders(self, symbol: str) -> list[ExchangeOrder]:
        return [o for o in self.open if o.symbol == symbol]


def filled(qty: str, quote: str, fee: str, exchange_id: str = "EX1") -> ExecutionResult:
    return ExecutionResult(
        status=OrderStatus.FILLED, filled_base_qty=D(qty), filled_quote_amount=D(quote), fee=D(fee),
        avg_fill_price=D(quote) / D(qty), exchange_order_id=exchange_id,
        fills=[ExchangeFill(fill_id=f"{exchange_id}-f1", price=D(quote) / D(qty), base_qty=D(qty),
                            quote_amount=D(quote), fee=D(fee), is_maker=False, filled_at=NOW)],
    )


@pytest.fixture
def live_db(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    return db


def unknown_order(db, *, intent="ENTRY", exchange_id="EX1", decision_stop="97", position_id=None,
                  side="buy", reason="ENTRY") -> Order:
    decision_id = None
    if decision_stop is not None:
        decision = RiskDecision(mode="live", symbol="ETH_THB", outcome="APPROVED", policy_mode="AUTO",
                                reasons=[], checks={}, policy_inputs={}, policy_profile={},
                                stop_price=D(decision_stop), take_profit_price=D("106"))
        db.add(decision)
        db.flush()
        decision_id = decision.id
    order = Order(client_order_id=f"bkb-{intent}-{exchange_id}", idempotency_key=f"k-{intent}-{exchange_id}",
                  exchange_order_id=exchange_id, symbol="ETH_THB", side=side, order_type="market",
                  mode="live", status="unknown", intent=intent, reason=reason,
                  reference_price=D("100"), requested_quote_amount=D("10000") if side == "buy" else None,
                  risk_decision_id=decision_id, position_id=position_id)
    db.add(order)
    db.commit()
    return order


async def test_entry_that_filled_after_timeout_becomes_a_protected_position(live_db):
    db = live_db
    order = unknown_order(db)
    executor = FakeLiveExecutor()
    executor.orders["EX1"] = filled("99.5", "9950", "24.88")

    report = await reconciliation.reconcile(executor, TradingMode.LIVE)
    assert report["ok"] is True

    db.expire_all()
    order = db.get(Order, order.id)
    assert order.status == "filled"
    position = db.get(Position, order.position_id)
    assert position.mode == "live" and position.base_qty == D("99.5")
    assert position.stop_price == D("97")  # from the stored risk decision
    assert position.meta["stop_source"] == "RISK_DECISION"
    steps = [e.to_status for e in db.execute(
        select(OrderEvent).where(OrderEvent.order_id == order.id).order_by(OrderEvent.id)).scalars()]
    assert steps == ["reconciling", "filled"]
    assert bot_state.get_state(db).reconciliation_required is False


async def test_reconciling_twice_never_double_books(live_db):
    db = live_db
    unknown_order(db)
    executor = FakeLiveExecutor()
    executor.orders["EX1"] = filled("99.5", "9950", "24.88")
    await reconciliation.reconcile(executor, TradingMode.LIVE)
    await reconciliation.reconcile(executor, TradingMode.LIVE)
    db.expire_all()
    positions = db.execute(select(Position)).scalars().all()
    assert len(positions) == 1 and positions[0].base_qty == D("99.5")


async def test_reconciled_entry_without_a_recorded_stop_still_gets_one(live_db):
    db = live_db
    unknown_order(db, decision_stop=None)
    executor = FakeLiveExecutor()
    executor.orders["EX1"] = filled("100", "10000", "25")
    await reconciliation.reconcile(executor, TradingMode.LIVE)

    db.expire_all()
    position = db.execute(select(Position)).scalars().one()
    assert position.stop_price is not None and position.stop_price < position.avg_entry_price
    assert position.meta["stop_source"] == "DEFAULT_PERCENT"
    critical = db.execute(select(AuditLog).where(AuditLog.severity == "CRITICAL")).scalars().all()
    assert any("DEFAULT_PERCENT" in a.message for a in critical)


async def test_unknown_order_found_by_client_id_is_linked(live_db):
    db = live_db
    order = unknown_order(db, exchange_id=None)
    executor = FakeLiveExecutor()
    executor.open.append(ExchangeOrder(
        exchange_order_id="EX9", symbol="ETH_THB", side=OrderSide.BUY, order_type=OrderType.LIMIT,
        status=OrderStatus.OPEN, requested_quote_amount=D("10000"), requested_base_qty=None,
        filled_base_qty=D("0"), filled_quote_amount=D("0"), fee=D("0"),
        client_order_id=order.client_order_id,
    ))
    executor.orders["EX9"] = ExecutionResult(status=OrderStatus.OPEN, exchange_order_id="EX9")
    report = await reconciliation.reconcile(executor, TradingMode.LIVE)

    db.expire_all()
    order = db.get(Order, order.id)
    assert order.exchange_order_id == "EX9"
    assert order.status == "open"
    assert report["ok"] is True


async def test_unlocatable_unknown_order_keeps_trading_blocked(live_db):
    db = live_db
    order = unknown_order(db, exchange_id=None)
    bot_state.get_state(db).reconciliation_required = True
    db.commit()
    report = await reconciliation.reconcile(FakeLiveExecutor(), TradingMode.LIVE)

    assert report["ok"] is False
    assert "resolved manually" in report["blocked_reason"]
    assert any(d["type"] == "unresolved_unknown_order" for d in report["discrepancies"])
    db.expire_all()
    assert db.get(Order, order.id).status == "unknown"
    assert bot_state.get_state(db).reconciliation_required is True


async def test_unreadable_exchange_keeps_trading_blocked(live_db):
    db = live_db
    unknown_order(db)
    executor = FakeLiveExecutor()  # no "EX1" entry: fetch_order raises KeyError
    report = await reconciliation.reconcile(executor, TradingMode.LIVE)
    assert report["ok"] is False and "refusing to resume blind" in report["blocked_reason"]


async def test_exit_that_filled_after_timeout_books_the_trade(live_db):
    db = live_db
    position = Position(symbol="ETH_THB", mode="live", status="OPEN", base_qty=D("100"),
                        initial_base_qty=D("100"), avg_entry_price=D("100"), cost_basis=D("10000"),
                        entry_fees=D("25"), stop_price=D("97"), initial_stop_price=D("97"),
                        opened_at=datetime(2026, 9, 26, 10, tzinfo=UTC))
    db.add(position)
    db.flush()
    unknown_order(db, intent="EXIT", exchange_id="EX2", decision_stop=None, position_id=position.id,
                  side="sell", reason="STOP_LOSS")
    executor = FakeLiveExecutor()
    executor.orders["EX2"] = filled("100", "9700", "24.25", exchange_id="EX2")
    report = await reconciliation.reconcile(executor, TradingMode.LIVE)
    assert report["ok"] is True

    db.expire_all()
    position = db.get(Position, position.id)
    assert position.status == "STOPPED_OUT" and position.base_qty == 0
    trade = db.execute(select(Trade)).scalars().one()
    assert trade.exit_price == D("97")
    # -300 gross - 25 entry fee - 24.25 exit fee = -349.25 ; 1R = 3 x 100 = 300
    assert trade.net_pnl == D("-349.25")
    assert trade.r_multiple == D("-1.1642")


async def test_paper_reconciliation_never_touches_live_orders(live_db):
    db = live_db
    live = unknown_order(db)
    paper = Order(client_order_id="p1", idempotency_key="pk1", symbol="ETH_THB", side="buy",
                  order_type="market", mode="paper", status="submitted", intent="ENTRY",
                  reference_price=D("100"))
    db.add(paper)
    db.commit()

    class PaperStub(FakeLiveExecutor):
        mode = TradingMode.PAPER

    await reconciliation.reconcile(PaperStub(), TradingMode.PAPER)
    db.expire_all()
    assert db.get(Order, live.id).status == "unknown"      # untouched
    paper_row = db.get(Order, paper.id)
    assert paper_row.status == "failed" and paper_row.error_code == "INTERRUPTED"


async def test_restart_preserves_trailing_state_and_blocks_new_orders(db, session_factory):
    position = Position(symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("10"),
                        initial_base_qty=D("10"), avg_entry_price=D("100"), cost_basis=D("1000"),
                        stop_price=D("104.5"), initial_stop_price=D("97"), trailing_active=True,
                        trailing_high_price=D("110"), exit_policy="ADAPTIVE", exit_stage="TRAILING",
                        risk_plan={"profile": {"name": "AUTO_NORMAL"}})
    db.add(position)
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = "RUNNING", False
    db.commit()

    # Simulated process restart: a fresh session and the startup rules.
    fresh = session_factory()
    try:
        restarted = bot_state.on_process_start(fresh)
        fresh.commit()
        assert restarted.state == "PAUSED"
        assert restarted.reconciliation_required is True
        kept = fresh.get(Position, position.id)
        assert (kept.stop_price, kept.trailing_active, kept.trailing_high_price) == (D("104.5"), True, D("110"))
        assert (kept.exit_policy, kept.exit_stage) == ("ADAPTIVE", "TRAILING")
        assert kept.risk_plan["profile"]["name"] == "AUTO_NORMAL"
    finally:
        fresh.close()


async def test_auto_reconcile_is_throttled(db, session_factory, fake_cache):
    from app.runtime.engine import TradingEngine
    from tests.engine_fakes import FakeMarketData

    settings_service.ensure_initialised(db)
    db.commit()
    engine = TradingEngine(market_data=FakeMarketData())
    assert await engine._auto_reconcile() is True     # paper: verifies immediately
    assert await engine._auto_reconcile() is False    # within 30s: not retried
