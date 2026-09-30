"""Adaptive exits wired through the engine (paper): persistence, dedupe, snapshots."""

from __future__ import annotations

from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import BotState, PolicyMode, VolatilityRegime
from app.db.models import AuditLog, Order, PaperBalance, Position, Trade
from app.schemas.trading_settings import TradingSettings
from app.services import bot_state, settings_service
from app.services.execution.paper import PaperOrderExecutionService
from app.services.risk_policy.policy import profile_for
from tests.engine_fakes import FakeMarketData, FakeScan, auto_indicators, candidate

D = Decimal


@pytest.fixture
def bot(db, session_factory, settings, fake_cache):
    from app.runtime.engine import TradingEngine

    settings_service.ensure_initialised(db)
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = BotState.RUNNING.value, False
    db.commit()
    market = FakeMarketData()
    market.set_price("ETH_THB", "100")
    return TradingEngine(market_data=market)


def adaptive_position(db, qty: str = "30") -> Position:
    profile = profile_for(PolicyMode.AUTO, VolatilityRegime.NORMAL, TradingSettings())
    position = Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D(qty), initial_base_qty=D(qty),
        avg_entry_price=D("100"), cost_basis=D(qty) * 100, entry_fees=D("7.5"),
        stop_price=D("98"), initial_stop_price=D("98"), trailing_high_price=D("100"),
        exit_policy="ADAPTIVE", exit_stage="INITIAL_RISK",
        risk_plan={"policy_mode": "AUTO", "profile": profile.to_dict(), "round_trip_cost_rate": "0.007"},
    )
    db.add(position)
    db.add(PaperBalance(currency="ETH", available=D(qty), reserved=D("0")))
    db.commit()
    return position


async def tick(bot, db, settings, price: str) -> Position:
    bot.market_data.set_price("ETH_THB", price)
    await bot._manage_positions(settings)
    db.expire_all()
    return db.execute(select(Position)).scalars().one()


async def test_auto_entry_creates_an_adaptive_position_with_a_frozen_plan(db, bot, settings):
    signal, sid = candidate(db, indicators=auto_indicators(resistance=106.0))
    await bot._consider_entries(settings, FakeScan([(signal, sid)]), {})
    db.expire_all()
    position = db.execute(select(Position)).scalars().one()
    assert position.exit_policy == "ADAPTIVE" and position.exit_stage == "INITIAL_RISK"
    assert position.take_profit_price is None              # no fixed full take-profit
    plan = position.risk_plan
    assert plan["profile"]["name"] == "AUTO_NORMAL" and plan["policy_version"] == "atr-auto-v1"
    assert plan["initial_stop"] == "98.02" and plan["settings_version"] == 1
    assert "entry_fill_price" in plan


async def test_settings_change_does_not_rewrite_an_open_plan(db, bot, settings):
    signal, sid = candidate(db, indicators=auto_indicators(resistance=106.0))
    await bot._consider_entries(settings, FakeScan([(signal, sid)]), {})
    settings_service.save(db, {"manual_policy": {"atr_trail_multiplier": "4.5"},
                               "trading_fee_rate": "0.004"}, actor="op")
    db.commit()
    db.expire_all()
    position = db.execute(select(Position)).scalars().one()
    assert position.risk_plan["profile"]["atr_trail_multiplier"] == "2.5"
    assert position.risk_plan["round_trip_cost_rate"] == "0.0070"


async def test_full_adaptive_lifecycle_through_the_engine(db, bot, settings):
    adaptive_position(db)

    p = await tick(bot, db, settings, "102")                 # 1R
    assert (p.exit_stage, p.stop_price) == ("PROFIT_PROTECTION", D("100.700"))

    p = await tick(bot, db, settings, "103")                 # 1.5R -> one partial
    assert p.partial_tp_taken is True and p.status == "PARTIALLY_CLOSED"
    remaining = p.base_qty
    p = await tick(bot, db, settings, "103")                 # same price: no second partial
    assert p.base_qty == remaining

    p = await tick(bot, db, settings, "110")                 # trailing (no candles => % cap)
    assert p.exit_stage == "TRAILING" and p.stop_price == D("101.20")

    p = await tick(bot, db, settings, "101")                 # reversal through the stop
    assert p.status == "STOPPED_OUT" and p.exit_reason == "TRAILING_STOP"

    trades = db.execute(select(Trade).order_by(Trade.id)).scalars().all()
    assert len(trades) == 2 and all(t.exit_policy == "ADAPTIVE" for t in trades)
    assert trades[-1].r_multiple is not None and trades[-1].r_multiple > 0
    events = {a.event_type for a in db.execute(select(AuditLog)).scalars()}
    assert {"PROFIT_LOCK_ACTIVATED", "TRAILING_ACTIVATED", "STOP_UPDATED", "PARTIAL_EXIT_REQUESTED"} <= events


async def test_stop_hit_is_not_resent_while_an_exit_is_live(db, bot, settings):
    position = adaptive_position(db)
    db.add(Order(client_order_id="x1", idempotency_key="x1", symbol="ETH_THB", side="sell",
                 order_type="market", mode="paper", status="unknown", intent="EXIT",
                 position_id=position.id, reference_price=D("97")))
    db.commit()
    await bot._manage_positions(settings)  # price at stop would otherwise exit
    bot.market_data.set_price("ETH_THB", "97")
    await bot._manage_positions(settings)
    db.expire_all()
    assert len(db.execute(select(Order).where(Order.intent == "EXIT")).scalars().all()) == 1


async def test_legacy_position_uses_its_own_snapshot(db, bot, settings):
    legacy = Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("10"), initial_base_qty=D("10"),
        avg_entry_price=D("100"), cost_basis=D("1000"), stop_price=D("98"), initial_stop_price=D("98"),
        take_profit_price=D("110"), trailing_high_price=D("100"), exit_policy="LEGACY",
        risk_plan={"policy_mode": "LEGACY", "legacy": {
            "take_profit": {**settings.take_profit.model_dump(mode="json"), "partial_trigger_pct": "5.0"},
            "trailing_stop": settings.trailing_stop.model_dump(mode="json"),
            "trading_fee_rate": "0.0025"}},
    )
    db.add(legacy)
    db.add(PaperBalance(currency="ETH", available=D("10"), reserved=D("0")))
    db.commit()
    # Current settings would take a partial at +1.5%; the frozen snapshot says +5%.
    p = await tick(bot, db, settings, "102")
    assert p.partial_tp_taken is False and p.base_qty == D("10")


async def test_legacy_position_without_snapshot_keeps_current_behaviour(db, bot, settings):
    legacy = Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("10"), initial_base_qty=D("10"),
        avg_entry_price=D("100"), cost_basis=D("1000"), stop_price=D("98"), initial_stop_price=D("98"),
        take_profit_price=D("110"), trailing_high_price=D("100"), exit_policy="LEGACY",
    )
    db.add(legacy)
    db.add(PaperBalance(currency="ETH", available=D("10"), reserved=D("0")))
    db.commit()
    p = await tick(bot, db, settings, "102")  # current settings: partial at +1.5%
    assert p.partial_tp_taken is True
