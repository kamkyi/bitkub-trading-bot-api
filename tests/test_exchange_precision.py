"""Exchange precision and market rules — built from real Bitkub payloads."""

from __future__ import annotations

from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import BotState, PolicyMode, RiskReasonCode, TradingMode
from app.db.models import Market, Order, RiskDecision
from app.exchanges.base import MarketInfo
from app.schemas.trading_settings import TradingSettings
from app.services import bot_state, market_rules, settings_service
from app.services.execution.paper import PaperOrderExecutionService
from app.services.market_data import MarketDataService
from app.services.risk_policy.precision import (
    ceil_to_step,
    floor_to_step,
    round_buy_quote,
    round_sell_qty,
)
from tests.engine_fakes import FakeMarketData, FakeScan, candidate

D = Decimal

# Verbatim (trimmed) from the stored Bitkub market/symbols payload, 2026-09.
BTC_RAW = {
    "base_asset": "BTC", "base_asset_scale": 8, "base_quantity_scale": 8, "freeze_buy": False,
    "freeze_cancel": False, "freeze_sell": False, "min_quote_size": 10, "price_scale": 2,
    "price_step": "0.01", "quantity_scale": 0, "quantity_step": "1", "quote_asset": "THB",
    "quote_asset_scale": 2, "quote_quantity_scale": 2, "status": "active", "symbol": "BTC_THB",
}
PEPE_RAW = {
    "base_asset": "PEPE", "base_asset_scale": 1, "base_quantity_scale": 1, "freeze_buy": False,
    "freeze_cancel": False, "freeze_sell": False, "min_quote_size": 200, "price_scale": 8,
    "price_step": "0.00000001", "quantity_scale": 8, "quantity_step": "0.00000001",
    "quote_asset": "THB", "quote_asset_scale": 2, "quote_quantity_scale": 2, "status": "active",
    "symbol": "PEPE_THB",
}


def test_parses_real_market_rules():
    btc = market_rules.parse("BTC_THB", BTC_RAW)
    pepe = market_rules.parse("PEPE_THB", PEPE_RAW)
    assert (btc.min_quote_thb, btc.base_scale, btc.quote_scale) == (D("10"), 8, 2)
    assert (pepe.min_quote_thb, pepe.base_scale) == (D("200"), 1)
    assert btc.freeze_buy is False and btc.freeze_sell is False


def test_quantity_step_is_not_used_to_round_sells():
    """BTC reports quantity_step "1"; rounding a sell to it would make exits impossible."""
    btc = market_rules.parse("BTC_THB", BTC_RAW)
    assert round_sell_qty(D("0.00153"), btc.base_scale) == D("0.00153000")
    assert round_sell_qty(D("0.123456789"), btc.base_scale) == D("0.12345678")


def test_sell_rounds_down_to_base_scale():
    pepe = market_rules.parse("PEPE_THB", PEPE_RAW)
    assert round_sell_qty(D("12345.678"), pepe.base_scale) == D("12345.6")


def test_buy_amount_rounds_down_to_quote_scale():
    assert round_buy_quote(D("100.009"), 2) == D("100.00")
    assert round_buy_quote(D("99.999"), None) == D("99.99")


def test_tick_rounding_is_toward_the_safe_side():
    assert floor_to_step(D("100.017"), D("0.01")) == D("100.01")
    assert ceil_to_step(D("100.011"), D("0.01")) == D("100.02")
    assert floor_to_step(D("0.000000129"), D("0.00000001")) == D("0.00000012")


def test_malformed_payload_is_treated_as_unknown_fields():
    rules = market_rules.parse("X_THB", {"min_quote_size": "abc", "base_quantity_scale": -3,
                                         "freeze_buy": "no"})
    assert rules.min_quote_thb is None and rules.base_scale is None and rules.freeze_buy is None


@pytest.mark.parametrize(
    ("raw", "mode", "code"),
    [
        (BTC_RAW | {"freeze_buy": True}, TradingMode.PAPER, RiskReasonCode.MARKET_FROZEN),
        (BTC_RAW | {"freeze_sell": True}, TradingMode.LIVE, RiskReasonCode.MARKET_FROZEN),
        (BTC_RAW | {"status": "halted"}, TradingMode.PAPER, RiskReasonCode.MARKET_INACTIVE),
        (None, TradingMode.LIVE, RiskReasonCode.PRECISION_UNAVAILABLE),
        ({k: v for k, v in BTC_RAW.items() if k != "min_quote_size"}, TradingMode.LIVE,
         RiskReasonCode.PRECISION_UNAVAILABLE),
    ],
)
def test_entry_gate_blocks_unsafe_markets(raw, mode, code):
    rules = market_rules.parse("BTC_THB", raw)
    gate, minimum = market_rules.entry_gate(rules, mode, TradingSettings())
    assert gate.ok is False and gate.code is code and minimum is None


def test_entry_gate_minimums():
    s = TradingSettings()
    gate, minimum = market_rules.entry_gate(market_rules.parse("PEPE_THB", PEPE_RAW), TradingMode.LIVE, s)
    assert gate.ok and minimum == D("200")
    # Paper without metadata falls back to the configured floor.
    gate, minimum = market_rules.entry_gate(market_rules.parse("X", None), TradingMode.PAPER, s)
    assert gate.ok and minimum == D("10")
    # The configured floor can only raise the exchange minimum, never lower it.
    s.exchange_min_order_thb_fallback = D("50")
    _, minimum = market_rules.entry_gate(market_rules.parse("BTC_THB", BTC_RAW), TradingMode.LIVE, s)
    assert minimum == D("50")


async def test_market_refresh_records_min_order(db, session_factory):
    class Client:
        async def get_markets(self):
            return [MarketInfo(symbol="PEPE_THB", base_asset="PEPE", quote_asset="THB",
                               status="active", price_step=D("0.00000001"),
                               quantity_step=D("0.00000001"), raw=PEPE_RAW)]

    service = MarketDataService(client=Client())
    await service.refresh_markets()
    db.expire_all()
    assert db.execute(select(Market)).scalars().one().min_order_thb == D("200")


async def test_engine_refuses_entry_on_frozen_market_for_legacy_too(db, session_factory, settings, fake_cache):
    from app.runtime.engine import TradingEngine

    settings.paper_policy = PolicyMode.LEGACY
    settings_service.ensure_initialised(db)
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = BotState.RUNNING.value, False
    db.add(Market(symbol="ETH_THB", base_asset="ETH", quote_asset="THB", status="active",
                  raw=BTC_RAW | {"symbol": "ETH_THB", "freeze_sell": True}))
    db.commit()

    market = FakeMarketData()
    market.set_price("ETH_THB", "100")
    engine = TradingEngine(market_data=market)
    signal, signal_id = candidate(db, stop="98", target="104")
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.primary_reason_code == RiskReasonCode.MARKET_FROZEN.value
    assert db.execute(select(Order)).scalars().first() is None
