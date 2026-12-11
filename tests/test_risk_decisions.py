"""Risk decisions: drawdown integration, reason codes and immutable snapshots."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import (
    BotState,
    OrderSide,
    PolicyMode,
    RiskReasonCode,
    SignalDecision,
    TradingMode,
)
from app.db.models import Order, Position, RiskDecision, Signal
from app.schemas.trading_settings import DrawdownProtection
from app.services import bot_state, equity, pnl, settings_service
from app.services.execution.paper import PaperOrderExecutionService
from app.services.pnl import DailyRiskState
from app.services.risk_manager import (
    MarketQuality,
    PortfolioSnapshot,
    TradeProposal,
    risk_manager,
)
from app.services.risk_policy import drawdown as dd
from app.services.strategy.base import StrategySignal
from tests.engine_fakes import FakeMarketData, FakeScan, candidate

D = Decimal
NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def _proposal(stop: str = "97", amount: str = "15000") -> TradeProposal:
    return TradeProposal(
        symbol="ETH_THB", side=OrderSide.BUY, mode=TradingMode.PAPER, strategy="m",
        reference_price=D("100"), proposed_quote_amount=D(amount), stop_price=D(stop),
        take_profit_price=D("110"),
        signal=StrategySignal(symbol="ETH_THB", strategy="m", score=90,
                              decision=SignalDecision.BUY_CANDIDATE, price=D("100")),
        signal_id=1,
    )


def _portfolio(**overrides) -> PortfolioSnapshot:
    kwargs = {
        "allocated_capital": D("50000"), "deployed_capital": D("0"), "gross_exposure": D("0"),
        "open_position_count": 0, "positions_for_symbol": 0,
        "daily": DailyRiskState(trade_date=NOW.date(), mode="paper"),
        "wallet_quote_available": D("50000"),
    }
    kwargs.update(overrides)
    return PortfolioSnapshot(**kwargs)


def _quality() -> MarketQuality:
    return MarketQuality(data_fresh=True, data_age_seconds=5, spread_pct=D("0.05"),
                         quote_volume_24h=D("50000000"), orderbook_liquidity_thb=D("5000000"))


# --- risk manager ------------------------------------------------------------------


def test_drawdown_tier_reduces_size_with_its_own_reason_code(settings):
    assessment = dd.assess(D("4"), DrawdownProtection())  # tier 1, x0.7
    decision = risk_manager.evaluate_entry(
        _proposal(), _portfolio(drawdown=assessment), _quality(), settings, now=NOW
    )
    # budget 500 x 0.7 = 350 THB over a 3% stop => 11,666.67 THB
    assert decision.approved is True
    assert decision.risk_budget_thb == D("350.00")
    assert decision.approved_quote_amount == D("11666.67")
    assert decision.primary_reason_code == RiskReasonCode.REDUCED_DRAWDOWN.value


def test_without_drawdown_the_budget_is_unchanged(settings):
    decision = risk_manager.evaluate_entry(_proposal(), _portfolio(), _quality(), settings, now=NOW)
    assert decision.risk_budget_thb == D("500.00")
    # 3% stop on 15,000 THB risks 450 THB, inside the 500 THB budget.
    assert decision.approved_quote_amount == D("15000.00")
    assert decision.reductions == []
    assert decision.primary_reason_code is None


def test_drawdown_pause_rejects(settings):
    assessment = dd.assess(D("9"), DrawdownProtection())
    decision = risk_manager.evaluate_entry(
        _proposal(), _portfolio(drawdown=assessment), _quality(), settings, now=NOW
    )
    assert decision.approved is False
    assert decision.primary_reason_code == RiskReasonCode.DRAWDOWN_PAUSE.value
    assert decision.checks["drawdown_pause"] is False


@pytest.mark.parametrize(
    ("portfolio_kw", "quality_kw", "code"),
    [
        ({"emergency_stop": True}, {}, RiskReasonCode.EMERGENCY_STOP),
        ({"open_position_count": 2}, {}, RiskReasonCode.MAX_POSITIONS),
        ({"wallet_balance_known": False}, {}, RiskReasonCode.BALANCE_UNKNOWN),
        ({"wallet_quote_available": D("100")}, {}, RiskReasonCode.INSUFFICIENT_BALANCE),
        ({}, {"spread_pct": D("5")}, RiskReasonCode.SPREAD_TOO_WIDE),
        ({}, {"spread_pct": None}, RiskReasonCode.SPREAD_UNKNOWN),
        ({}, {"quote_volume_24h": D("1000")}, RiskReasonCode.INSUFFICIENT_LIQUIDITY),
        ({}, {"data_fresh": False}, RiskReasonCode.STALE_DATA),
        (
            {"daily": DailyRiskState(trade_date=NOW.date(), mode="paper",
                                     realized_net_pnl=D("-500"), daily_loss_limit_hit=True)},
            {}, RiskReasonCode.DAILY_LOSS_LIMIT,
        ),
    ],
)
def test_every_rejection_carries_a_reason_code(settings, portfolio_kw, quality_kw, code):
    quality = _quality()
    for key, value in quality_kw.items():
        setattr(quality, key, value)
    decision = risk_manager.evaluate_entry(
        _proposal(), _portfolio(**portfolio_kw), quality, settings, now=NOW
    )
    assert decision.approved is False
    codes = [r["code"] for r in decision.reasons if r["kind"] == "rejection"]
    assert code.value in codes
    # One structured reason per human-readable rejection, same text.
    assert [r["message"] for r in decision.reasons if r["kind"] == "rejection"] == decision.rejections


def test_rr_below_minimum_has_its_code(settings):
    proposal = _proposal()
    proposal.take_profit_price = D("101")
    decision = risk_manager.evaluate_entry(proposal, _portfolio(), _quality(), settings, now=NOW)
    assert RiskReasonCode.RR_BELOW_MIN.value in [r["code"] for r in decision.reasons]


# --- engine integration (paper) ---------------------------------------------------


@pytest.fixture
def paper_engine(db, session_factory, settings, fake_cache):
    """Engine in paper mode on the LEGACY policy (what these tests exercise).

    Paper defaults to AUTO; AUTO has its own tests in test_adaptive_entry.py.
    """
    from app.runtime.engine import TradingEngine

    settings.paper_policy = PolicyMode.LEGACY
    settings_service.ensure_initialised(db)
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state = BotState.RUNNING.value
    state.reconciliation_required = False
    db.commit()

    market = FakeMarketData()
    market.set_price("ETH_THB", "100")
    return TradingEngine(market_data=market)


async def test_engine_records_an_approved_decision_linked_to_signal(db, paper_engine, settings):
    signal, signal_id = candidate(db, stop="98", target="104")
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.signal_id == signal_id
    assert row.outcome == "APPROVED"
    assert row.settings_version == 1
    assert row.equity == D("50000.00")
    assert row.high_water_mark == D("50000.00")
    assert row.drawdown_pct == D("0")
    assert row.risk_tier == 0
    assert row.signal_score == 90
    assert row.stop_price == D("98")
    assert row.approved_quote == D("15000.00")
    assert row.requested_quote == D("15000.00")
    assert row.policy_mode == "LEGACY"
    assert db.execute(select(Position)).scalars().one().symbol == "ETH_THB"


async def test_engine_drawdown_tier_reduces_the_trade(db, paper_engine, settings):
    state = equity.ensure_state(db, TradingMode.PAPER, settings)
    state.realized_equity = D("48000")  # 4% below the 50,000 high-water mark
    db.commit()

    signal, signal_id = candidate(db, stop="97", target="110")
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REDUCED"
    assert row.primary_reason_code == RiskReasonCode.REDUCED_DRAWDOWN.value
    assert row.risk_tier == 1
    assert row.drawdown_multiplier == D("0.7")
    assert row.risk_budget == D("350.00")
    assert row.approved_quote == D("11666.67")


async def test_engine_drawdown_pause_blocks_entry(db, paper_engine, settings):
    state = equity.ensure_state(db, TradingMode.PAPER, settings)
    state.realized_equity = D("45000")  # 10% drawdown
    db.commit()

    signal, signal_id = candidate(db)
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.DRAWDOWN_PAUSE.value
    assert db.execute(select(Order)).scalars().first() is None
    assert db.get(Signal, signal_id).rejection_reason


async def test_candidates_stopped_before_risk_are_still_recorded(db, paper_engine, settings):
    daily = pnl.get_or_create_daily(db, TradingMode.PAPER)
    daily.consecutive_losses = 3  # advisor recommends zero deployment
    db.commit()

    signal, signal_id = candidate(db)
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.ALLOCATION_EXHAUSTED.value
    assert db.get(Signal, signal_id).rejection_reason.startswith("The Allocation Advisor")
    assert "Allocation ceiling 0.00 THB" in row.reasons[0]["message"]
    assert "currently deployed cost basis" in row.reasons[0]["message"]
    assert row.policy_inputs["allocation_advice"]["remaining_headroom"] == "0.00"
    assert db.execute(select(Order)).scalars().first() is None


async def test_non_thb_candidate_is_rejected_before_sizing(db, paper_engine, settings):
    signal, signal_id = candidate(db, symbol="XRP_USDT")
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.QUOTE_CURRENCY_UNSUPPORTED.value
    assert row.requested_quote is None and row.approved_quote is None
    assert row.policy_inputs["capital_quote_asset"] == "THB"
    assert row.policy_inputs["market_quote_asset"] == "USDT"
    assert row.policy_inputs["decision_details"]["decision_stage"] == "POSITION_SIZING"
    assert row.policy_inputs["decision_details"]["sizing_attempted"] is False
    assert db.execute(select(Order)).scalars().first() is None


async def test_unsupported_quotes_do_not_change_allocation_candidate_inputs(
    db, paper_engine, settings, monkeypatch
):
    """Unsupported quote markets must be invisible to Advisor heuristics.

    In particular, adding USDT candidates must not change candidate count,
    candidate-derived volatility, or the one-candidate allocation multiplier.
    Their own structured rejection decisions must still be retained.
    """
    import app.runtime.engine as engine_module

    daily = pnl.get_or_create_daily(db, TradingMode.PAPER)
    daily.consecutive_losses = settings.max_consecutive_losses
    db.commit()

    thb_indicators = {"15m": {"atr_pct": 1.25}}
    usdt_indicators = {"15m": {"atr_pct": 9.5}}
    thb_signal, thb_id = candidate(db, symbol="ETH_THB", indicators=thb_indicators)
    usdt_one, usdt_one_id = candidate(db, symbol="ETH_USDT", indicators=usdt_indicators)
    usdt_two, usdt_two_id = candidate(db, symbol="XRP_USDT", indicators=usdt_indicators)

    actual_advise = engine_module.capital_allocation_advisor.advise
    calls = []

    def capture_advice(**kwargs):
        advice = actual_advise(**kwargs)
        calls.append(
            {
                "symbols": [signal.symbol for signal in kwargs["signals"]],
                "advice": advice.to_dict(),
            }
        )
        return advice

    monkeypatch.setattr(engine_module.capital_allocation_advisor, "advise", capture_advice)

    await paper_engine._consider_entries(settings, FakeScan([(thb_signal, thb_id)]), {})
    await paper_engine._consider_entries(
        settings,
        FakeScan(
            [
                (thb_signal, thb_id),
                (usdt_one, usdt_one_id),
                (usdt_two, usdt_two_id),
            ]
        ),
        {},
    )

    assert len(calls) == 2
    assert calls[0]["symbols"] == calls[1]["symbols"] == ["ETH_THB"]
    assert calls[0]["advice"] == calls[1]["advice"]
    assert "Only one qualifying opportunity" in " ".join(calls[1]["advice"]["reasoning"])
    assert "median ATR 1.25%" in " ".join(calls[1]["advice"]["reasoning"])

    db.expire_all()
    unsupported = db.execute(
        select(RiskDecision).where(
            RiskDecision.signal_id.in_([usdt_one_id, usdt_two_id])
        )
    ).scalars().all()
    assert len(unsupported) == 2
    assert all(
        row.primary_reason_code == RiskReasonCode.QUOTE_CURRENCY_UNSUPPORTED.value
        for row in unsupported
    )
    assert all(row.requested_quote is None and row.approved_quote is None for row in unsupported)


async def test_candidate_without_stop_is_recorded_not_traded(db, paper_engine, settings):
    signal, signal_id = candidate(db, stop=None, target=None)
    await paper_engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.primary_reason_code == RiskReasonCode.STOP_INVALID.value
    assert db.execute(select(Order)).scalars().first() is None
