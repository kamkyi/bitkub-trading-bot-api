"""AUTO/MANUAL entry flow and fee-inclusive risk sizing — deterministic values."""

from __future__ import annotations

from decimal import Decimal

import pytest
from sqlalchemy import select

from app.core.enums import BotState, PolicyMode, RiskReasonCode, TradingMode
from app.db.models import Position, RiskDecision
from app.schemas.trading_settings import DrawdownProtection, TradingSettings
from app.services import bot_state, settings_service
from app.services.execution.paper import PaperOrderExecutionService
from app.services.risk_policy.drawdown import assess
from app.services.risk_policy.entry import EntryInputs, plan_entry
from app.services.risk_policy.sizing import loss_model, risk_sized_order
from tests.engine_fakes import FakeMarketData, FakeScan, auto_indicators, candidate

D = Decimal


@pytest.fixture
def s() -> TradingSettings:
    return TradingSettings(
        allocated_capital_thb=D("50000"), max_bot_capital_thb=D("50000"),
        default_position_thb=D("10000"), min_position_thb=D("500"), max_position_thb=D("15000"),
        max_risk_per_trade_pct=D("1.0"), daily_max_loss_thb=D("500"), trading_enabled=True,
    )


def inputs(**overrides) -> EntryInputs:
    base = {
        "symbol": "ETH_THB", "reference": D("100"), "data_fresh": True, "spread_pct": D("0.05"),
        "change_24h_pct": D("1"), "atr": 1.1, "atr_ratio_100": 1.0, "wick_ratio_20": 0.5,
        "atr_age_seconds": 30, "support_15m": None, "resistance_1h": None,
        "momentum_pct_3_5m": 0.2, "atr_pct_5m": 0.5, "btc_regime": "BULLISH", "btc_momentum_pct": 0.8,
        "drawdown": assess(D("0"), DrawdownProtection()), "basis_value": D("50000"),
        "remaining_daily_loss_budget": D("500"), "caps": {"max_position": D("50000")},
        "exchange_min_order_thb": D("10"),
    }
    base.update(overrides)
    return EntryInputs(**base)


# --- fee-inclusive loss model --------------------------------------------------------


def test_loss_model_worked_example():
    lm = loss_model(reference=D("100"), stop=D("97.30"), fee_rate=D("0.0025"), slippage_rate=D("0.001"),
                    stop_slippage_multiplier=D("2"), spread_pct=D("0.1"))
    assert lm.entry_fill == D("100.1500")        # 100 x (1 + 0.1% slip + 0.05% half-spread)
    assert lm.stop_fill == D("97.10540")         # 97.30 x (1 - 0.2%)
    assert lm.loss_per_unit == D("3.537738500")  # 3.0446 distance + 0.4931385 fees


def test_fees_and_slippage_are_inside_max_loss():
    r = risk_sized_order(
        reference=D("100"), stop=D("97.30"), spread_pct=D("0.1"), fee_rate=D("0.0025"),
        slippage_rate=D("0.001"), stop_slippage_multiplier=D("2"), basis_value=D("50000"),
        base_risk_pct=D("1.0"), drawdown_multiplier=D("1"), volatility_multiplier=D("1"),
        btc_multiplier=D("1"), remaining_daily_loss_budget=D("500"), caps={"max_position": D("15000")},
        min_position_thb=D("500"), exchange_min_order_thb=D("10"),
    )
    assert r.ok and r.notional == D("14154.52")
    assert r.expected_max_loss <= D("500")
    assert r.expected_max_loss > D("499.99")
    # Legacy would take 15,000 here and report 405 THB at risk; the true
    # fee-inclusive loss of that legacy size is ~530 THB.
    legacy_true_loss = D("15000") / D("100.15") * D("3.5377385")
    assert legacy_true_loss > D("529")


def test_rounding_never_rounds_up():
    r = risk_sized_order(
        reference=D("100"), stop=D("99"), spread_pct=D("0"), fee_rate=D("0"), slippage_rate=D("0"),
        stop_slippage_multiplier=D("1"), basis_value=D("33333"), base_risk_pct=D("1"),
        drawdown_multiplier=D("1"), volatility_multiplier=D("1"), btc_multiplier=D("1"),
        remaining_daily_loss_budget=D("1000"), caps={}, min_position_thb=D("1"),
        exchange_min_order_thb=D("1"),
    )
    assert r.notional == D("33333.00")
    assert r.expected_max_loss <= r.risk_budget


def test_too_small_after_limits_is_rejected_not_rounded_up():
    r = risk_sized_order(
        reference=D("100"), stop=D("97"), spread_pct=D("0.05"), fee_rate=D("0.0025"),
        slippage_rate=D("0.001"), stop_slippage_multiplier=D("2"), basis_value=D("50000"),
        base_risk_pct=D("1.0"), drawdown_multiplier=D("0.4"), volatility_multiplier=D("0.7"),
        btc_multiplier=D("0.5"), remaining_daily_loss_budget=D("500"),
        caps={"wallet_after_fee": D("300")}, min_position_thb=D("500"), exchange_min_order_thb=D("10"),
    )
    assert r.ok is False and r.reject_code is RiskReasonCode.BELOW_MIN_POSITION


def test_below_exchange_minimum_is_rejected():
    r = risk_sized_order(
        reference=D("100"), stop=D("97"), spread_pct=D("0.05"), fee_rate=D("0.0025"),
        slippage_rate=D("0.001"), stop_slippage_multiplier=D("2"), basis_value=D("50000"),
        base_risk_pct=D("1.0"), drawdown_multiplier=D("1"), volatility_multiplier=D("1"),
        btc_multiplier=D("1"), remaining_daily_loss_budget=D("500"), caps={"wallet_after_fee": D("5")},
        min_position_thb=D("1"), exchange_min_order_thb=D("10"),
    )
    assert r.reject_code is RiskReasonCode.BELOW_EXCHANGE_MINIMUM


def test_unknown_spread_is_no_trade():
    r = risk_sized_order(
        reference=D("100"), stop=D("97"), spread_pct=None, fee_rate=D("0.0025"),
        slippage_rate=D("0.001"), stop_slippage_multiplier=D("2"), basis_value=D("50000"),
        base_risk_pct=D("1.0"), drawdown_multiplier=D("1"), volatility_multiplier=D("1"),
        btc_multiplier=D("1"), remaining_daily_loss_budget=D("500"), caps={},
        min_position_thb=D("500"), exchange_min_order_thb=D("10"),
    )
    assert r.reject_code is RiskReasonCode.SPREAD_UNKNOWN


def test_multiplier_above_one_is_refused():
    r = risk_sized_order(
        reference=D("100"), stop=D("97"), spread_pct=D("0.05"), fee_rate=D("0.0025"),
        slippage_rate=D("0.001"), stop_slippage_multiplier=D("2"), basis_value=D("50000"),
        base_risk_pct=D("1.0"), drawdown_multiplier=D("1.5"), volatility_multiplier=D("1"),
        btc_multiplier=D("1"), remaining_daily_loss_budget=D("500"), caps={},
        min_position_thb=D("500"), exchange_min_order_thb=D("10"),
    )
    assert r.ok is False


# --- AUTO entry plan -------------------------------------------------------------------


def test_auto_normal_plan(s):
    plan = plan_entry(PolicyMode.AUTO, inputs(), s)
    assert plan.ok and plan.regime == "NORMAL"
    assert plan.stop == D("98.02")                 # 1.8 x ATR 1.1
    assert plan.sizing.notional == D("17905.60")   # 500 / 2.7959124 x 100.125
    assert plan.sizing.expected_max_loss <= D("500")
    assert plan.sizing.effective_risk_pct == D("1.000")


def test_wider_stop_produces_smaller_size_not_larger_loss(s):
    normal = plan_entry(PolicyMode.AUTO, inputs(), s)
    high = plan_entry(PolicyMode.AUTO, inputs(atr=2.5), s)
    assert high.regime == "HIGH" and high.stop == D("94.50")  # 2.2 x ATR 2.5
    assert high.sizing.notional == D("5562.42")
    assert high.sizing.notional < normal.sizing.notional
    assert high.sizing.risk_budget == D("350.000")           # x0.7 for HIGH volatility
    assert high.sizing.expected_max_loss <= high.sizing.risk_budget


def test_tighter_stop_larger_size_but_capped(s):
    plan = plan_entry(PolicyMode.AUTO, inputs(caps={"max_position": D("15000")}), s)
    assert plan.sizing.notional == D("15000.00")
    assert plan.sizing.binding_limit == "max_position"
    assert plan.sizing.expected_max_loss < D("420")


def test_drawdown_and_btc_multipliers_stack_downward_only(s):
    dd = plan_entry(PolicyMode.AUTO, inputs(drawdown=assess(D("4"), DrawdownProtection())), s)
    bear = plan_entry(PolicyMode.AUTO, inputs(btc_regime="BEARISH", btc_momentum_pct=-1.0), s)
    assert dd.sizing.risk_budget == D("350.000") and dd.sizing.notional == D("12533.92")
    assert bear.sizing.risk_budget == D("250.0000") and bear.sizing.notional == D("8952.80")


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"data_fresh": False}, RiskReasonCode.STALE_DATA),
        ({"reference": None}, RiskReasonCode.STALE_DATA),
        ({"btc_regime": "BEARISH", "btc_momentum_pct": -4.0}, RiskReasonCode.BTC_CRASH),
        ({"btc_momentum_pct": None}, RiskReasonCode.BTC_REGIME_UNKNOWN),
        ({"atr": None}, RiskReasonCode.ATR_UNAVAILABLE),
        ({"atr_age_seconds": 5000}, RiskReasonCode.ATR_STALE),
        ({"atr": 4.5}, RiskReasonCode.EXTREME_VOLATILITY),
        ({"atr_ratio_100": 2.5}, RiskReasonCode.EXTREME_VOLATILITY),
        ({"momentum_pct_3_5m": 3.0}, RiskReasonCode.ABNORMAL_PUMP),
        ({"change_24h_pct": D("60")}, RiskReasonCode.ABNORMAL_PUMP),
        ({"resistance_1h": 100.5}, RiskReasonCode.RESISTANCE_TOO_CLOSE),
        ({"atr": 3.0}, RiskReasonCode.STOP_TOO_WIDE),  # HIGH: 2.2 x 3% = 6.6% > 6%
        ({"drawdown": assess(D("9"), DrawdownProtection())}, RiskReasonCode.DRAWDOWN_PAUSE),
        ({"remaining_daily_loss_budget": D("0")}, RiskReasonCode.DAILY_RISK_BUDGET),
        ({"spread_pct": None}, RiskReasonCode.SPREAD_UNKNOWN),
    ],
)
def test_every_uncertain_or_unsafe_input_means_no_trade(s, overrides, code):
    plan = plan_entry(PolicyMode.AUTO, inputs(**overrides), s)
    assert plan.ok is False
    assert plan.reject_code is code


def test_structure_stop_used_in_auto(s):
    plan = plan_entry(PolicyMode.AUTO, inputs(support_15m=98.6), s)
    assert plan.stop_method == "STRUCTURE"
    assert plan.stop == D("98.325")  # 98.6 - 0.25 x 1.1


def test_manual_policy_uses_operator_multipliers(s):
    s.manual_policy.atr_stop_multiplier = D("2.5")
    plan = plan_entry(PolicyMode.MANUAL, inputs(), s)
    assert plan.ok and plan.stop == D("97.25")  # 2.5 x 1.1
    assert plan.profile.name == "MANUAL_NORMAL"


def test_plan_explains_itself(s):
    plan = plan_entry(PolicyMode.AUTO, inputs(), s)
    assert plan.version == "atr-auto-v2-net-profit-trail"
    for key in ("btc", "volatility", "pump", "stop", "reward_risk", "sizing"):
        assert key in plan.inputs
    assert any("Effective risk" in r for r in plan.reasons)


# --- engine: AUTO in paper, LEGACY in live -------------------------------------------


@pytest.fixture
def engine_factory(db, session_factory, settings, fake_cache):
    from app.runtime.engine import TradingEngine

    settings_service.ensure_initialised(db)
    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state = BotState.RUNNING.value
    state.reconciliation_required = False
    db.commit()

    def build() -> TradingEngine:
        market = FakeMarketData()
        market.set_price("ETH_THB", "100")
        return TradingEngine(market_data=market)

    return build


async def test_paper_auto_entry_records_full_explanation(db, engine_factory, settings):
    assert settings.paper_policy is PolicyMode.AUTO  # the paper default
    engine = engine_factory()
    signal, signal_id = candidate(db, indicators=auto_indicators(resistance=106.0))
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome in {"APPROVED", "REDUCED"}
    assert row.policy_mode == "AUTO"
    assert row.policy_version == "atr-auto-v2-net-profit-trail"
    assert row.volatility_regime == "NORMAL"
    assert row.atr_stop_multiplier == D("1.8")
    assert row.stop_price == D("98.02")
    assert row.stop_method == "ATR"
    assert row.effective_risk_pct == D("1.000")
    assert row.expected_max_loss <= row.risk_budget
    assert row.policy_profile["name"] == "AUTO_NORMAL"
    assert "volatility" in row.policy_inputs and "sizing" in row.policy_inputs
    assert row.approved_quote == D("15000.00")  # capped by max position
    assert db.execute(select(Position)).scalars().one().stop_price == D("98.02")


async def test_paper_auto_rejection_is_recorded_with_its_reason(db, engine_factory, settings):
    engine = engine_factory()
    signal, signal_id = candidate(db, indicators=auto_indicators(mom3_5m=4.0))  # pump
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.ABNORMAL_PUMP.value
    assert row.policy_mode == "AUTO"
    assert row.requested_quote is None and row.approved_quote is None
    assert row.policy_inputs["decision_details"]["decision_stage"] == "STRATEGY"
    assert row.policy_inputs["decision_details"]["sizing_attempted"] is False
    assert db.execute(select(Position)).scalars().first() is None


async def test_paper_auto_sizing_rejection_has_no_synthetic_zero(db, engine_factory, settings):
    settings.max_risk_per_trade_pct = D("0.01")
    engine = engine_factory()
    signal, signal_id = candidate(db, indicators=auto_indicators(resistance=106.0))
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.BELOW_MIN_POSITION.value
    assert row.requested_quote is None and row.approved_quote is None
    assert row.policy_inputs["decision_details"]["decision_stage"] == "POSITION_SIZING"
    assert row.policy_inputs["decision_details"]["sizing_attempted"] is True


async def test_live_stays_legacy_even_if_setting_says_auto(db, engine_factory, settings):
    """Without ADAPTIVE_POLICY_LIVE_ALLOWED, LIVE resolves to LEGACY."""
    settings.live_policy = PolicyMode.AUTO
    engine = engine_factory()
    engine._mode = TradingMode.LIVE  # policy resolution only; executor is still paper
    signal, signal_id = candidate(db, stop="98", target="104")
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.policy_mode == "LEGACY"


async def test_legacy_gates_are_advisory_by_default(db, engine_factory, settings):
    settings.paper_policy = PolicyMode.LEGACY
    engine = engine_factory()
    signal, signal_id = candidate(db, stop="98", target="104", indicators=auto_indicators(mom3_5m=4.0))
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "APPROVED"  # legacy behaviour unchanged
    advisory = [r for r in row.reasons if r["kind"] == "warning" and r["code"] == "ABNORMAL_PUMP"]
    assert advisory and "would have been vetoed" in advisory[0]["message"]


async def test_legacy_gates_can_be_enforced_by_opt_in(db, engine_factory, settings):
    settings.paper_policy = PolicyMode.LEGACY
    settings.legacy_enforce_entry_gates = True
    engine = engine_factory()
    signal, signal_id = candidate(db, stop="98", target="104", indicators=auto_indicators(mom3_5m=4.0))
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.outcome == "REJECTED"
    assert row.primary_reason_code == RiskReasonCode.ABNORMAL_PUMP.value


async def test_legacy_records_true_fee_inclusive_loss_without_changing_size(db, engine_factory, settings):
    settings.paper_policy = PolicyMode.LEGACY
    engine = engine_factory()
    signal, signal_id = candidate(db, stop="98", target="104")
    await engine._consider_entries(settings, FakeScan([(signal, signal_id)]), {})

    db.expire_all()
    row = db.execute(select(RiskDecision)).scalars().one()
    assert row.approved_quote == D("15000.00")      # legacy size unchanged
    assert row.expected_max_loss > D("300")         # true loss > the 2% stop distance alone
    assert row.estimated_fees is not None and row.estimated_slippage is not None
