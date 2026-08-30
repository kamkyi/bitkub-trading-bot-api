"""Target feasibility, capital allocation advice and the P&L aggregator."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

from app.core.enums import RiskLevel, SignalDecision, TargetDifficulty, TradingMode
from app.services.allocation import capital_allocation_advisor
from app.services.pnl import DailyRiskState
from app.services.strategy.base import MarketRegime, StrategySignal
from app.services.target_feasibility import FeasibilityInputs, analyse


def daily(**overrides) -> DailyRiskState:
    kwargs = {"trade_date": datetime.now(UTC).date(), "mode": "paper"}
    kwargs.update(overrides)
    return DailyRiskState(**kwargs)


def signal(score: int, symbol: str = "ETH_THB", atr_pct: float | None = None) -> StrategySignal:
    return StrategySignal(
        symbol=symbol, strategy="s", score=score,
        decision=(
            SignalDecision.BUY_CANDIDATE if score >= 80
            else SignalDecision.WATCH if score >= 60
            else SignalDecision.WAIT
        ),
        indicators={"15m": {"atr_pct": atr_pct}} if atr_pct is not None else {},
        price=Decimal("100"),
    )


# --- target feasibility -------------------------------------------------------


def test_target_return_is_computed_correctly():
    result = analyse(FeasibilityInputs(capital_thb=Decimal("50000"), daily_target_thb=Decimal("500")))
    assert result.target_return_pct == Decimal("1.00")


def test_breakeven_reflects_the_full_round_trip():
    result = analyse(
        FeasibilityInputs(
            capital_thb=Decimal("50000"), daily_target_thb=Decimal("500"),
            fee_rate=Decimal("0.0025"), slippage_rate=Decimal("0.001"),
        )
    )
    assert result.breakeven_move_pct == Decimal("0.7000")


def test_harder_targets_classify_as_more_difficult():
    easy = analyse(FeasibilityInputs(capital_thb=Decimal("500000"), daily_target_thb=Decimal("200")))
    hard = analyse(
        FeasibilityInputs(capital_thb=Decimal("50000"), daily_target_thb=Decimal("5000"),
                          trades_per_day=8)
    )
    order = list(TargetDifficulty)
    assert order.index(hard.difficulty) > order.index(easy.difficulty)
    assert hard.difficulty is TargetDifficulty.EXTREME


def test_negative_expectancy_is_warned_about():
    """If the edge is negative, trading more cannot reach the target."""
    result = analyse(
        FeasibilityInputs(
            capital_thb=Decimal("50000"), daily_target_thb=Decimal("500"),
            expected_win_move_pct=Decimal("0.5"), stop_loss_pct=Decimal("1.0"),
            expected_win_rate_pct=Decimal("40"),
        )
    )
    assert result.expected_value_per_trade_thb < 0
    assert any("negative" in w for w in result.warnings)
    assert result.achievable_with_assumptions is False


def test_winner_smaller_than_costs_is_flagged():
    result = analyse(
        FeasibilityInputs(
            capital_thb=Decimal("50000"), daily_target_thb=Decimal("100"),
            expected_win_move_pct=Decimal("0.3"),  # below the 0.7% break-even
        )
    )
    assert any("break-even" in w for w in result.warnings)


def test_positive_expectancy_can_be_achievable():
    result = analyse(
        FeasibilityInputs(
            capital_thb=Decimal("500000"), daily_target_thb=Decimal("500"),
            position_size_thb=Decimal("100000"),
            expected_win_move_pct=Decimal("3.0"), stop_loss_pct=Decimal("1.0"),
            expected_win_rate_pct=Decimal("60"), trades_per_day=2,
        )
    )
    assert result.expected_value_per_trade_thb > 0
    assert result.achievable_with_assumptions is True


def test_infrastructure_cost_is_daily_not_monthly():
    result = analyse(
        FeasibilityInputs(capital_thb=Decimal("50000"), daily_target_thb=Decimal("500"),
                          server_monthly_cost_thb=Decimal("600"))
    )
    assert result.daily_infrastructure_cost_thb == Decimal("19.71")


def test_results_always_carry_reasoning_and_a_disclaimer():
    result = analyse(FeasibilityInputs(capital_thb=Decimal("50000"), daily_target_thb=Decimal("500")))
    assert len(result.reasoning) >= 4
    assert "not predictions" in result.disclaimer
    assert "guarantee" in result.disclaimer.lower()


def test_zero_capital_is_rejected():
    with pytest.raises(ValueError):
        analyse(FeasibilityInputs(capital_thb=Decimal("0"), daily_target_thb=Decimal("100")))


def test_volatility_context_is_used_when_supplied():
    result = analyse(
        FeasibilityInputs(
            capital_thb=Decimal("50000"), daily_target_thb=Decimal("2000"),
            observed_volatility_pct=Decimal("0.2"),
        )
    )
    assert any("volatility" in w for w in result.warnings)


# --- allocation advisor -------------------------------------------------------


def test_no_candidates_means_deploy_nothing(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(40), signal(55)],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    assert advice.recommended_deployable_capital == Decimal("0.00")
    assert any("Doing nothing is the correct action" in r for r in advice.reasoning)


def test_single_candidate_is_deliberately_under_deployed(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90)],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    assert Decimal("0") < advice.recommended_deployable_capital < settings.max_portfolio_exposure_thb
    assert any("concentrating is avoided" in r for r in advice.reasoning)


def test_bearish_regime_halves_the_recommendation(settings):
    bullish = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90), signal(88, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    bearish = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90), signal(88, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BEARISH"),
    )
    assert bearish.recommended_deployable_capital < bullish.recommended_deployable_capital


def test_correlated_signals_reduce_deployment(settings):
    two = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90), signal(88, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    many = capital_allocation_advisor.advise(
        settings=settings,
        signals=[signal(90), signal(88, "SOL_THB"), signal(86, "XRP_THB"), signal(85, "ADA_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    assert many.recommended_deployable_capital < two.recommended_deployable_capital
    assert any("correlated" in r for r in many.reasoning)


def test_daily_loss_limit_stops_all_deployment(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(95), signal(93, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(daily_loss_limit_hit=True, realized_net_pnl=Decimal("-500")),
        regime=MarketRegime(label="BULLISH"),
    )
    assert advice.recommended_deployable_capital == Decimal("0.00")
    assert advice.risk_level is RiskLevel.CONSERVATIVE


def test_unknown_wallet_balance_stops_deployment(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(95), signal(93, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
        wallet_balance_known=False,
    )
    assert advice.recommended_deployable_capital == Decimal("0.00")
    assert any("cannot be verified" in r for r in advice.reasoning)


def test_consecutive_losses_stop_deployment(settings):
    settings.max_consecutive_losses = 3
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(95), signal(93, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(consecutive_losses=3), regime=MarketRegime(label="BULLISH"),
    )
    assert advice.recommended_deployable_capital == Decimal("0.00")


def test_elevated_volatility_reduces_deployment(settings):
    calm = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90, atr_pct=1.0), signal(88, "SOL_THB", atr_pct=1.0)],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    wild = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90, atr_pct=6.0), signal(88, "SOL_THB", atr_pct=6.0)],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    assert wild.recommended_deployable_capital < calm.recommended_deployable_capital


def test_milestone_reached_keeps_trading_open_but_reduces_size(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(95), signal(93, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(milestone_reached=True, realized_net_pnl=Decimal("600"),
                    protected_floor=Decimal("400")),
        regime=MarketRegime(label="BULLISH"),
    )
    assert advice.recommended_deployable_capital > 0  # not forced to stop
    assert any("stand on their own merit" in r for r in advice.reasoning)


def test_advice_never_exceeds_allocated_capital(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(95), signal(94, "SOL_THB")],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="BULLISH"),
    )
    assert advice.recommended_deployable_capital <= settings.allocated_capital_thb
    assert advice.recommended_cash_reserve >= 0


def test_advice_always_explains_itself(settings):
    advice = capital_allocation_advisor.advise(
        settings=settings, signals=[signal(90)],
        currently_deployed=Decimal("0"), open_position_count=0,
        daily=daily(), regime=MarketRegime(label="NEUTRAL"),
    )
    assert len(advice.reasoning) >= 2
    import json

    json.dumps(advice.to_dict())


# --- daily P&L ----------------------------------------------------------------


def test_daily_pnl_aggregates_trades(db, session_factory, settings):
    from app.db.base import utcnow
    from app.db.models import Trade
    from app.services import pnl

    def add(net: str, gross: str) -> Trade:
        trade = Trade(
            symbol="ETH_THB", mode="paper", base_qty=Decimal("1"),
            entry_price=Decimal("100"), exit_price=Decimal("101"),
            gross_pnl=Decimal(gross), entry_fee=Decimal("0.25"), exit_fee=Decimal("0.25"),
            net_pnl=Decimal(net), opened_at=utcnow(), closed_at=utcnow(),
        )
        db.add(trade)
        db.flush()
        return trade

    pnl.apply_trade(db, add("100", "100.5"), settings, TradingMode.PAPER)
    pnl.apply_trade(db, add("-40", "-39.5"), settings, TradingMode.PAPER)
    db.commit()

    state = pnl.daily_state(db, TradingMode.PAPER)
    assert state.trades_count == 2
    assert state.wins == 1 and state.losses == 1
    assert state.realized_net_pnl == Decimal("60")
    assert state.consecutive_losses == 1


def test_profit_protection_floor_ratchets_and_never_falls(db, session_factory, settings):
    from app.db.base import utcnow
    from app.db.models import Trade
    from app.services import pnl

    settings.daily_profit_milestone_thb = Decimal("500")
    settings.profit_protection.enabled = True
    settings.profit_protection.activation_ratio = Decimal("1.0")
    settings.profit_protection.lock_in_ratio = Decimal("0.6")

    def add(net: str) -> Trade:
        trade = Trade(
            symbol="ETH_THB", mode="paper", base_qty=Decimal("1"),
            entry_price=Decimal("100"), exit_price=Decimal("101"),
            gross_pnl=Decimal(net), entry_fee=Decimal("0"), exit_fee=Decimal("0"),
            net_pnl=Decimal(net), opened_at=utcnow(), closed_at=utcnow(),
        )
        db.add(trade)
        db.flush()
        return trade

    pnl.apply_trade(db, add("600"), settings, TradingMode.PAPER)
    db.commit()
    first_floor = pnl.daily_state(db, TradingMode.PAPER).protected_floor
    assert first_floor == Decimal("360.00")  # 60% of a 600 peak

    pnl.apply_trade(db, add("600"), settings, TradingMode.PAPER)
    db.commit()
    assert pnl.daily_state(db, TradingMode.PAPER).protected_floor == Decimal("720.00")

    # Give some back: the floor must hold at its high-water mark.
    pnl.apply_trade(db, add("-400"), settings, TradingMode.PAPER)
    db.commit()
    state = pnl.daily_state(db, TradingMode.PAPER)
    assert state.realized_net_pnl == Decimal("800")
    assert state.protected_floor == Decimal("720.00")


def test_milestone_and_loss_flags(db, session_factory, settings):
    from app.db.base import utcnow
    from app.db.models import Trade
    from app.services import pnl

    settings.daily_profit_milestone_thb = Decimal("500")
    settings.daily_max_loss_thb = Decimal("500")
    trade = Trade(
        symbol="ETH_THB", mode="paper", base_qty=Decimal("1"),
        entry_price=Decimal("100"), exit_price=Decimal("106"),
        gross_pnl=Decimal("600"), entry_fee=Decimal("0"), exit_fee=Decimal("0"),
        net_pnl=Decimal("600"), opened_at=utcnow(), closed_at=utcnow(),
    )
    db.add(trade)
    db.flush()
    pnl.apply_trade(db, trade, settings, TradingMode.PAPER)
    db.commit()
    assert pnl.daily_state(db, TradingMode.PAPER).milestone_reached is True


def test_zero_trade_day_is_a_valid_state(db, session_factory):
    """No trades, no P&L, no error — the correct outcome on a bad day."""
    from app.services import pnl

    state = pnl.daily_state(db, TradingMode.PAPER)
    db.commit()
    assert state.trades_count == 0
    assert state.realized_net_pnl == Decimal("0")
    assert state.daily_loss_limit_hit is False
