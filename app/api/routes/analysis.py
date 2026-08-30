"""Allocation advice, target feasibility, the target calculator and system insight.

Everything here is advisory and simulation-only. Nothing in this module can
place, modify or cancel an order.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser, DbSession
from app.core.enums import SignalDecision
from app.services import pnl, settings_service
from app.services import scanner as scanner_module
from app.services.allocation import capital_allocation_advisor
from app.services.execution.factory import effective_mode
from app.services.fees import FeeModel
from app.services.strategy.base import StrategySignal
from app.services.target_feasibility import FeasibilityInputs, analyse

router = APIRouter(tags=["analysis"])


class TargetCalculatorRequest(BaseModel):
    """Pure simulation inputs. This endpoint NEVER touches live configuration."""

    capital_thb: Decimal = Field(gt=0, le=Decimal("1000000000"))
    daily_target_thb: Decimal = Field(ge=0, le=Decimal("100000000"))
    trades_per_day: int = Field(default=3, ge=1, le=200)
    expected_win_move_pct: Decimal = Field(default=Decimal("1.5"), gt=0, le=Decimal("100"))
    stop_loss_pct: Decimal = Field(default=Decimal("1.0"), gt=0, le=Decimal("100"))
    expected_win_rate_pct: Decimal = Field(default=Decimal("50"), ge=0, le=100)
    trading_fee_rate: Decimal = Field(default=Decimal("0.0025"), ge=0, le=Decimal("0.05"))
    estimated_slippage_rate: Decimal = Field(default=Decimal("0.001"), ge=0, le=Decimal("0.05"))
    position_size_thb: Decimal | None = Field(default=None, gt=0)
    server_monthly_cost_thb: Decimal = Field(default=Decimal("600"), ge=0)


@router.get("/allocation/advice")
def allocation_advice(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """What the advisor currently recommends deploying, and why."""
    from app.runtime.engine import engine
    from app.services.order_manager import count_open_positions

    mode = effective_mode()
    cfg = settings_service.load(db)
    daily = pnl.daily_state(db, mode)
    deployed = pnl.deployed_capital(db, mode)

    latest = scanner_module.latest_signal_per_symbol(db)
    signals = [
        StrategySignal(
            symbol=row.symbol,
            strategy=row.strategy,
            score=row.score,
            decision=SignalDecision(row.decision),
            reasons=row.reasons or [],
            risks=row.risks or [],
            indicators=row.indicators or {},
            price=row.price,
        )
        for row in latest
    ]
    regime_label = engine.scanner.compute_regime(db)

    advice = capital_allocation_advisor.advise(
        settings=cfg,
        signals=signals,
        currently_deployed=deployed,
        open_position_count=count_open_positions(db, mode),
        daily=daily,
        regime=regime_label,
        wallet_balance_known=True,
    )
    return {
        "advice": advice.to_dict(),
        "regime": {"label": regime_label.label, "detail": regime_label.detail},
        "note": (
            "This is advice, not authorisation. The risk manager independently approves, "
            "reduces or rejects every trade regardless of what is recommended here."
        ),
    }


@router.get("/target/feasibility")
def target_feasibility(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Feasibility of the *currently configured* daily milestone."""
    mode = effective_mode()
    cfg = settings_service.load(db)
    metrics = pnl.performance_metrics(db, mode, days=30, settings=cfg)

    historical_win_rate = Decimal(metrics["win_rate_pct"]) if metrics["trades"] else None
    historical_expectancy = Decimal(metrics["expectancy"]) if metrics["trades"] else None

    result = analyse(
        FeasibilityInputs(
            capital_thb=cfg.allocated_capital_thb,
            daily_target_thb=cfg.daily_profit_milestone_thb,
            trades_per_day=min(cfg.max_trades_per_day, 5),
            expected_win_move_pct=cfg.take_profit.target_pct,
            stop_loss_pct=cfg.stop_loss.percent,
            fee_rate=cfg.trading_fee_rate,
            slippage_rate=cfg.estimated_slippage_rate,
            position_size_thb=cfg.default_position_thb,
            max_risk_per_trade_pct=cfg.max_risk_per_trade_pct,
            server_monthly_cost_thb=cfg.server_monthly_cost_thb,
            historical_win_rate_pct=historical_win_rate,
            historical_expectancy_thb=historical_expectancy,
        )
    )
    return {
        "feasibility": result.to_dict(),
        "based_on": {
            "allocated_capital_thb": str(cfg.allocated_capital_thb),
            "daily_milestone_thb": str(cfg.daily_profit_milestone_thb),
            "historical_trades_30d": metrics["trades"],
            "historical_win_rate_pct": metrics["win_rate_pct"],
            "historical_expectancy_thb": metrics["expectancy"],
        },
    }


@router.post("/target/calculator")
def target_calculator(payload: TargetCalculatorRequest, _user: CurrentUser) -> dict[str, Any]:
    """Hypothetical scenario analysis. Changes nothing and trades nothing."""
    fee_model = FeeModel(
        fee_rate=payload.trading_fee_rate, slippage_rate=payload.estimated_slippage_rate
    )
    result = analyse(
        FeasibilityInputs(
            capital_thb=payload.capital_thb,
            daily_target_thb=payload.daily_target_thb,
            trades_per_day=payload.trades_per_day,
            expected_win_move_pct=payload.expected_win_move_pct,
            stop_loss_pct=payload.stop_loss_pct,
            expected_win_rate_pct=payload.expected_win_rate_pct,
            fee_rate=payload.trading_fee_rate,
            slippage_rate=payload.estimated_slippage_rate,
            position_size_thb=payload.position_size_thb,
            server_monthly_cost_thb=payload.server_monthly_cost_thb,
        )
    )
    return {
        "simulation_only": True,
        "inputs": payload.model_dump(mode="json"),
        "results": result.to_dict(),
        "cost_model": {
            "round_trip_cost_pct": str(fee_model.breakeven_move_pct()),
            "fee_rate": str(payload.trading_fee_rate),
            "slippage_rate": str(payload.estimated_slippage_rate),
        },
    }


@router.get("/insight")
def system_insight(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """The "Bot Insight" panel: current assessment in explicitly hedged language."""
    from app.runtime.engine import engine
    from app.services.order_manager import count_open_positions
    from app.services.position_sizing import size_position

    mode = effective_mode()
    cfg = settings_service.load(db)
    daily = pnl.daily_state(db, mode)
    deployed = pnl.deployed_capital(db, mode)
    regime = engine.scanner.compute_regime(db)
    latest = scanner_module.latest_signal_per_symbol(db)

    best = latest[0] if latest else None
    suggestion: dict[str, Any] | None = None
    if best is not None and best.price and best.suggested_stop:
        sizing = size_position(
            cfg,
            score=best.score,
            entry_price=best.price,
            stop_price=best.suggested_stop,
            available_capital=max(Decimal("0"), cfg.allocated_capital_thb - deployed),
        )
        fee_model = FeeModel(
            fee_rate=cfg.trading_fee_rate, slippage_rate=cfg.estimated_slippage_rate
        )
        risk = (best.price - best.suggested_stop) / best.price * sizing.quote_amount
        reward = (
            (best.suggested_take_profit - best.price) / best.price * sizing.quote_amount
            if best.suggested_take_profit
            else None
        )
        suggestion = {
            "symbol": best.symbol,
            "current_signal_score": best.score,
            "signal": best.decision,
            "potential_entry": str(best.price),
            "potential_stop": str(best.suggested_stop),
            "potential_target": (
                str(best.suggested_take_profit) if best.suggested_take_profit else None
            ),
            "suggested_position_thb": str(sizing.quote_amount),
            "sizing_reasoning": sizing.reasoning,
            "estimated_risk_thb": str(risk),
            "estimated_reward_thb": str(reward) if reward is not None else None,
            "estimated_round_trip_fees_thb": str(fee_model.fee_on(sizing.quote_amount) * 2),
            "reward_risk": str(best.reward_risk) if best.reward_risk else None,
            "reasons": best.reasons,
            "risks": best.risks,
        }

    advice = capital_allocation_advisor.advise(
        settings=cfg,
        signals=[
            StrategySignal(
                symbol=r.symbol, strategy=r.strategy, score=r.score,
                decision=SignalDecision(r.decision), indicators=r.indicators or {}, price=r.price,
            )
            for r in latest
        ],
        currently_deployed=deployed,
        open_position_count=count_open_positions(db, mode),
        daily=daily,
        regime=regime,
    )

    return {
        "market_regime": {"label": regime.label, "detail": regime.detail},
        "best_opportunity": suggestion,
        "allocation": advice.to_dict(),
        "decision_status": (
            "WAITING — no market currently meets the entry criteria."
            if not any(r.decision == SignalDecision.BUY_CANDIDATE.value for r in latest)
            else "CANDIDATE(S) PRESENT — subject to independent risk authorisation."
        ),
        "language_note": (
            "All figures are current signal readings and estimates, not predictions. "
            "No outcome is guaranteed."
        ),
    }
