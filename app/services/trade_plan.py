"""Trade Plan view: what protects this position right now, and what it can still lose.

Read-only. Built from the position's frozen ``risk_plan`` (the configuration in
force at entry), its current stop/stage and the latest price.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import ExitStage, OrderStatus
from app.db.models import Position, RiskDecision
from app.schemas.trading_settings import TradingSettings
from app.services import order_state
from app.services.fees import ZERO, q_money

STAGES = [ExitStage.INITIAL_RISK.value, ExitStage.PROFIT_PROTECTION.value, ExitStage.TRAILING.value]


def _s(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None


def _outcome_at_stop(position: Position, stop: Decimal, settings: TradingSettings) -> Decimal:
    """Estimated NET result if the remaining quantity is stopped out now."""
    qty = position.base_qty
    fill = stop * (Decimal("1") - settings.estimated_slippage_rate * settings.stop_slippage_multiplier)
    share = qty / position.initial_base_qty if position.initial_base_qty > 0 else Decimal("1")
    entry_fee = position.entry_fees * share
    exit_fee = fill * qty * settings.trading_fee_rate
    return q_money((fill - position.avg_entry_price) * qty - entry_fee - exit_fee)


def build(session: Session, position: Position, price: Decimal | None, settings: TradingSettings) -> dict[str, Any]:
    plan = position.risk_plan or {}
    profile = plan.get("profile") or {}
    adaptive = position.exit_policy == "ADAPTIVE"
    entry = position.avg_entry_price
    initial_stop = position.initial_stop_price
    risk_unit = entry - initial_stop if initial_stop is not None and initial_stop < entry else None
    mark = price if price is not None else position.last_price

    def level(r_key: str) -> str | None:
        if risk_unit is None or r_key not in profile:
            return None
        return _s(q_money(entry + risk_unit * Decimal(profile[r_key])))

    def net_level(percent_key: str) -> str | None:
        value = profile.get(percent_key)
        if value is None:
            return None
        cost = Decimal(plan.get("round_trip_cost_rate", "0"))
        return _s(q_money(entry * (Decimal("1") + cost + Decimal(value) / Decimal("100"))))

    pending = order_state.active_orders(
        session, position.mode, intent="EXIT", position_id=position.id
    ) if position.is_open else []
    if not position.is_open:
        state = "CLOSED"
    elif pending:
        state = "EXIT_PENDING" if pending[0].status != OrderStatus.UNKNOWN.value else "EXIT_UNKNOWN"
    elif adaptive:
        state = position.exit_stage or ExitStage.INITIAL_RISK.value
    else:
        state = "TRAILING" if position.trailing_active else (
            "PROFIT_PROTECTION" if position.breakeven_moved else "INITIAL_RISK"
        )

    outcome_at_stop = (
        _outcome_at_stop(position, position.stop_price, settings)
        if position.stop_price is not None and position.base_qty > 0 else None
    )
    decision = session.get(RiskDecision, position.risk_decision_id) if position.risk_decision_id else None

    return {
        "position_id": position.id,
        "symbol": position.symbol,
        "mode": position.mode,
        "exit_policy": position.exit_policy,
        "policy_mode": plan.get("policy_mode", "LEGACY"),
        "policy_version": plan.get("policy_version"),
        "profile": profile.get("name"),
        "volatility_regime": plan.get("regime"),
        "state": state,
        "stages": STAGES if adaptive else None,
        "entry_price": _s(entry),
        "entry_reference": _s(decision.entry_reference) if decision else None,
        "current_price": _s(mark),
        "r_now": _s(((mark - entry) / risk_unit).quantize(Decimal("0.01"))) if risk_unit and mark else None,
        "initial_stop": _s(initial_stop),
        "current_stop": _s(position.stop_price),
        "stop_method": plan.get("stop_method"),
        "atr_at_entry": plan.get("atr_at_entry"),
        "atr_stop_multiplier": profile.get("atr_stop_multiplier"),
        "risk_amount": plan.get("risk_budget") or (_s(decision.risk_budget) if decision else None),
        "effective_risk_pct": plan.get("effective_risk_pct"),
        "expected_max_loss_at_entry": plan.get("expected_max_loss")
        or (_s(decision.expected_max_loss) if decision else None),
        "approved_size": _s(decision.approved_quote) if decision else None,
        "reward_risk": plan.get("reward_risk"),
        "reference_target": plan.get("reference_target"),
        "take_profit": _s(position.take_profit_price),
        "profit_protection_level": net_level("net_profit_trigger_pct")
        or level("profit_lock_trigger_r"),
        "profit_floor_level": net_level("net_profit_floor_pct"),
        "partial_level": level("partial_trigger_r") if profile.get("partial_enabled") else None,
        "partial_fraction": profile.get("partial_fraction"),
        "partial_done": position.partial_tp_taken,
        "trailing_activation_level": net_level("net_profit_trigger_pct")
        or level("trail_trigger_r"),
        "trailing_method": (
            f"{profile['trail_drawdown_pct']} percentage point(s) below the peak, "
            f"never below the {profile['net_profit_floor_pct']}% estimated net floor"
            if adaptive and profile.get("trail_drawdown_pct") is not None
            else (
                f"{profile['atr_trail_multiplier']} x ATR below the high (max "
                f"{profile['max_trail_distance_pct']}%)" if adaptive and profile else None
            )
        ),
        "trailing_active": position.trailing_active,
        "highest_price": _s(position.trailing_high_price),
        "outcome_if_stopped_now": _s(outcome_at_stop),
        "profit_locked": bool(outcome_at_stop is not None and outcome_at_stop > ZERO),
        "btc_regime": decision.btc_regime if decision else None,
        "spread_at_entry_pct": (decision.policy_inputs or {}).get("sizing", {}).get("spread_pct")
        if decision else None,
        "settings_version": position.settings_version,
        "risk_decision_id": position.risk_decision_id,
        "pending_exit_order_id": pending[0].id if pending else None,
    }
