"""Persist and query immutable risk-decision snapshots.

One row per risk evaluation of a BUY candidate, written in the same
transaction as its audit entry. Rows are never updated: later facts (the order,
the position) point back at the decision, not the other way round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import PolicyMode, RiskOutcome, TradingMode
from app.db.models import Order, RiskDecision, Signal
from app.services.fees import q_money
from app.services.risk_manager import MarketQuality, PortfolioSnapshot, TradeProposal
from app.services.risk_manager import RiskDecision as Decision


@dataclass(slots=True)
class PolicyContext:
    """What the policy layer chose and why. LEGACY leaves most of it empty."""

    mode: PolicyMode = PolicyMode.LEGACY
    version: str | None = None
    volatility_regime: str | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    profile: dict[str, Any] = field(default_factory=dict)
    volatility_multiplier: Decimal | None = None
    btc_regime: str | None = None
    btc_multiplier: Decimal | None = None
    atr: Decimal | None = None
    atr_pct: Decimal | None = None
    atr_stop_multiplier: Decimal | None = None
    atr_trail_multiplier: Decimal | None = None
    stop_method: str | None = None
    risk_basis: str | None = None
    risk_basis_value: Decimal | None = None
    base_risk_pct: Decimal | None = None
    effective_risk_pct: Decimal | None = None
    approved_qty: Decimal | None = None
    expected_max_loss: Decimal | None = None
    estimated_fees: Decimal | None = None
    estimated_slippage: Decimal | None = None


def outcome_of(decision: Decision) -> RiskOutcome:
    if not decision.approved:
        return RiskOutcome.REJECTED
    if decision.reductions:
        return RiskOutcome.REDUCED
    return RiskOutcome.APPROVED


def record(
    session: Session,
    *,
    mode: TradingMode,
    proposal: TradeProposal,
    decision: Decision,
    portfolio: PortfolioSnapshot,
    quality: MarketQuality,
    settings_version: int | None,
    equity: Decimal | None = None,
    high_water_mark: Decimal | None = None,
    policy: PolicyContext | None = None,
    settings: Any | None = None,
    decision_stage: str = "RISK_MANAGER",
    sizing_attempted: bool | None = None,
) -> RiskDecision:
    """Write the snapshot. Caller owns the transaction."""
    policy = policy or PolicyContext()
    dd = decision.drawdown
    reference = proposal.reference_price
    stop = decision.stop_price
    stop_distance_pct = (
        (reference - stop) / reference * Decimal("100")
        if stop is not None and reference and reference > 0 and stop < reference
        else None
    )

    details = {
        "decision_stage": decision_stage,
        "sizing_attempted": (decision_stage != "STRATEGY") if sizing_attempted is None else sizing_attempted,
        "size_calculated": decision_stage == "RISK_MANAGER",
        "policy_mode": policy.mode.value,
        "sizing_engine": (
            "LEGACY_CONFIGURED_MODE" if policy.mode is PolicyMode.LEGACY else "ADAPTIVE_RISK"
        ),
        "configured_position_sizing_mode": (
            settings.position_sizing_mode.value if settings else None
        ),
        "max_exposure": _s(settings.max_portfolio_exposure_thb) if settings else None,
        "max_positions": settings.max_simultaneous_positions if settings else None,
        "symbol_positions": (portfolio.positions_for_symbol
                             if policy.inputs.get("symbol_positions_known", True) else None),
        "max_symbol_positions": settings.max_positions_per_symbol if settings else None,
        "max_drawdown_pct": _s(settings.drawdown_protection.max_drawdown_pct) if settings else None,
        "daily_loss_used": _s(max(Decimal("0"), -portfolio.daily.realized_net_pnl)),
        "daily_loss_limit": _s(settings.daily_max_loss_thb) if settings else None,
        "spread_pct": _s(quality.spread_pct),
        "max_spread_pct": _s(settings.max_spread_pct) if settings else None,
        "volume_24h": _s(quality.quote_volume_24h),
        "min_volume_24h": _s(settings.min_quote_volume_24h_thb) if settings else None,
        "market_data_age_seconds": quality.data_age_seconds,
        "max_market_data_age_seconds": settings.market_data_max_age_seconds if settings else None,
        "min_reward_risk": _s(settings.min_reward_risk) if settings else None,
        "market_frozen": (
            (policy.inputs.get("market_rules") or {}).get("freeze_buy") is True
            or (policy.inputs.get("market_rules") or {}).get("freeze_sell") is True
        ) if policy.inputs.get("market_rules") else None,
    }
    row = RiskDecision(
        mode=mode.value,
        symbol=proposal.symbol,
        strategy=proposal.strategy,
        signal_id=proposal.signal_id,
        settings_version=settings_version,
        outcome=outcome_of(decision).value,
        primary_reason_code=decision.primary_reason_code,
        reasons=list(decision.reasons),
        checks=dict(decision.checks),
        policy_mode=policy.mode.value,
        policy_version=policy.version,
        volatility_regime=policy.volatility_regime,
        policy_inputs={**policy.inputs, "decision_details": details},
        policy_profile=policy.profile,
        equity=equity,
        available_balance=portfolio.wallet_quote_available,
        allocated_capital=portfolio.allocated_capital,
        exposure=portfolio.gross_exposure,
        open_positions=portfolio.open_position_count,
        high_water_mark=high_water_mark,
        drawdown_pct=dd.drawdown_pct if dd is not None else None,
        risk_tier=dd.tier_index if dd is not None else None,
        drawdown_multiplier=dd.multiplier if dd is not None else None,
        volatility_multiplier=policy.volatility_multiplier,
        btc_regime=policy.btc_regime,
        btc_multiplier=policy.btc_multiplier,
        signal_score=proposal.signal.score if proposal.signal is not None else None,
        entry_reference=reference,
        atr=policy.atr if policy.atr is not None else (
            proposal.signal.atr if proposal.signal is not None else None
        ),
        atr_pct=policy.atr_pct,
        atr_stop_multiplier=policy.atr_stop_multiplier,
        atr_trail_multiplier=policy.atr_trail_multiplier,
        stop_price=stop,
        stop_method=policy.stop_method,
        stop_distance_pct=stop_distance_pct,
        take_profit_price=decision.take_profit_price,
        reward_risk=decision.reward_risk,
        estimated_fees=(
            policy.estimated_fees if policy.estimated_fees is not None else decision.estimated_fees_thb
        ),
        estimated_slippage=(
            policy.estimated_slippage if policy.estimated_slippage is not None
            else decision.estimated_slippage_thb
        ),
        risk_basis=policy.risk_basis,
        risk_basis_value=policy.risk_basis_value,
        base_risk_pct=policy.base_risk_pct,
        effective_risk_pct=policy.effective_risk_pct,
        risk_budget=decision.risk_budget_thb,
        requested_quote=(q_money(proposal.proposed_quote_amount) if details["size_calculated"] else None),
        approved_quote=(decision.approved_quote_amount if details["size_calculated"] else None),
        approved_qty=policy.approved_qty,
        # Always the fee/slippage-inclusive figure when it can be computed.
        expected_max_loss=(
            policy.expected_max_loss if policy.expected_max_loss is not None
            else decision.expected_max_loss_thb if decision.expected_max_loss_thb is not None
            else decision.risk_amount_thb
        ),
    )
    session.add(row)
    session.flush()
    return row


def recent(
    session: Session,
    mode: TradingMode,
    *,
    limit: int = 100,
    outcome: str | None = None,
    symbol: str | None = None,
) -> list[RiskDecision]:
    stmt = select(RiskDecision).where(RiskDecision.mode == mode.value)
    if outcome:
        stmt = stmt.where(RiskDecision.outcome == outcome.upper())
    if symbol:
        stmt = stmt.where(RiskDecision.symbol == symbol)
    stmt = stmt.order_by(RiskDecision.created_at.desc(), RiskDecision.id.desc()).limit(min(limit, 500))
    return list(session.execute(stmt).scalars().all())


def _s(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None


def to_dict(row: RiskDecision, order: Order | None = None, signal: Signal | None = None) -> dict[str, Any]:
    """API view. Contains no secrets: only market, account and config numbers."""
    decimals = (
        "equity", "available_balance", "allocated_capital", "exposure", "high_water_mark",
        "drawdown_pct", "drawdown_multiplier", "volatility_multiplier", "btc_multiplier",
        "entry_reference", "atr", "atr_pct", "atr_stop_multiplier", "atr_trail_multiplier",
        "stop_price", "stop_distance_pct", "take_profit_price", "reward_risk",
        "estimated_fees", "estimated_slippage", "risk_basis_value", "base_risk_pct",
        "effective_risk_pct", "risk_budget", "requested_quote", "approved_quote",
        "approved_qty", "expected_max_loss",
    )
    out: dict[str, Any] = {
        "id": row.id,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "mode": row.mode,
        "symbol": row.symbol,
        "strategy": row.strategy,
        "signal_id": row.signal_id,
        "settings_version": row.settings_version,
        "outcome": row.outcome,
        "primary_reason_code": row.primary_reason_code,
        "reasons": row.reasons,
        "checks": row.checks,
        "policy_mode": row.policy_mode,
        "policy_version": row.policy_version,
        "volatility_regime": row.volatility_regime,
        "policy_inputs": row.policy_inputs,
        "policy_profile": row.policy_profile,
        "open_positions": row.open_positions,
        "risk_tier": row.risk_tier,
        "btc_regime": row.btc_regime,
        "signal_score": row.signal_score,
        "stop_method": row.stop_method,
        "risk_basis": row.risk_basis,
    }
    for name in decimals:
        out[name] = _s(getattr(row, name))
    details = (row.policy_inputs or {}).get("decision_details") or {}
    reasons = row.reasons or []
    primary = next((r for r in reasons if r.get("kind") == "rejection"), None)
    if primary is None and row.outcome == "REDUCED":
        primary = next((r for r in reasons if r.get("kind") == "reduction"), None)
    if order is not None and order.filled_quote_amount == 0 and order.status in {"failed", "rejected", "cancelled", "expired", "unknown", "reconciling"}:
        out["decision_status"] = "BLOCKED"
        out["decision_stage"] = (
            "PRE_TRADE_CHECK" if order.error_code in {
                "STATE_CHANGED", "DUPLICATE", "DECISION_EXPIRED", "QUOTE_STALE",
                "PRICE_DRIFT", "PRECISION_INVALID", "INSUFFICIENT_BALANCE",
            } and order.status == "failed" else "ORDER_MANAGER"
        )
        out["reason_code"] = order.error_code or "ORDER_NOT_FILLED"
        out["reason_message"] = (
            order.error or "Pre-trade check blocked the order."
            if out["decision_stage"] == "PRE_TRADE_CHECK"
            else f"Order {order.status}; reason code {order.error_code or 'ORDER_NOT_FILLED'}."
        )
    elif row.outcome in {"APPROVED", "REDUCED"} and signal is not None and (
        (signal.components or {}).get("pipeline_block")
    ):
        block = signal.components["pipeline_block"]
        out["decision_status"] = "BLOCKED"
        out["decision_stage"] = block["stage"]
        out["reason_code"] = block["code"]
        out["reason_message"] = block["message"]
    else:
        out["decision_status"] = row.outcome
        out["decision_stage"] = details.get("decision_stage") or (
            ("POSITION_SIZING" if (primary or {}).get("code") in {
                "BELOW_MIN_POSITION", "BELOW_EXCHANGE_MINIMUM", "ALLOCATION_EXHAUSTED",
            } else "STRATEGY")
            if row.outcome == "REJECTED" and row.requested_quote == 0 and not row.checks
            else "RISK_MANAGER"
        )
        out["reason_code"] = (primary or {}).get("code") or row.primary_reason_code
        out["reason_message"] = (primary or {}).get("message") or (
            "No structured reason was saved for this historical decision."
            if row.outcome == "REJECTED" else "Approved as proposed."
        )
    out["decision_details"] = details
    out["execution_status"] = order.status if order is not None else None
    out["risk_status"] = row.outcome
    historical_unsized = (
        row.outcome == "REJECTED" and row.requested_quote == 0 and row.approved_quote == 0
        and not row.checks and not details
    )
    if historical_unsized:
        out["requested_quote"] = None
        out["approved_quote"] = None
    out["sizing_attempted"] = details.get("sizing_attempted", out["decision_stage"] != "STRATEGY"
        and out["reason_code"] != "ALLOCATION_EXHAUSTED")
    return out
