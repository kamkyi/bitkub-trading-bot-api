"""Read-only risk posture for the dashboard: can the bot open a position, and why not?

Mirrors — never replaces — the server-side enforcement in the engine, the risk
manager and the pre-trade check. It only reports.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import BotState, PolicyMode, RiskBasis, RiskState, TradingMode, VolatilityRegime
from app.schemas.trading_settings import TradingSettings
from app.services import bot_state, equity, live_guard, pnl
from app.services.fees import ZERO, q_money
from app.services.order_manager import count_open_positions
from app.services.risk_policy.policy import AUTO_POLICY_VERSION, profile_for, resolve_policy


def _s(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None


def build(
    session: Session,
    mode: TradingMode,
    settings: TradingSettings,
    *,
    wallet_available: Decimal | None,
    btc_regime: str | None,
) -> dict[str, Any]:
    view = equity.view(session, mode, settings)
    state = bot_state.get_state(session)
    daily = pnl.daily_state(session, mode)
    exposure = pnl.gross_exposure(session, mode)
    deployed = pnl.deployed_capital(session, mode)
    open_count = count_open_positions(session, mode)

    if settings.risk_basis is RiskBasis.EQUITY:
        basis_value = min(view.equity, settings.max_bot_capital_thb)
    else:
        basis_value = settings.allocated_capital_thb
    dd = view.drawdown
    dd_multiplier = ZERO if dd.paused else dd.multiplier
    base_risk_thb = q_money(basis_value * settings.max_risk_per_trade_pct / Decimal("100"))

    loss_used = max(ZERO, -daily.realized_net_pnl)
    loss_hit = daily.daily_loss_limit_hit or daily.realized_net_pnl <= -settings.daily_max_loss_thb

    blockers: list[dict[str, str]] = []

    def block(code: str, message: str) -> None:
        blockers.append({"code": code, "message": message})

    if state.emergency_stop:
        block("EMERGENCY_STOP", "Emergency stop is active.")
    elif state.state != BotState.RUNNING.value:
        block("BOT_NOT_RUNNING", f"Bot is {state.state}.")
    if not settings.trading_enabled:
        block("TRADING_DISABLED", "Trading is disabled in Settings.")
    if state.reconciliation_required:
        block("RECONCILIATION_REQUIRED",
              "Exchange reconciliation is required; an order outcome or restart is unverified.")
    if dd.paused:
        block("DRAWDOWN_PAUSE", dd.reason)
    if loss_hit:
        block("DAILY_LOSS_LIMIT", f"Daily loss limit of {settings.daily_max_loss_thb} THB reached.")
    if open_count >= settings.max_simultaneous_positions:
        block("MAX_POSITIONS", f"{open_count} of {settings.max_simultaneous_positions} positions open.")
    exposure_cap = settings.max_portfolio_exposure_thb
    if exposure_cap - exposure < settings.min_position_thb:
        block("EXPOSURE_CAP", f"Portfolio exposure {exposure:,.2f} / {exposure_cap:,.2f} THB; "
              f"less than the {settings.min_position_thb:,.2f} THB minimum position remains.")
    if mode is TradingMode.LIVE:
        guard = live_guard.evaluate(session)
        for message in guard.blockers:
            block("LIVE_GUARD", message)

    hard = {"EMERGENCY_STOP", "RECONCILIATION_REQUIRED", "DAILY_LOSS_LIMIT", "TRADING_DISABLED", "LIVE_GUARD", "EXPOSURE_CAP", "MAX_POSITIONS"}
    codes = {b["code"] for b in blockers}
    if codes & hard or state.state == BotState.ERROR.value:
        posture = RiskState.BLOCKED
    elif codes & {"DRAWDOWN_PAUSE", "BOT_NOT_RUNNING"}:
        posture = RiskState.PAUSED
    elif dd_multiplier < 1 or codes:
        posture = RiskState.REDUCED
    else:
        posture = RiskState.NORMAL

    paper_policy = resolve_policy(TradingMode.PAPER, settings, live_allowed=env.adaptive_policy_live_allowed)
    live_policy = resolve_policy(TradingMode.LIVE, settings, live_allowed=env.adaptive_policy_live_allowed)
    tiers = [
        {"min_drawdown_pct": str(t.min_drawdown_pct), "risk_multiplier": str(t.risk_multiplier)}
        for t in settings.drawdown_protection.tiers
    ]

    return {
        "mode": mode.value,
        "state": posture.value,
        "entries_allowed": not blockers,
        "blockers": blockers,
        "capital": {
            "equity": _s(view.equity),
            "realized_equity": _s(view.realized_equity),
            "unrealized_net": _s(view.unrealized_net),
            "available_balance": _s(wallet_available),
            "available_balance_known": wallet_available is not None,
            "allocated_capital": _s(settings.allocated_capital_thb),
            "deployed_capital": _s(deployed),
            "exposure": _s(exposure),
            "max_exposure": _s(settings.max_portfolio_exposure_thb),
            "risk_basis": settings.risk_basis.value,
            "risk_basis_value": _s(q_money(basis_value)),
        },
        "drawdown": {
            "high_water_mark": _s(view.high_water_mark),
            "current_pct": _s(dd.drawdown_pct),
            "max_observed_pct": _s(view.max_drawdown_pct),
            "max_allowed_pct": _s(settings.drawdown_protection.max_drawdown_pct),
            "tier_index": dd.tier_index,
            "multiplier": _s(dd_multiplier),
            "tiers_enabled": settings.drawdown_protection.enabled,
            "tiers": tiers,
            "paused": dd.paused,
            "latched": dd.latched,
            "reason": dd.reason,
        },
        "risk": {
            "base_risk_pct": _s(settings.max_risk_per_trade_pct),
            "base_risk_thb": _s(base_risk_thb),
            "drawdown_multiplier": _s(dd_multiplier),
            "effective_risk_pct": _s(settings.max_risk_per_trade_pct * dd_multiplier),
            "effective_risk_thb": _s(q_money(base_risk_thb * dd_multiplier)),
            "note": "Volatility and BTC-regime multipliers (AUTO) apply per trade on top of this.",
        },
        "today": {
            "realized_net_pnl": _s(daily.realized_net_pnl),
            "loss_used": _s(loss_used),
            "daily_loss_limit": _s(settings.daily_max_loss_thb),
            "loss_limit_hit": loss_hit,
            "trades": daily.trades_count,
            "consecutive_losses": daily.consecutive_losses,
        },
        "positions": {"open": open_count, "max": settings.max_simultaneous_positions},
        "btc_regime": btc_regime,
        "policy": {
            "paper": {"configured": settings.paper_policy.value, "effective": paper_policy.value},
            "live": {"configured": settings.live_policy.value, "effective": live_policy.value},
            "live_adaptive_allowed_by_environment": env.adaptive_policy_live_allowed,
            "active": (paper_policy if mode is TradingMode.PAPER else live_policy).value,
            "legacy_fee_inclusive_risk": settings.legacy_fee_inclusive_risk,
            "legacy_enforce_entry_gates": settings.legacy_enforce_entry_gates,
            # What AUTO would pick for each volatility regime (EXTREME = no trade).
            # Straight from the versioned profile table; the dashboard keeps no copy.
            "auto_version": AUTO_POLICY_VERSION,
            "auto_profiles": [
                profile.to_dict()
                for regime in (VolatilityRegime.LOW, VolatilityRegime.NORMAL, VolatilityRegime.HIGH)
                if (profile := profile_for(PolicyMode.AUTO, regime, settings)) is not None
            ],
        },
        "reconciliation_required": state.reconciliation_required,
    }
