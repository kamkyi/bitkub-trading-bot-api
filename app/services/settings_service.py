"""Versioned runtime settings.

Every write creates a new immutable row and flips ``is_active``, so the exact
parameters in force when any historical order was placed remain recoverable.
Reads are cached in-process and invalidated on write; the cache is only ever a
performance optimisation, never a source of truth.
"""

from __future__ import annotations

import threading
from decimal import Decimal
from typing import Any

from pydantic import ValidationError as PydanticValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import AuditEvent, Severity
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.db.models import BotSettings
from app.schemas.trading_settings import TradingSettings
from app.services import audit

logger = get_logger(__name__)

_cache: tuple[int, TradingSettings] | None = None
_cache_lock = threading.Lock()


def _seed_from_environment() -> TradingSettings:
    """Build the very first settings row from the deployment's .env defaults."""
    allocated = Decimal(env.allocated_trading_capital_thb)
    max_position = min(Decimal(env.max_position_thb), allocated)
    default_position = min(max_position, (allocated / Decimal("5")).quantize(Decimal("1")))
    min_position = min(Decimal("500"), default_position)

    # Keep single-trade risk inside the daily loss budget whatever the operator
    # put in .env — the model would otherwise refuse to validate on first boot.
    daily_max_loss = Decimal(env.daily_max_loss_thb)
    risk_pct = (daily_max_loss / allocated * Decimal("100")).quantize(Decimal("0.01"))
    risk_pct = max(Decimal("0.1"), min(Decimal("1.0"), risk_pct))

    return TradingSettings(
        allocated_capital_thb=allocated,
        max_bot_capital_thb=allocated,
        paper_initial_balance_thb=Decimal(env.paper_initial_balance_thb),
        default_position_thb=default_position,
        min_position_thb=min_position,
        max_position_thb=max_position,
        max_simultaneous_positions=env.max_simultaneous_positions,
        max_risk_per_trade_pct=risk_pct,
        daily_profit_milestone_thb=Decimal(env.daily_profit_milestone_thb),
        daily_max_loss_thb=daily_max_loss,
        trading_fee_rate=Decimal(env.trading_fee_rate),
        estimated_slippage_rate=Decimal(env.estimated_slippage_rate),
        server_monthly_cost_thb=Decimal(env.server_monthly_cost_thb),
        market_data_max_age_seconds=env.market_data_staleness_seconds,
        scan_interval_seconds=env.scan_interval_seconds,
        trading_enabled=False,  # always start switched off
    )


def get_active_row(session: Session) -> BotSettings | None:
    return session.execute(
        select(BotSettings).where(BotSettings.is_active.is_(True)).order_by(BotSettings.version.desc())
    ).scalars().first()


def ensure_initialised(session: Session) -> BotSettings:
    """Create version 1 from the environment if no settings exist yet."""
    row = get_active_row(session)
    if row is not None:
        return row
    seeded = _seed_from_environment()
    row = BotSettings(
        version=1,
        is_active=True,
        data=seeded.to_storage(),
        created_by="system:bootstrap",
        note="Seeded from environment defaults on first start.",
    )
    session.add(row)
    session.flush()
    audit.record(
        session,
        AuditEvent.CONFIG_CHANGED,
        "Initial trading settings created from environment defaults.",
        actor="system:bootstrap",
        data={"version": 1},
    )
    logger.info("settings.initialised", extra={"version": 1})
    return row


def load(session: Session) -> TradingSettings:
    """Return the active settings, validating stored JSON on the way out."""
    global _cache
    row = get_active_row(session)
    if row is None:
        row = ensure_initialised(session)
        session.flush()

    with _cache_lock:
        if _cache is not None and _cache[0] == row.version:
            return _cache[1]

    try:
        parsed = TradingSettings.from_storage(row.data)
    except PydanticValidationError as exc:
        # Stored settings that no longer validate are a fail-closed condition:
        # fall back to safe defaults with trading disabled rather than guessing.
        logger.error("settings.invalid_stored_row", extra={"version": row.version, "errors": exc.errors()})
        parsed = TradingSettings(trading_enabled=False)

    with _cache_lock:
        _cache = (row.version, parsed)
    return parsed


def invalidate_cache() -> None:
    global _cache
    with _cache_lock:
        _cache = None


def save(
    session: Session,
    incoming: dict[str, Any],
    *,
    actor: str,
    note: str | None = None,
) -> tuple[BotSettings, TradingSettings]:
    """Validate and persist a new settings version.

    ``incoming`` is a partial patch merged over the current active settings so
    the dashboard can send only what changed.
    """
    current_row = get_active_row(session) or ensure_initialised(session)
    session.flush()
    current = load(session)

    merged = current.to_storage()
    _deep_merge(merged, incoming)

    try:
        candidate = TradingSettings.model_validate(merged)
    except PydanticValidationError as exc:
        raise ValidationError(
            "Trading settings failed validation and were not saved.",
            details={"errors": _clean_errors(exc)},
        ) from exc

    changed = _diff(current.to_storage(), candidate.to_storage())
    if not changed:
        return current_row, current

    next_version = current_row.version + 1
    current_row.is_active = False
    new_row = BotSettings(
        version=next_version,
        is_active=True,
        data=candidate.to_storage(),
        created_by=actor,
        note=note,
    )
    session.add(new_row)
    session.flush()

    # Moving the capital base is neither profit nor drawdown: shift the equity
    # baseline and high-water mark of every tracked mode by the same delta.
    delta = candidate.allocated_capital_thb - current.allocated_capital_thb
    if delta != 0:
        from app.core.enums import TradingMode
        from app.db.models import RiskStateRow
        from app.services import equity

        tracked = session.execute(select(RiskStateRow.mode)).scalars().all()
        for mode in tracked:
            equity.record_capital_adjustment(
                session, TradingMode(mode), candidate, delta,
                reason="ALLOCATION_CHANGED", actor=actor,
                note=f"allocated_capital_thb {current.allocated_capital_thb} -> {candidate.allocated_capital_thb}",
            )

    audit.record(
        session,
        AuditEvent.CONFIG_CHANGED,
        f"Trading settings updated to version {next_version}.",
        actor=actor,
        severity=Severity.WARNING,
        data={"version": next_version, "changed": changed},
    )
    invalidate_cache()
    logger.info("settings.updated", extra={"version": next_version, "fields": sorted(changed)})
    return new_row, candidate


def recommended_patch(current: TradingSettings, *, live_allowed: bool) -> dict[str, Any]:
    """Reviewed, conservative defaults without changing capital or enabling trading.

    The risk percentage is capped by the current daily-loss budget so applying
    the preset can never create a settings object that fails its own hard risk
    invariant. Environment-level LIVE switches remain authoritative.
    """
    daily_capacity_pct = (
        current.daily_max_loss_thb / current.allocated_capital_thb * Decimal("100")
    )
    risk_pct = min(current.max_risk_per_trade_pct, Decimal("0.5"), daily_capacity_pct)
    round_trip_cost_pct = (
        current.trading_fee_rate + current.estimated_slippage_rate
    ) * Decimal("200")
    activation_pct = round_trip_cost_pct + Decimal("0.7")

    return {
        "position_sizing_mode": "RISK_BASED",
        "max_risk_per_trade_pct": str(risk_pct),
        "max_portfolio_exposure_pct": str(min(current.max_portfolio_exposure_pct, Decimal("40"))),
        "max_simultaneous_positions": min(current.max_simultaneous_positions, 2),
        "max_positions_per_symbol": 1,
        "min_reward_risk": str(max(current.min_reward_risk, Decimal("1.5"))),
        "stop_loss": {
            "mode": "ATR",
            "atr_multiplier": "1.8",
            "max_stop_distance_pct": "6.0",
        },
        # AUTO has no fixed upside cap. These values are also a safe fallback
        # for LEGACY positions/environments.
        "take_profit": {
            "enabled": False,
            "partial_enabled": False,
        },
        "trailing_stop": {
            "enabled": True,
            "mode": "PERCENT",
            "activation_pct": str(activation_pct),
            "trail_pct": "1.0",
            "breakeven_enabled": True,
            "breakeven_trigger_pct": str(activation_pct),
            "profit_floor_pct": "0.6",
        },
        "paper_policy": "AUTO",
        "live_policy": "AUTO" if live_allowed else "LEGACY",
        "risk_basis": "EQUITY",
        "legacy_fee_inclusive_risk": True,
        "legacy_enforce_entry_gates": True,
        "min_signal_score": max(current.min_signal_score, 85),
        "drawdown_protection": {
            "enabled": True,
            "tiers": [
                {"min_drawdown_pct": "0", "risk_multiplier": "1.0"},
                {"min_drawdown_pct": "3", "risk_multiplier": "0.7"},
                {"min_drawdown_pct": "5", "risk_multiplier": "0.4"},
            ],
            "max_drawdown_pct": "8",
            "latch_pause": True,
        },
        "profit_protection": {
            "enabled": True,
            "activation_ratio": "1.0",
            "lock_in_ratio": "0.6",
            "halt_new_entries_below_floor": True,
        },
    }


def history(session: Session, limit: int = 50) -> list[BotSettings]:
    return list(
        session.execute(
            select(BotSettings).order_by(BotSettings.version.desc()).limit(min(limit, 200))
        ).scalars().all()
    )


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _diff(before: dict[str, Any], after: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    changed: dict[str, Any] = {}
    for key in set(before) | set(after):
        path = f"{prefix}{key}"
        old, new = before.get(key), after.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            changed.update(_diff(old, new, prefix=f"{path}."))
        elif old != new:
            changed[path] = {"from": old, "to": new}
    return changed


def _clean_errors(exc: PydanticValidationError) -> list[dict[str, Any]]:
    return [
        {"field": ".".join(str(p) for p in err["loc"]), "message": err["msg"], "type": err["type"]}
        for err in exc.errors()
    ]
