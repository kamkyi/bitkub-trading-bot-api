"""Runtime trading settings, paper wallet control and audit log access."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from app.api.deps import AdminUser, CurrentUser, DbSession, require_csrf
from app.core.config import settings as env
from app.core.enums import AuditEvent, BotState, PolicyMode, TradingMode
from app.core.errors import ConflictError, ValidationError
from app.schemas.trading_settings import TradingSettings
from app.services import audit, bot_state, paper_session, settings_service
from app.services.execution.factory import effective_mode
from app.services.strategy import registry as strategy_registry

router = APIRouter(tags=["settings"])

SESSION_RESET_CONFIRMATION = "RESET PAPER TRADING"


class SettingsPatch(BaseModel):
    """Partial update. Merged over the active version and re-validated whole."""

    model_config = {"extra": "allow"}

    note: str | None = Field(default=None, max_length=500)


class PaperSessionResetRequest(BaseModel):
    confirmation: str


@router.get("/settings")
def get_settings(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Current runtime settings plus the read-only environment safety switches.

    Secrets are never included: only whether credentials are *configured*.
    """
    cfg = settings_service.load(db)
    row = settings_service.get_active_row(db)
    return {
        "settings": cfg.model_dump(mode="json"),
        "version": row.version if row else None,
        "updated_at": row.created_at.isoformat() if row else None,
        "updated_by": row.created_by if row else None,
        "environment": {
            "app_env": env.app_env,
            "trading_mode": env.trading_mode.value,
            "effective_mode": effective_mode().value,
            "live_trading_enabled": env.live_trading_enabled,
            "adaptive_policy_live_allowed": env.adaptive_policy_live_allowed,
            "require_live_resume_confirmation": env.require_live_resume_confirmation,
            "exchange_credentials_configured": env.has_exchange_credentials,
            "market_data_staleness_seconds": env.market_data_staleness_seconds,
            "note": (
                "These are environment-level switches. They are deliberately not editable "
                "from the dashboard and require server access plus a restart to change."
            ),
        },
        "strategies": strategy_registry.available(),
    }


@router.put("/settings")
def update_settings(
    payload: SettingsPatch, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Validate and persist a new settings version."""
    require_csrf(request)
    data = payload.model_dump(exclude_none=True)
    note = data.pop("note", None)
    if not data:
        raise ValidationError("No settings fields were supplied.")

    # The adaptive policy may only be selected for LIVE when the operator has
    # enabled it on the server. The dashboard cannot switch LIVE on its own.
    if (
        "live_policy" in data
        and str(data["live_policy"]).upper() != PolicyMode.LEGACY.value
        and not env.adaptive_policy_live_allowed
    ):
        raise ValidationError(
            "The adaptive policy cannot be selected for LIVE trading: ADAPTIVE_POLICY_LIVE_ALLOWED "
            "is not enabled on the server. Validate it in PAPER first, then enable it deliberately.",
            details={"field": "live_policy"},
        )

    if "selected_strategy" in data and data["selected_strategy"] not in strategy_registry.names():
        raise ValidationError(
            f"Unknown strategy '{data['selected_strategy']}'.",
            details={"available": strategy_registry.names()},
        )

    row, validated = settings_service.save(db, data, actor=user.username, note=note)
    db.commit()
    return {
        "settings": validated.model_dump(mode="json"),
        "version": row.version,
        "changed_fields": sorted(data),
    }


@router.post("/settings/recommended")
def apply_recommended_settings(
    request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Apply the reviewed AUTO preset as one validated, auditable version."""
    require_csrf(request)
    current = settings_service.load(db)
    patch = settings_service.recommended_patch(
        current, live_allowed=env.adaptive_policy_live_allowed
    )
    row, validated = settings_service.save(
        db,
        patch,
        actor=user.username,
        note=(
            "Applied recommended AUTO preset: 0.7% estimated net trigger, "
            "0.6% estimated net floor, 1 percentage-point peak trail."
        ),
    )
    db.commit()
    return {
        "settings": validated.model_dump(mode="json"),
        "version": row.version,
        "changed_fields": sorted(patch),
        "preset": {
            "name": "recommended-auto-v2",
            "net_profit_trigger_pct": "0.7",
            "net_profit_floor_pct": "0.6",
            "trail_drawdown_pct": "1.0",
            "live_policy_applied": validated.live_policy.value,
        },
    }


@router.get("/settings/history")
def settings_history(
    db: DbSession, _user: CurrentUser, limit: int = Query(default=25, ge=1, le=200)
) -> dict[str, Any]:
    rows = settings_service.history(db, limit=limit)
    return {
        "versions": [
            {
                "version": r.version,
                "is_active": r.is_active,
                "created_at": r.created_at.isoformat(),
                "created_by": r.created_by,
                "note": r.note,
            }
            for r in rows
        ]
    }


@router.get("/settings/schema")
def settings_schema(_user: CurrentUser) -> dict[str, Any]:
    """JSON Schema for the settings model — lets the UI render and pre-validate."""
    return TradingSettings.model_json_schema()


@router.post("/settings/paper-session/reset")
async def reset_paper_session(
    payload: PaperSessionResetRequest, request: Request, db: DbSession, user: AdminUser
) -> dict[str, Any]:
    """Start a completely fresh PAPER session (see ``services.paper_session``).

    Open PAPER positions and pending PAPER orders are abandoned, not required to
    be closed first. This deliberately does not exist for LIVE. The bot must be
    paused so no new entry starts while the session is replaced.
    """
    require_csrf(request)
    if effective_mode() is not TradingMode.PAPER:
        raise ConflictError("A trading-session reset is only available in paper mode.")
    if payload.confirmation.strip() != SESSION_RESET_CONFIRMATION:
        raise ValidationError(f"Confirmation text must be exactly '{SESSION_RESET_CONFIRMATION}'.")

    runtime = bot_state.get_state(db)
    if runtime.state != BotState.PAUSED.value:
        raise ConflictError("Pause the bot before resetting the paper trading session.")

    from app.runtime.engine import engine

    # Exits keep running while paused; hold the engine's position lock so the
    # reset never interleaves with an exit that is being executed.
    async with engine.positions_lock:
        cfg = settings_service.load(db)
        summary = paper_session.reset(db, TradingMode.PAPER, cfg, actor=user.username)
        db.commit()
    return {
        "reset": True,
        "mode": TradingMode.PAPER.value,
        **summary.to_dict(),
        "daily_controls_reset": True,
        "bot_state": runtime.state,
        "note": "Old records were kept as history. The bot remains paused; start it to trade.",
    }


@router.get("/audit-logs")
def audit_logs(
    db: DbSession,
    _user: CurrentUser,
    limit: int = Query(default=100, ge=1, le=500),
    event_type: str | None = None,
    symbol: str | None = None,
) -> dict[str, Any]:
    rows = audit.recent(
        db,
        limit=limit,
        event_types=[event_type] if event_type else None,
        symbol=symbol,
    )
    return {
        "logs": [
            {
                "id": r.id,
                "ts": r.ts.isoformat(),
                "event_type": r.event_type,
                "severity": r.severity,
                "actor": r.actor,
                "mode": r.mode,
                "symbol": r.symbol,
                "message": r.message,
                "data": r.data,
            }
            for r in rows
        ],
        "event_types": [e.value for e in AuditEvent],
    }
