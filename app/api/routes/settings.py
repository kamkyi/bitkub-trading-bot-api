"""Runtime trading settings, paper wallet control and audit log access."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from app.api.deps import AdminUser, CurrentUser, DbSession, require_csrf
from app.core.config import settings as env
from app.core.enums import AuditEvent, Severity, TradingMode
from app.core.errors import ConflictError, ValidationError
from app.schemas.trading_settings import TradingSettings
from app.services import audit, settings_service
from app.services.execution.factory import effective_mode
from app.services.execution.paper import PaperOrderExecutionService
from app.services.strategy import registry as strategy_registry

router = APIRouter(tags=["settings"])

RESET_CONFIRMATION = "RESET PAPER WALLET"


class SettingsPatch(BaseModel):
    """Partial update. Merged over the active version and re-validated whole."""

    model_config = {"extra": "allow"}

    note: str | None = Field(default=None, max_length=500)


class PaperResetRequest(BaseModel):
    confirmation: str
    initial_balance_thb: Decimal | None = Field(default=None, gt=0)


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


@router.post("/settings/paper-wallet/reset")
def reset_paper_wallet(
    payload: PaperResetRequest, request: Request, db: DbSession, user: AdminUser
) -> dict[str, Any]:
    """Reset the virtual wallet. Refused outside paper mode."""
    require_csrf(request)
    if effective_mode() is not TradingMode.PAPER:
        raise ConflictError("The paper wallet can only be reset while running in paper mode.")
    if payload.confirmation.strip() != RESET_CONFIRMATION:
        raise ValidationError(f"Confirmation text must be exactly '{RESET_CONFIRMATION}'.")

    cfg = settings_service.load(db)
    amount = payload.initial_balance_thb or cfg.paper_initial_balance_thb
    PaperOrderExecutionService.reset_wallet(db, amount)
    audit.record(
        db,
        AuditEvent.PAPER_WALLET_RESET,
        f"Paper wallet reset to {amount:,.2f} THB by {user.username}.",
        actor=user.username,
        severity=Severity.WARNING,
        mode=TradingMode.PAPER.value,
        data={"initial_balance_thb": str(amount)},
    )
    db.commit()
    return {
        "reset": True,
        "balance_thb": str(amount),
        "note": "Trading history, positions and audit logs were NOT deleted.",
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
