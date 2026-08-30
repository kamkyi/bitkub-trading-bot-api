"""Health endpoints. Unauthenticated by design — but they expose no secrets."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response
from sqlalchemy import text

from app.core.config import settings as env
from app.core.enums import TradingMode
from app.db.session import session_scope
from app.services import bot_state, settings_service
from app.services.cache import cache
from app.services.execution.factory import effective_mode
from app.services.market_data import market_data_service

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
def liveness() -> dict[str, str]:
    """Container liveness probe. Deliberately does no I/O."""
    return {"status": "alive"}


@router.get("")
@router.get("/")
async def health(response: Response) -> dict[str, Any]:
    """Full readiness report. Never includes credentials or secret values."""
    components: dict[str, Any] = {}
    healthy = True

    # -- database ---------------------------------------------------------
    try:
        with session_scope() as session:
            session.execute(text("SELECT 1"))
            state = bot_state.get_state(session)
            cfg = settings_service.load(session)
            components["database"] = {"connected": True}
            components["bot"] = {
                "state": state.state,
                "accepts_new_orders": state.accepts_new_orders,
                "emergency_stop": state.emergency_stop,
                "reconciliation_required": state.reconciliation_required,
                "live_resume_confirmed": state.live_resume_confirmed,
                "last_heartbeat_at": (
                    state.last_heartbeat_at.isoformat() if state.last_heartbeat_at else None
                ),
            }
            components["settings"] = {
                "trading_enabled": cfg.trading_enabled,
                "strategy": cfg.selected_strategy,
                "allocated_capital_thb": str(cfg.allocated_capital_thb),
            }
    except Exception as exc:  # noqa: BLE001
        healthy = False
        components["database"] = {"connected": False, "error_type": type(exc).__name__}

    # -- redis ------------------------------------------------------------
    try:
        components["redis"] = await cache.info()
        if not components["redis"].get("connected"):
            healthy = False
    except Exception as exc:  # noqa: BLE001
        healthy = False
        components["redis"] = {"connected": False, "error_type": type(exc).__name__}

    # -- market data ------------------------------------------------------
    components["market_data"] = market_data_service.snapshot()

    # -- trading mode -----------------------------------------------------
    mode = effective_mode()
    components["trading"] = {
        "configured_mode": env.trading_mode.value,
        "effective_mode": mode.value,
        "live_trading_enabled": env.live_trading_enabled,
        "exchange_credentials_configured": env.has_exchange_credentials,
        "require_live_resume_confirmation": env.require_live_resume_confirmation,
        "paper": mode is TradingMode.PAPER,
    }

    components["app"] = {"env": env.app_env, "version": env.api_version}

    if not healthy:
        response.status_code = 503
    return {"status": "healthy" if healthy else "degraded", "components": components}
