"""Bot lifecycle, kill switch and restart-safety endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser, DbSession, require_csrf
from app.core.enums import ExitReason
from app.core.errors import ValidationError
from app.core.logging import get_logger
from app.db.session import run_sync
from app.services import bot_state, live_guard, pnl, settings_service
from app.services.execution.factory import effective_mode
from app.services.order_manager import open_positions

logger = get_logger(__name__)
router = APIRouter(prefix="/bot", tags=["bot"])

EMERGENCY_CONFIRMATION = "EMERGENCY STOP"
LIVE_CONFIRMATION = "ENABLE LIVE TRADING"


class StopRequest(BaseModel):
    reason: str = Field(default="Operator engaged the emergency stop.", max_length=500)
    cancel_open_orders: bool = True


class ClearStopRequest(BaseModel):
    reason: str = Field(min_length=5, max_length=500)


class LiveResumeRequest(BaseModel):
    confirmation: str = Field(description=f"Must be exactly '{LIVE_CONFIRMATION}'.")


@router.get("/status")
def status(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    from app.runtime.engine import engine

    state = bot_state.get_state(db)
    cfg = settings_service.load(db)
    mode = effective_mode()
    daily = pnl.daily_state(db, mode)
    positions = open_positions(db, mode)

    return {
        "bot": bot_state.snapshot(state),
        "mode": mode.value,
        "engine": engine.status(),
        "live_guard": live_guard.evaluate(db).to_dict(),
        "settings_summary": {
            "trading_enabled": cfg.trading_enabled,
            "strategy": cfg.selected_strategy,
            "allocated_capital_thb": str(cfg.allocated_capital_thb),
            "max_simultaneous_positions": cfg.max_simultaneous_positions,
            "daily_profit_milestone_thb": str(cfg.daily_profit_milestone_thb),
            "daily_max_loss_thb": str(cfg.daily_max_loss_thb),
            "scan_interval_seconds": cfg.scan_interval_seconds,
        },
        "today": daily.to_dict(),
        "open_positions": len(positions),
    }


@router.post("/start")
def start(request: Request, db: DbSession, user: CurrentUser) -> dict[str, Any]:
    require_csrf(request)
    state = bot_state.start(db, actor=user.username)
    db.commit()
    return {"bot": bot_state.snapshot(state)}


@router.post("/pause")
def pause(request: Request, db: DbSession, user: CurrentUser) -> dict[str, Any]:
    require_csrf(request)
    state = bot_state.pause(db, actor=user.username)
    db.commit()
    return {"bot": bot_state.snapshot(state)}


@router.post("/emergency-stop")
async def emergency_stop(
    payload: StopRequest, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Engage the kill switch. Idempotent — calling it repeatedly is safe."""
    require_csrf(request)
    state = bot_state.engage_emergency_stop(db, actor=user.username, reason=payload.reason)
    db.commit()

    cancelled: list[str] = []
    errors: list[str] = []
    if payload.cancel_open_orders:
        cancelled, errors = await _cancel_bot_orders()

    return {
        "bot": bot_state.snapshot(state),
        "cancelled_orders": cancelled,
        "cancellation_errors": errors,
        "note": (
            "New orders are blocked by the backend. Existing positions are NOT liquidated "
            "automatically — close them deliberately from the Positions page."
        ),
    }


@router.post("/clear-emergency-stop")
def clear_emergency_stop(
    payload: ClearStopRequest, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Clear the kill switch. The bot stays PAUSED and needs reconciliation."""
    require_csrf(request)
    state = bot_state.clear_emergency_stop(db, actor=user.username, reason=payload.reason)
    db.commit()
    return {
        "bot": bot_state.snapshot(state),
        "note": "The bot remains PAUSED. Reconcile, then start it explicitly.",
    }


@router.post("/reconcile")
async def reconcile(request: Request, _db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Re-compare database state against the exchange after a restart."""
    require_csrf(request)
    from app.runtime.engine import engine
    from app.services import reconciliation

    report = await reconciliation.reconcile(engine.executor, engine.mode)
    return report


@router.post("/confirm-live-resume")
def confirm_live_resume(
    payload: LiveResumeRequest, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Human confirmation required before live orders resume after a restart.

    The typed confirmation is a usability guard. The real controls are the
    environment switches and the live-trading guard, which this cannot bypass.
    """
    require_csrf(request)
    if payload.confirmation.strip() != LIVE_CONFIRMATION:
        raise ValidationError(
            f"Confirmation text must be exactly '{LIVE_CONFIRMATION}'.",
        )
    state = bot_state.confirm_live_resume(db, actor=user.username)
    db.commit()
    return {
        "bot": bot_state.snapshot(state),
        "live_guard": live_guard.evaluate(db).to_dict(),
    }


@router.post("/close-all-positions")
async def close_all_positions(request: Request, db: DbSession, user: CurrentUser) -> dict[str, Any]:
    """Deliberately close every open position. Never triggered automatically."""
    require_csrf(request)
    from app.runtime.engine import engine

    cfg = settings_service.load(db)
    mode = effective_mode()
    positions = open_positions(db, mode)
    manager = engine.order_manager(cfg)

    results = []
    for position in positions:
        price = engine.market_data.reference_price(db, position.symbol)
        outcome = await manager.close_position(
            position.id,
            reason=ExitReason.MANUAL,
            settings=cfg,
            reference_price=price,
        )
        results.append(outcome.to_dict())
    logger.warning("bot.close_all_positions", extra={"actor": user.username, "count": len(results)})
    return {"closed": results, "count": len(results)}


async def _cancel_bot_orders() -> tuple[list[str], list[str]]:
    """Cancel non-terminal orders this bot created. Best effort, always reported."""
    from sqlalchemy import select

    from app.core.enums import OrderSide, OrderStatus
    from app.db.models import Order
    from app.runtime.engine import engine

    terminal = {s.value for s in OrderStatus if s.is_terminal}

    def _load(session) -> list[dict[str, Any]]:  # noqa: ANN001
        rows = session.execute(
            select(Order).where(Order.status.notin_(list(terminal)), Order.mode == engine.mode.value)
        ).scalars().all()
        return [
            {"id": o.id, "symbol": o.symbol, "side": o.side, "exchange_order_id": o.exchange_order_id}
            for o in rows
        ]

    orders = run_sync(_load)
    cancelled: list[str] = []
    errors: list[str] = []
    for order in orders:
        if not order["exchange_order_id"]:
            continue
        try:
            ok = await engine.executor.cancel(
                order["symbol"], order["exchange_order_id"], OrderSide(order["side"])
            )
            (cancelled if ok else errors).append(f"{order['symbol']}#{order['exchange_order_id']}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{order['symbol']}#{order['exchange_order_id']}: {type(exc).__name__}")
    return cancelled, errors
