"""Backtesting endpoints."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession, require_csrf
from app.core.enums import PolicyMode, Timeframe
from app.core.errors import NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Backtest
from app.db.session import run_sync
from app.services import backtest as backtest_service
from app.services import settings_service
from app.services.backtest import BacktestConfig, Backtester
from app.services.strategy import registry as strategy_registry

logger = get_logger(__name__)
router = APIRouter(prefix="/backtests", tags=["backtests"])


class BacktestRequest(BaseModel):
    name: str = Field(default="", max_length=128)
    symbols: list[str] = Field(min_length=1, max_length=20)
    timeframe: str = Field(default="5m")
    strategy: str = Field(default="multi_timeframe_momentum")
    days: int = Field(default=30, ge=1, le=365)
    initial_capital: Decimal = Field(default=Decimal("50000"), gt=0)
    max_bars: int = Field(default=5000, ge=100, le=20000)
    # LEGACY reproduces the existing backtest; AUTO/MANUAL use the adaptive policy.
    policy: PolicyMode = PolicyMode.LEGACY


@router.get("")
def list_backtests(db: DbSession, _user: CurrentUser, limit: int = 50) -> dict[str, Any]:
    rows = list(
        db.execute(select(Backtest).order_by(Backtest.created_at.desc()).limit(limit)).scalars().all()
    )
    return {
        "backtests": [
            {
                "id": b.id,
                "name": b.name,
                "status": b.status,
                "strategy": b.strategy,
                "symbols": b.symbols,
                "timeframe": b.timeframe,
                "start_at": b.start_at.isoformat(),
                "end_at": b.end_at.isoformat(),
                "initial_capital": str(b.initial_capital),
                "created_at": b.created_at.isoformat(),
                "finished_at": b.finished_at.isoformat() if b.finished_at else None,
                "metrics": b.metrics,
                "error": b.error,
            }
            for b in rows
        ]
    }


@router.post("", status_code=201)
async def create_backtest(
    payload: BacktestRequest, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    """Run a backtest using the same strategy, indicators and fee model as live."""
    require_csrf(request)
    try:
        timeframe = Timeframe(payload.timeframe)
    except ValueError as exc:
        raise ValidationError(f"Unsupported timeframe '{payload.timeframe}'.") from exc
    if payload.strategy not in strategy_registry.names():
        raise ValidationError(
            f"Unknown strategy '{payload.strategy}'.",
            details={"available": strategy_registry.names()},
        )

    from app.exchanges.bitkub import symbols as sym

    symbols = [sym.normalize(s) for s in payload.symbols]
    end = datetime.now(UTC)
    start = end - timedelta(days=payload.days)
    cfg = settings_service.load(db)

    row = Backtest(
        name=payload.name or f"{payload.strategy} {','.join(symbols)} {payload.days}d",
        status="running",
        strategy=payload.strategy,
        symbols=symbols,
        timeframe=timeframe.value,
        start_at=start,
        end_at=end,
        initial_capital=payload.initial_capital,
        params={
            "days": payload.days,
            "max_bars": payload.max_bars,
            "settings_snapshot": cfg.model_dump(mode="json"),
        },
        created_by=user.username,
    )
    db.add(row)
    db.commit()
    backtest_id = row.id

    def _execute() -> dict[str, Any]:
        def _run(session) -> dict[str, Any]:  # noqa: ANN001
            settings_snapshot = settings_service.load(session)
            tester = Backtester(settings_snapshot)
            output = tester.run(
                session,
                BacktestConfig(
                    symbols=symbols,
                    timeframe=timeframe,
                    start=start,
                    end=end,
                    initial_capital=payload.initial_capital,
                    strategy_name=payload.strategy,
                    max_bars=payload.max_bars,
                    policy=payload.policy,
                ),
            )
            record = session.get(Backtest, backtest_id)
            if record is not None:
                record.status = "completed"
                record.metrics = output.metrics | {"warnings": output.warnings}
                record.trades = output.trades
                # Keep the stored curve bounded so the JSON column stays sane.
                record.equity_curve = output.equity_curve[-2000:]
                record.finished_at = utcnow()
            return {"metrics": output.metrics, "warnings": output.warnings, "trades": len(output.trades)}

        return run_sync(_run)

    try:
        result = await asyncio.to_thread(_execute)
    except Exception as exc:  # noqa: BLE001
        logger.exception("backtest.failed", extra={"backtest_id": backtest_id})
        # Bind the message now: `exc` is cleared when the except block exits, so
        # a closure over it would be referencing an unbound name.
        failure = f"{type(exc).__name__}: {exc}"

        def _fail(session, message: str = failure) -> None:  # noqa: ANN001
            record = session.get(Backtest, backtest_id)
            if record is not None:
                record.status = "failed"
                record.error = message
                record.finished_at = utcnow()

        await asyncio.to_thread(run_sync, _fail)
        raise ValidationError(f"Backtest failed: {failure}") from exc

    return {"id": backtest_id, **result}


@router.get("/{backtest_id}")
def get_backtest(backtest_id: int, db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    row = db.get(Backtest, backtest_id)
    if row is None:
        raise NotFoundError(f"Backtest {backtest_id} does not exist.")
    return {
        "id": row.id,
        "name": row.name,
        "status": row.status,
        "strategy": row.strategy,
        "symbols": row.symbols,
        "timeframe": row.timeframe,
        "start_at": row.start_at.isoformat(),
        "end_at": row.end_at.isoformat(),
        "initial_capital": str(row.initial_capital),
        "metrics": row.metrics,
        "trades": row.trades,
        "equity_curve": row.equity_curve,
        "error": row.error,
        "created_at": row.created_at.isoformat(),
        "finished_at": row.finished_at.isoformat() if row.finished_at else None,
    }


@router.get("/{backtest_id}/export.json", response_class=PlainTextResponse)
def export_json(backtest_id: int, db: DbSession, _user: CurrentUser) -> PlainTextResponse:
    row = db.get(Backtest, backtest_id)
    if row is None:
        raise NotFoundError(f"Backtest {backtest_id} does not exist.")
    body = backtest_service.to_json(row.metrics or {}, row.trades or [], row.equity_curve or [])
    return PlainTextResponse(
        body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="backtest-{backtest_id}.json"'},
    )


@router.get("/{backtest_id}/export.csv", response_class=PlainTextResponse)
def export_csv(backtest_id: int, db: DbSession, _user: CurrentUser) -> PlainTextResponse:
    row = db.get(Backtest, backtest_id)
    if row is None:
        raise NotFoundError(f"Backtest {backtest_id} does not exist.")
    return PlainTextResponse(
        backtest_service.trades_to_csv(row.trades or []),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="backtest-{backtest_id}-trades.csv"'},
    )
