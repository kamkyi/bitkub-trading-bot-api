"""Ops Agent: view runs (any user), trigger a run (admin). Nothing here trades."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select

from app.agent import runner
from app.api.deps import AdminUser, CurrentUser, DbSession, require_csrf
from app.db.models import AgentRun
from app.services.execution.factory import effective_mode

router = APIRouter(tags=["agent"])


def _view(r: AgentRun) -> dict[str, Any]:
    return {
        "id": r.id, "started_at": r.started_at.isoformat(), "mode": r.mode, "trigger": r.trigger,
        "model": r.model, "status": r.status, "degraded_reason": r.degraded_reason,
        "report": r.report, "detector_findings": r.detector_findings,
        "validation_errors": r.validation_errors, "tool_calls": r.tool_calls,
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "cost_usd": float(r.cost_usd), "latency_ms": r.latency_ms,
    }


@router.get("/agent/runs")
def runs(db: DbSession, _user: CurrentUser, limit: int = Query(20, ge=1, le=100)) -> list[dict[str, Any]]:
    rows = db.execute(select(AgentRun).order_by(AgentRun.id.desc()).limit(limit)).scalars().all()
    return [_view(r) for r in rows]


@router.post("/agent/run")
async def trigger(request: Request, db: DbSession, user: AdminUser) -> dict[str, Any]:
    require_csrf(request)
    mode = effective_mode().value

    def _run() -> dict[str, Any]:
        row = runner.run(db, mode, trigger=f"dashboard:{user.username}")
        db.commit()
        return _view(row)

    return await run_in_threadpool(_run)
