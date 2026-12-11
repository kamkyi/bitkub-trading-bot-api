"""Policy performance analytics (LEGACY vs ADAPTIVE), per trading mode."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from app.api.deps import CurrentUser, DbSession
from app.services import policy_analytics
from app.services.execution.factory import effective_mode

router = APIRouter(tags=["analytics"])


@router.get("/analytics/policies")
def policies(
    db: DbSession, _user: CurrentUser, days: int = Query(default=30, ge=1, le=365)
) -> dict[str, Any]:
    return policy_analytics.by_policy(db, effective_mode(), days=days)
