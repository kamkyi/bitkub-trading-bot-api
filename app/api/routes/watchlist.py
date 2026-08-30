"""Dynamic watchlist and market catalogue endpoints."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser, DbSession, require_csrf
from app.services import watchlist_service

router = APIRouter(tags=["watchlist"])


class WatchlistItemIn(BaseModel):
    symbol: str = Field(min_length=3, max_length=32)
    enabled: bool = True
    priority: int = Field(default=100, ge=1, le=10000)
    strategy_name: str | None = None
    min_score_override: int | None = Field(default=None, ge=0, le=100)
    max_position_thb_override: Decimal | None = Field(default=None, gt=0)
    notes: str | None = Field(default=None, max_length=512)


class WatchlistItemPatch(BaseModel):
    enabled: bool | None = None
    paused: bool | None = None
    priority: int | None = Field(default=None, ge=1, le=10000)
    strategy_name: str | None = None
    min_score_override: int | None = Field(default=None, ge=0, le=100)
    max_position_thb_override: Decimal | None = Field(default=None, gt=0)
    notes: str | None = Field(default=None, max_length=512)


class PauseRequest(BaseModel):
    minutes: int = Field(default=60, ge=0, le=10080)


@router.get("/watchlist")
def list_watchlist(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    items = watchlist_service.list_items(db)
    return {
        "items": [watchlist_service.to_dict(i) for i in items],
        "active_count": sum(1 for i in items if i.is_active),
        "max_items": watchlist_service.MAX_WATCHLIST_SIZE,
    }


@router.post("/watchlist", status_code=201)
def add_watchlist_item(
    payload: WatchlistItemIn, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    require_csrf(request)
    item = watchlist_service.add_item(
        db, payload.model_dump(exclude_none=False), actor=user.username
    )
    db.commit()
    return watchlist_service.to_dict(item)


@router.put("/watchlist/{item_id}")
def update_watchlist_item(
    item_id: int, payload: WatchlistItemPatch, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    require_csrf(request)
    item = watchlist_service.update_item(
        db, item_id, payload.model_dump(exclude_unset=True), actor=user.username
    )
    db.commit()
    return watchlist_service.to_dict(item)


@router.post("/watchlist/{item_id}/pause")
def pause_watchlist_item(
    item_id: int, payload: PauseRequest, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    require_csrf(request)
    item = watchlist_service.pause_item(db, item_id, payload.minutes, actor=user.username)
    db.commit()
    return watchlist_service.to_dict(item)


@router.delete("/watchlist/{item_id}")
def remove_watchlist_item(
    item_id: int, request: Request, db: DbSession, user: CurrentUser
) -> dict[str, Any]:
    require_csrf(request)
    symbol = watchlist_service.remove_item(db, item_id, actor=user.username)
    db.commit()
    return {"removed": symbol}


@router.get("/markets")
def list_markets(
    db: DbSession,
    _user: CurrentUser,
    q: str = Query(default="", max_length=32, description="Symbol substring filter"),
    limit: int = Query(default=100, ge=1, le=200),
) -> dict[str, Any]:
    """Search the exchange catalogue. Backend-validated source for the UI picker."""
    return {"markets": watchlist_service.search_markets(db, q, limit=limit)}


@router.post("/markets/refresh")
async def refresh_markets(request: Request, _db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    require_csrf(request)
    from app.runtime.engine import engine

    count = await engine.market_data.refresh_markets()
    await engine.market_data.refresh_tickers()
    return {"markets_refreshed": count}
