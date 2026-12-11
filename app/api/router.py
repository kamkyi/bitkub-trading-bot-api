"""Aggregate API router. Everything is mounted under /api."""

from fastapi import APIRouter

from app.api.routes import (
    agent,
    analysis,
    analytics,
    auth,
    backtests,
    bot,
    health,
    pnl,
    risk,
    settings,
    system,
    trading_data,
    watchlist,
)

api_router = APIRouter(prefix="/api")

api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(bot.router)
api_router.include_router(watchlist.router)
api_router.include_router(trading_data.router)
api_router.include_router(pnl.router)
api_router.include_router(settings.router)
api_router.include_router(analysis.router)
api_router.include_router(backtests.router)
api_router.include_router(system.router)
api_router.include_router(risk.router)
api_router.include_router(analytics.router)
api_router.include_router(agent.router)
