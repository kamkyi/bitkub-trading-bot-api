"""System diagnostics: exchange connectivity, rate-limit usage, data coverage."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from app.api.deps import CurrentUser, DbSession
from app.core.config import settings as env
from app.core.enums import Timeframe
from app.services import candle_store, live_guard, watchlist_service
from app.services.cache import cache
from app.services.execution.factory import effective_mode
from app.services.market_data import STRATEGY_TIMEFRAMES
from app.services.strategy import registry as strategy_registry

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/status")
async def system_status(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    from app.runtime.engine import engine

    exchange = await engine.market_data.health()
    redis_info = await cache.info()

    return {
        "app": {
            "env": env.app_env,
            "version": env.api_version,
            "log_level": env.log_level,
        },
        "trading": {
            "configured_mode": env.trading_mode.value,
            "effective_mode": effective_mode().value,
            "live_trading_enabled": env.live_trading_enabled,
            "exchange_credentials_configured": env.has_exchange_credentials,
        },
        "exchange": exchange,
        "redis": redis_info,
        "engine": engine.status(),
        "live_guard": live_guard.evaluate(db).to_dict(),
        "rate_limits": engine.market_data.client.http.rate_limiter.usage_snapshot(),
        "strategies": strategy_registry.available(),
    }


@router.get("/data-coverage")
def data_coverage(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """How much candle history is stored per market and timeframe.

    Directly explains why a market may be scoring WAIT: indicators need history.
    """
    symbols = [i.symbol for i in watchlist_service.list_items(db)]
    coverage = []
    for symbol in sorted({*symbols, "BTC_THB"}):
        entry: dict[str, Any] = {"symbol": symbol, "timeframes": {}}
        for timeframe in STRATEGY_TIMEFRAMES:
            count = candle_store.count(db, symbol, timeframe)
            latest = candle_store.latest_open_time(db, symbol, timeframe)
            entry["timeframes"][timeframe.value] = {
                "candles": count,
                "latest_open_time": latest.isoformat() if latest else None,
                "sufficient_for_ema200": count >= 200,
            }
        coverage.append(entry)
    return {
        "coverage": coverage,
        "required_for_full_indicators": 200,
        "timeframes_scanned": [t.value for t in STRATEGY_TIMEFRAMES],
        "all_timeframes": [t.value for t in Timeframe],
    }
