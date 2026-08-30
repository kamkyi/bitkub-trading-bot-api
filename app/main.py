"""FastAPI application factory and process lifespan.

The trading engine runs as a lifespan-managed background task. No request
handler ever runs a trading loop, and no loop ever blocks a request.

Startup order matters and is deliberate:

1. Configure logging (with redaction) before anything can log.
2. Refuse to start on a fatal misconfiguration in production.
3. Run database migrations under an advisory lock.
4. Boot the engine: settings, wallet, watchlist, market data, reconciliation.
5. Start the loop — which comes up PAUSED, never trading on its own.
"""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.errors import BotError
from app.core.logging import configure_logging, get_logger, set_request_id

configure_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.runtime.engine import engine
    from app.services.cache import cache

    for warning in settings.startup_warnings():
        logger.warning("startup.configuration_warning", extra={"detail": warning})
    fatal = settings.fatal_config_errors()
    if fatal:
        for error in fatal:
            logger.critical("startup.fatal_configuration", extra={"detail": error})
        raise RuntimeError("Fatal configuration errors: " + "; ".join(fatal))

    logger.info(
        "startup.begin",
        extra={
            "env": settings.app_env,
            "trading_mode": settings.trading_mode.value,
            "live_trading_enabled": settings.live_trading_enabled,
            "credentials_configured": settings.has_exchange_credentials,
        },
    )

    try:
        await engine.boot()
        await engine.start()
    except Exception:  # noqa: BLE001 - the API must stay up so an operator can diagnose
        logger.exception("startup.engine_boot_failed")

    banner_mode = engine.mode.value.upper()
    logger.warning(
        "startup.ready",
        extra={
            "MODE": banner_mode,
            "LIVE_TRADING": "ENABLED" if settings.live_trading_enabled else "DISABLED",
            "note": "The bot starts PAUSED. Start it explicitly from the dashboard.",
        },
    )

    try:
        yield
    finally:
        logger.info("shutdown.begin")
        await engine.stop()
        await cache.aclose()
        logger.info("shutdown.complete")


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=(
            "Capital-protection-first automated trading backend for Bitkub.\n\n"
            "**Paper trading is the default.** Live trading requires environment-level "
            "switches, configured credentials, a clean emergency stop, completed "
            "reconciliation and an explicit operator confirmation after every restart."
        ),
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )

    if settings.cors_origin_list:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origin_list,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):  # noqa: ANN001, ANN202
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        set_request_id(request_id)
        try:
            response = await call_next(request)
        finally:
            set_request_id(None)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.exception_handler(BotError)
    async def bot_error_handler(_request: Request, exc: BotError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("api.error", extra={"code": exc.code, "detail": exc.message})
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": "The request payload failed validation.",
                "details": {
                    "errors": [
                        {"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]}
                        for e in exc.errors()
                    ]
                },
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(_request: Request, exc: Exception) -> JSONResponse:
        # Never leak internals to the client; the detail goes to the logs.
        logger.exception("api.unhandled_exception")
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "message": "An unexpected error occurred. Check the backend logs.",
                "details": {"error_type": type(exc).__name__},
            },
        )

    from app.api.router import api_router

    app.include_router(api_router)

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, Any]:
        return {
            "name": settings.api_title,
            "version": settings.api_version,
            "docs": "/api/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
