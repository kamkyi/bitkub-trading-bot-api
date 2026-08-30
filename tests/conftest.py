"""Shared test fixtures.

Tests run against an in-memory SQLite database with the real ORM models and the
real service code — no mocked persistence layer, because the constraints being
tested (unique idempotency keys, unique candle keys) live in the schema.

Redis is replaced with an in-process fake that implements the same contract,
including the ability to simulate an outage so the fail-closed behaviour is
exercised rather than assumed.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal

import pytest

os.environ.setdefault("JWT_SECRET", "test-secret-" + "0" * 40)
os.environ.setdefault("DATABASE_URL", "sqlite://")
os.environ.setdefault("TRADING_MODE", "paper")
os.environ.setdefault("LIVE_TRADING_ENABLED", "false")

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.core.enums import TradingMode  # noqa: E402
from app.db import models  # noqa: E402,F401
from app.db.base import Base  # noqa: E402
from app.schemas.trading_settings import TradingSettings  # noqa: E402


@pytest.fixture
def engine():
    """One in-memory SQLite database shared across connections in a test."""
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)
    eng.dispose()


@pytest.fixture
def session_factory(engine, monkeypatch):
    """Rebind the application's session factory to the test database."""
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    import app.db.session as session_module

    monkeypatch.setattr(session_module, "SessionLocal", factory)

    from app.services import settings_service

    settings_service.invalidate_cache()
    yield factory
    settings_service.invalidate_cache()


@pytest.fixture
def db(session_factory) -> Iterator:
    session = session_factory()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture
def settings() -> TradingSettings:
    """Permissive-but-realistic settings; individual tests tighten what they test."""
    return TradingSettings(
        allocated_capital_thb=Decimal("50000"),
        max_bot_capital_thb=Decimal("50000"),
        default_position_thb=Decimal("10000"),
        min_position_thb=Decimal("500"),
        max_position_thb=Decimal("15000"),
        max_simultaneous_positions=2,
        max_risk_per_trade_pct=Decimal("1.0"),
        daily_profit_milestone_thb=Decimal("500"),
        daily_max_loss_thb=Decimal("500"),
        min_signal_score=80,
        trading_enabled=True,
    )


class FakeCache:
    """In-process stand-in for :class:`CacheService` with the same contract."""

    def __init__(self) -> None:
        self.healthy = True
        self.available = True  # flip to False to simulate a Redis outage
        self._locks: set[str] = set()
        self._keys: dict[str, str] = {}

    async def ping(self) -> bool:
        self.healthy = self.available
        return self.healthy

    @contextlib.asynccontextmanager
    async def lock(  # noqa: ASYNC109 - mirrors the real CacheService signature
        self, name: str, *, timeout: float = 30.0, wait: float = 5.0, required: bool = True
    ) -> AsyncIterator[bool]:
        from app.core.errors import LockUnavailableError

        if not self.available:
            if required:
                raise LockUnavailableError(
                    "Redis is unavailable, so the required trading lock cannot be acquired.",
                    details={"lock": name},
                )
            yield False
            return
        if name in self._locks:
            if required:
                raise LockUnavailableError(
                    f"Trading lock '{name}' is held by another worker.", details={"lock": name}
                )
            yield False
            return
        self._locks.add(name)
        try:
            yield True
        finally:
            self._locks.discard(name)

    async def claim_idempotency_key(self, key: str, *, ttl: int = 3600) -> bool:
        if not self.available:
            return True  # database constraint becomes the backstop
        if key in self._keys:
            return False
        self._keys[key] = "1"
        return True

    async def release_idempotency_key(self, key: str) -> None:
        self._keys.pop(key, None)

    async def set_json(self, key: str, value, *, ttl: int = 60) -> None:  # noqa: ANN001
        return None

    async def get_json(self, key: str):  # noqa: ANN201
        return None

    async def info(self) -> dict:
        return {"connected": self.available, "url_scheme": "fake"}

    async def aclose(self) -> None:
        return None


@pytest.fixture
def fake_cache(monkeypatch) -> FakeCache:
    instance = FakeCache()
    import app.services.order_manager as order_manager_module

    monkeypatch.setattr(order_manager_module, "cache", instance)
    return instance


@pytest.fixture
def paper_mode() -> TradingMode:
    return TradingMode.PAPER
