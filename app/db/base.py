"""SQLAlchemy declarative base, shared column types and engine/session factory.

The database is the durable source of truth for every fact that involves money.
Redis is a cache and a lock service only — losing Redis must never lose history.

Sessions are synchronous. Async call sites (the trading engine, async routes)
wrap units of work in ``asyncio.to_thread`` via :func:`app.db.session.run_db`.
This keeps transaction boundaries obvious and avoids the greenlet pitfalls of
async ORM usage in code that must not silently half-commit an order.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import DateTime, MetaData, Numeric, create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.core.config import settings

# Explicit naming convention so Alembic autogenerate produces stable, nameable
# constraints (required for reliable downgrade / ALTER in future migrations).
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}

# 30 significant digits, 12 decimal places: enough for THB millions on one side
# and satoshi-scale quantities on the other, with no binary floating point.
Money = Numeric(30, 12)
Rate = Numeric(18, 10)


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    # Any `Mapped[Decimal]` column defaults to the money-precision numeric type.
    # JSON columns declare `sa.JSON` explicitly at the column.
    type_annotation_map = {Decimal: Money}

    def as_dict(self) -> dict[str, Any]:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


def utcnow() -> datetime:
    return datetime.now(UTC)


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


def build_engine(url: str | None = None) -> Engine:
    url = url or settings.database_url
    kwargs: dict[str, Any] = {"pool_pre_ping": True, "future": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        kwargs["pool_size"] = settings.db_pool_size
        kwargs["max_overflow"] = settings.db_max_overflow
        kwargs["pool_recycle"] = 1800
    return create_engine(url, **kwargs)


engine: Engine = build_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


@event.listens_for(Engine, "connect")
def _sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """Enable foreign keys on SQLite so tests exercise the same constraints."""
    module = type(dbapi_connection).__module__
    if "sqlite" in module:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
