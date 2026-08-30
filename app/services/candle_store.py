"""Candle persistence.

Duplicate, out-of-order and re-delivered candles are all normal for an exchange
feed. Correctness here rests on one thing: the unique constraint
``(symbol, timeframe, open_time)`` plus a dialect-appropriate UPSERT, so
re-ingesting the same window is idempotent rather than corrupting the series.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.enums import Timeframe
from app.db.models import Candle
from app.exchanges.base import OHLCV
from app.indicators.engine import CANDLE_COLUMNS

UPSERT_BATCH = 500


def _rows_from_candles(symbol: str, timeframe: Timeframe, candles: list[OHLCV]) -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    return [
        {
            "symbol": symbol,
            "timeframe": timeframe.value,
            "open_time": c.open_time,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
            "is_closed": c.is_closed,
            "ingested_at": now,
        }
        for c in candles
    ]


def upsert_candles(
    session: Session, symbol: str, timeframe: Timeframe, candles: list[OHLCV]
) -> int:
    """Insert or update candles. Returns the number of rows written."""
    if not candles:
        return 0

    rows = _rows_from_candles(symbol, timeframe, candles)
    dialect = session.bind.dialect.name if session.bind is not None else "postgresql"
    written = 0

    for start in range(0, len(rows), UPSERT_BATCH):
        batch = rows[start : start + UPSERT_BATCH]
        if dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert as pg_insert

            stmt = pg_insert(Candle).values(batch)
            stmt = stmt.on_conflict_do_update(
                constraint="uq_candles_symbol_timeframe_open_time",
                set_={
                    "open": stmt.excluded.open,
                    "high": stmt.excluded.high,
                    "low": stmt.excluded.low,
                    "close": stmt.excluded.close,
                    "volume": stmt.excluded.volume,
                    "is_closed": stmt.excluded.is_closed,
                    "ingested_at": stmt.excluded.ingested_at,
                },
            )
        elif dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert as sqlite_insert

            stmt = sqlite_insert(Candle).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["symbol", "timeframe", "open_time"],
                set_={
                    "open": stmt.excluded.open,
                    "high": stmt.excluded.high,
                    "low": stmt.excluded.low,
                    "close": stmt.excluded.close,
                    "volume": stmt.excluded.volume,
                    "is_closed": stmt.excluded.is_closed,
                    "ingested_at": stmt.excluded.ingested_at,
                },
            )
        else:  # pragma: no cover - no other dialect is supported
            raise RuntimeError(f"Unsupported database dialect for candle upsert: {dialect}")

        session.execute(stmt)
        written += len(batch)

    return written


def latest_open_time(session: Session, symbol: str, timeframe: Timeframe) -> datetime | None:
    value = session.execute(
        select(func.max(Candle.open_time)).where(
            Candle.symbol == symbol, Candle.timeframe == timeframe.value
        )
    ).scalar_one_or_none()
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def count(session: Session, symbol: str, timeframe: Timeframe) -> int:
    return int(
        session.execute(
            select(func.count(Candle.id)).where(
                Candle.symbol == symbol, Candle.timeframe == timeframe.value
            )
        ).scalar_one()
    )


def load_candles(
    session: Session,
    symbol: str,
    timeframe: Timeframe,
    *,
    limit: int = 400,
    end: datetime | None = None,
    closed_only: bool = False,
) -> list[Candle]:
    """Most recent ``limit`` candles, returned oldest-first."""
    stmt = select(Candle).where(Candle.symbol == symbol, Candle.timeframe == timeframe.value)
    if end is not None:
        stmt = stmt.where(Candle.open_time <= end)
    if closed_only:
        stmt = stmt.where(Candle.is_closed.is_(True))
    stmt = stmt.order_by(Candle.open_time.desc()).limit(limit)
    rows = list(session.execute(stmt).scalars().all())
    rows.reverse()
    return rows


def load_frame(
    session: Session,
    symbol: str,
    timeframe: Timeframe,
    *,
    limit: int = 400,
    end: datetime | None = None,
    closed_only: bool = False,
) -> pd.DataFrame:
    """Candles as an indicator-ready DataFrame."""
    rows = load_candles(session, symbol, timeframe, limit=limit, end=end, closed_only=closed_only)
    if not rows:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    frame = pd.DataFrame(
        [
            {
                "open_time": r.open_time if r.open_time.tzinfo else r.open_time.replace(tzinfo=UTC),
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": float(r.volume),
            }
            for r in rows
        ],
        columns=CANDLE_COLUMNS,
    )
    return frame.drop_duplicates(subset="open_time", keep="last").sort_values("open_time").reset_index(drop=True)


def latest_close(session: Session, symbol: str, timeframe: Timeframe) -> tuple[Decimal, datetime] | None:
    row = session.execute(
        select(Candle)
        .where(Candle.symbol == symbol, Candle.timeframe == timeframe.value)
        .order_by(Candle.open_time.desc())
        .limit(1)
    ).scalars().first()
    if row is None:
        return None
    open_time = row.open_time if row.open_time.tzinfo else row.open_time.replace(tzinfo=UTC)
    return row.close, open_time


def prune(session: Session, symbol: str, timeframe: Timeframe, keep: int = 2000) -> int:
    """Bound storage growth. Keeps the newest ``keep`` candles per series."""
    if keep <= 0:
        raise ValueError("keep must be positive")
    # The cutoff is the keep-th newest candle. Deleting everything strictly
    # older than it leaves exactly `keep` rows.
    cutoff = session.execute(
        select(Candle.open_time)
        .where(Candle.symbol == symbol, Candle.timeframe == timeframe.value)
        .order_by(Candle.open_time.desc())
        .offset(keep - 1)
        .limit(1)
    ).scalar_one_or_none()
    if cutoff is None:
        return 0
    result = session.execute(
        delete(Candle).where(
            Candle.symbol == symbol,
            Candle.timeframe == timeframe.value,
            Candle.open_time < cutoff,
        )
    )
    return int(result.rowcount or 0)
