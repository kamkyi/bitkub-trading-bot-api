"""Session helpers for both sync (FastAPI) and async (engine loop) call sites."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from sqlalchemy.orm import Session

from app.db.base import SessionLocal


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope. Commits on success, rolls back on any exception."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    """FastAPI dependency. The route handler owns commit semantics."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def run_sync[T](fn: Callable[[Session], T]) -> T:
    """Run a unit of work in its own transaction."""
    with session_scope() as session:
        return fn(session)


async def run_db[T](fn: Callable[[Session], T]) -> T:
    """Run a unit of work in a worker thread, from async code."""
    return await asyncio.to_thread(run_sync, fn)
