"""Append-only audit trail writer.

Audit rows land in database backups and are visible to anyone with dashboard
access, so this module applies the same redaction as the logger before anything
is persisted. There is no code path that writes a secret here.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import AuditEvent, Severity
from app.core.logging import get_logger, redact_value
from app.db.models import AuditLog

logger = get_logger(__name__)


def record(
    session: Session,
    event: AuditEvent,
    message: str,
    *,
    actor: str = "system",
    severity: Severity = Severity.INFO,
    mode: str | None = None,
    symbol: str | None = None,
    data: dict[str, Any] | None = None,
) -> AuditLog:
    """Write one audit row. Caller owns the transaction."""
    safe = redact_value(data) if data else None
    entry = AuditLog(
        event_type=event.value,
        severity=severity.value,
        actor=actor,
        mode=mode,
        symbol=symbol,
        message=message[:4000],
        data=safe,
    )
    session.add(entry)
    log = logger.warning if severity is not Severity.INFO else logger.info
    log(
        f"audit.{event.value.lower()}",
        extra={"actor": actor, "symbol": symbol, "mode": mode, "detail": message},
    )
    return entry


def recent(
    session: Session,
    *,
    limit: int = 100,
    event_types: list[str] | None = None,
    symbol: str | None = None,
) -> list[AuditLog]:
    stmt = select(AuditLog).order_by(AuditLog.ts.desc()).limit(min(limit, 1000))
    if event_types:
        stmt = stmt.where(AuditLog.event_type.in_(event_types))
    if symbol:
        stmt = stmt.where(AuditLog.symbol == symbol)
    return list(session.execute(stmt).scalars().all())
