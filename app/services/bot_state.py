"""Bot runtime state and the emergency kill switch.

State is a persisted row, never an inference from "does a background task
object happen to exist". Two consequences that matter:

* An emergency stop survives a process crash, a container restart and a host
  reboot. Recovering from it is always an explicit human action.
* A restart never silently resumes live trading: the live-resume gate is
  cleared on every start when ``REQUIRE_LIVE_RESUME_CONFIRMATION`` is set.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import AuditEvent, BotState, Severity
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import RUNTIME_STATE_ID, BotRuntimeState
from app.services import audit

logger = get_logger(__name__)


def get_state(session: Session) -> BotRuntimeState:
    """Fetch (creating if absent) the single runtime-state row."""
    row = session.get(BotRuntimeState, RUNTIME_STATE_ID)
    if row is None:
        row = BotRuntimeState(
            id=RUNTIME_STATE_ID,
            state=BotState.PAUSED.value,
            emergency_stop=False,
            live_resume_confirmed=False,
            reconciliation_required=True,
        )
        session.add(row)
        session.flush()
        logger.info("bot_state.created", extra={"state": row.state})
    return row


def on_process_start(session: Session) -> BotRuntimeState:
    """Apply restart safety rules. Called once from the app lifespan.

    The bot always comes up PAUSED after an unexpected restart. Market data and
    the API keep running; what is withheld is the authority to open new risk.
    """
    row = get_state(session)
    previous_state = row.state

    if env.require_live_resume_confirmation:
        row.live_resume_confirmed = False
        row.live_resume_confirmed_at = None
        row.live_resume_confirmed_by = None

    row.reconciliation_required = True
    row.started_at = utcnow()
    row.last_heartbeat_at = utcnow()

    if row.emergency_stop:
        row.state = BotState.EMERGENCY_STOP.value
    else:
        row.state = BotState.PAUSED.value

    audit.record(
        session,
        AuditEvent.BOT_STATE_CHANGED,
        f"Process started. State {previous_state} -> {row.state}. "
        f"New orders are paused pending reconciliation"
        + (" and live-resume confirmation." if env.require_live_resume_confirmation else "."),
        actor="system:startup",
        severity=Severity.WARNING,
        data={
            "previous_state": previous_state,
            "state": row.state,
            "emergency_stop": row.emergency_stop,
            "require_live_resume_confirmation": env.require_live_resume_confirmation,
        },
    )
    return row


def _transition(
    session: Session, row: BotRuntimeState, new_state: BotState, *, actor: str, reason: str
) -> BotRuntimeState:
    previous = row.state
    row.state = new_state.value
    audit.record(
        session,
        AuditEvent.BOT_STATE_CHANGED,
        f"Bot state {previous} -> {new_state.value}: {reason}",
        actor=actor,
        severity=Severity.WARNING,
        data={"previous_state": previous, "state": new_state.value},
    )
    logger.info("bot_state.transition", extra={"from": previous, "to": new_state.value, "actor": actor})
    return row


def start(session: Session, *, actor: str) -> BotRuntimeState:
    """Move to RUNNING. Refused while the kill switch is engaged."""
    row = get_state(session)
    if row.emergency_stop:
        _transition(
            session, row, BotState.EMERGENCY_STOP, actor=actor,
            reason="Start refused: emergency stop is active and must be cleared explicitly.",
        )
        return row
    return _transition(session, row, BotState.RUNNING, actor=actor, reason="Operator started the bot.")


def pause(session: Session, *, actor: str, reason: str = "Operator paused the bot.") -> BotRuntimeState:
    row = get_state(session)
    if row.emergency_stop:
        return row
    return _transition(session, row, BotState.PAUSED, actor=actor, reason=reason)


def set_error(session: Session, *, error: str, actor: str = "system") -> BotRuntimeState:
    row = get_state(session)
    row.last_error = error[:4000]
    row.last_error_at = utcnow()
    if not row.emergency_stop:
        _transition(session, row, BotState.ERROR, actor=actor, reason=f"Unrecoverable error: {error[:200]}")
    return row


def engage_emergency_stop(
    session: Session, *, actor: str, reason: str = "Emergency stop engaged."
) -> BotRuntimeState:
    """Idempotent kill switch. Calling it twice is safe and changes nothing."""
    row = get_state(session)
    already = row.emergency_stop
    row.emergency_stop = True
    row.emergency_stop_reason = reason[:2000]
    row.emergency_stop_by = actor
    if not already:
        row.emergency_stop_at = utcnow()
    row.state = BotState.EMERGENCY_STOP.value
    # An emergency stop also revokes live-resume authority.
    row.live_resume_confirmed = False

    audit.record(
        session,
        AuditEvent.KILL_SWITCH_CHANGED,
        ("Emergency stop re-affirmed (already active)." if already else f"EMERGENCY STOP ENGAGED: {reason}"),
        actor=actor,
        severity=Severity.CRITICAL,
        data={"already_active": already, "reason": reason},
    )
    logger.critical("bot_state.emergency_stop", extra={"actor": actor, "already_active": already})
    return row


def clear_emergency_stop(session: Session, *, actor: str, reason: str) -> BotRuntimeState:
    """Clear the kill switch. Leaves the bot PAUSED — never auto-resumes."""
    row = get_state(session)
    if not row.emergency_stop:
        return row
    row.emergency_stop = False
    row.emergency_stop_reason = None
    row.emergency_stop_at = None
    row.emergency_stop_by = None
    row.state = BotState.PAUSED.value
    row.reconciliation_required = True
    audit.record(
        session,
        AuditEvent.KILL_SWITCH_CHANGED,
        f"Emergency stop cleared: {reason}. Bot remains PAUSED and requires reconciliation.",
        actor=actor,
        severity=Severity.CRITICAL,
        data={"reason": reason},
    )
    return row


def confirm_live_resume(session: Session, *, actor: str) -> BotRuntimeState:
    """Human confirmation that exchange state has been reviewed after a restart."""
    row = get_state(session)
    if row.reconciliation_required:
        from app.core.errors import ConflictError

        raise ConflictError(
            "Reconciliation has not completed. Reconcile exchange state before confirming live resume."
        )
    row.live_resume_confirmed = True
    row.live_resume_confirmed_at = utcnow()
    row.live_resume_confirmed_by = actor
    audit.record(
        session,
        AuditEvent.LIVE_RESUME_CONFIRMED,
        "Live trading resume confirmed by operator after restart.",
        actor=actor,
        severity=Severity.CRITICAL,
    )
    return row


def mark_reconciled(session: Session, report: dict[str, Any], *, actor: str = "system") -> BotRuntimeState:
    row = get_state(session)
    row.reconciliation_required = False
    row.last_reconciled_at = utcnow()
    row.reconciliation_report = report
    audit.record(
        session,
        AuditEvent.RECONCILIATION,
        "Exchange/database reconciliation completed.",
        actor=actor,
        data=report,
    )
    return row


def heartbeat(session: Session, *, scanned: bool = False) -> None:
    row = get_state(session)
    now = utcnow()
    row.last_heartbeat_at = now
    if scanned:
        row.last_scan_at = now


def snapshot(row: BotRuntimeState) -> dict[str, Any]:
    """Non-sensitive view for the API."""

    def iso(value: datetime | None) -> str | None:
        return value.isoformat() if value else None

    return {
        "state": row.state,
        "accepts_new_orders": row.accepts_new_orders,
        "emergency_stop": row.emergency_stop,
        "emergency_stop_reason": row.emergency_stop_reason,
        "emergency_stop_at": iso(row.emergency_stop_at),
        "emergency_stop_by": row.emergency_stop_by,
        "live_resume_confirmed": row.live_resume_confirmed,
        "live_resume_confirmed_at": iso(row.live_resume_confirmed_at),
        "reconciliation_required": row.reconciliation_required,
        "last_reconciled_at": iso(row.last_reconciled_at),
        "started_at": iso(row.started_at),
        "last_heartbeat_at": iso(row.last_heartbeat_at),
        "last_scan_at": iso(row.last_scan_at),
        "last_error": row.last_error,
        "last_error_at": iso(row.last_error_at),
    }
