"""The central live-trading guard.

**Every** real-money order in this codebase passes through
:func:`assert_live_trading_allowed`. There is no second path, no "just this
once" branch and no fallback that quietly downgrades a rejected live order into
a paper order — a rejection raises :class:`LiveTradingNotAllowedError` and the
caller surfaces it.

All conditions must hold simultaneously:

1. ``TRADING_MODE=live``                       (environment, needs shell access)
2. ``LIVE_TRADING_ENABLED=true``               (environment, needs shell access)
3. Both Bitkub API credentials are present     (environment)
4. The emergency stop is clear                 (database)
5. Bot state is RUNNING                        (database)
6. Restart reconciliation has completed        (database)
7. Live resume has been confirmed by a human   (database, if required)
8. Trading is enabled in runtime settings      (database)
9. Runtime settings load and validate          (database)

If any check raises rather than returning cleanly, that is itself a rejection:
an exception is never interpreted as authorisation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import AuditEvent, BotState, Severity, TradingMode
from app.core.errors import LiveTradingNotAllowedError
from app.core.logging import get_logger
from app.db.session import run_sync
from app.services import audit, bot_state, settings_service

logger = get_logger(__name__)


@dataclass(slots=True)
class LiveGuardReport:
    allowed: bool
    blockers: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "blockers": self.blockers, "checks": self.checks}


def evaluate(session: Session) -> LiveGuardReport:
    """Run every condition and report all failures, not just the first."""
    checks: dict[str, bool] = {}
    blockers: list[str] = []

    def check(name: str, ok: bool, message: str) -> None:
        checks[name] = ok
        if not ok:
            blockers.append(message)

    check(
        "trading_mode_live",
        env.trading_mode is TradingMode.LIVE,
        f"TRADING_MODE is '{env.trading_mode.value}', not 'live'.",
    )
    check(
        "live_trading_enabled",
        env.live_trading_enabled,
        "LIVE_TRADING_ENABLED is false.",
    )
    check(
        "exchange_credentials",
        env.has_exchange_credentials,
        "Bitkub API key and/or secret are not configured.",
    )

    try:
        state = bot_state.get_state(session)
    except Exception as exc:  # noqa: BLE001 - unknown state is a rejection
        logger.exception("live_guard.state_unavailable")
        return LiveGuardReport(
            allowed=False,
            blockers=[f"Bot runtime state could not be read ({type(exc).__name__}); failing closed."],
            checks={**checks, "runtime_state_readable": False},
        )

    check("runtime_state_readable", True, "")
    check("emergency_stop_clear", not state.emergency_stop, "Emergency stop is ACTIVE.")
    check(
        "bot_running",
        state.state == BotState.RUNNING.value,
        f"Bot state is '{state.state}', not RUNNING.",
    )
    check(
        "reconciled",
        not state.reconciliation_required,
        "Exchange/database reconciliation has not completed since the last restart.",
    )
    check(
        "live_resume_confirmed",
        state.live_resume_confirmed or not env.require_live_resume_confirmation,
        "Live resume has not been confirmed by an operator since the last restart.",
    )

    try:
        cfg = settings_service.load(session)
    except Exception as exc:  # noqa: BLE001 - unreadable config is a rejection
        logger.exception("live_guard.settings_unavailable")
        checks["settings_valid"] = False
        blockers.append(f"Trading settings could not be loaded ({type(exc).__name__}); failing closed.")
        return LiveGuardReport(allowed=False, blockers=blockers, checks=checks)

    check("settings_valid", True, "")
    check("trading_enabled_setting", cfg.trading_enabled, "Trading is disabled in runtime settings.")

    blockers = [b for b in blockers if b]
    return LiveGuardReport(allowed=not blockers, blockers=blockers, checks=checks)


def assert_live_trading_allowed(session: Session, *, context: str = "order") -> None:
    """Raise :class:`LiveTradingNotAllowedError` unless every condition holds."""
    try:
        report = evaluate(session)
    except Exception as exc:  # noqa: BLE001 - never let an error mean "yes"
        logger.exception("live_guard.evaluation_failed", extra={"context": context})
        raise LiveTradingNotAllowedError(
            "Live-trading guard evaluation failed; refusing to trade.",
            details={"context": context, "error_type": type(exc).__name__},
        ) from exc

    if report.allowed:
        return

    try:
        audit.record(
            session,
            AuditEvent.LIVE_GUARD_REJECTED,
            f"Live trading blocked for {context}: " + " | ".join(report.blockers),
            actor="system:live_guard",
            severity=Severity.CRITICAL,
            mode=env.trading_mode.value,
            data=report.to_dict(),
        )
    except Exception:  # noqa: BLE001 - auditing must not swallow the rejection
        logger.exception("live_guard.audit_failed")

    logger.critical("live_guard.rejected", extra={"context": context, "blockers": report.blockers})
    raise LiveTradingNotAllowedError(
        "Live trading is not permitted: " + " ".join(report.blockers),
        details=report.to_dict(),
    )


async def guard_callable(context: str = "order") -> None:
    """Async adapter injected into :class:`BitkubTradingClient`.

    Opens its own short-lived session so the guard is re-evaluated against
    *current* persisted state at the moment of the order, not against a snapshot
    taken when the request began.
    """
    import asyncio

    def _check(session: Session) -> None:
        assert_live_trading_allowed(session, context=context)

    await asyncio.to_thread(run_sync, _check)


def status() -> dict[str, Any]:
    """Report for the dashboard. Never includes credential values."""

    def _report(session: Session) -> dict[str, Any]:
        report = evaluate(session)
        return {
            **report.to_dict(),
            "trading_mode": env.trading_mode.value,
            "live_trading_enabled": env.live_trading_enabled,
            "credentials_configured": env.has_exchange_credentials,
            "require_live_resume_confirmation": env.require_live_resume_confirmation,
        }

    return run_sync(_report)
