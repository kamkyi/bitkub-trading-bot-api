"""Bot state machine, emergency stop and restart safety."""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.enums import BotState, TradingMode
from app.core.errors import ConflictError
from app.db.models import AuditLog
from app.services import bot_state


def test_initial_state_is_paused(db, session_factory):
    state = bot_state.get_state(db)
    db.commit()
    assert state.state == BotState.PAUSED.value
    assert state.accepts_new_orders is False
    assert state.emergency_stop is False
    # A fresh install must reconcile before it can trade.
    assert state.reconciliation_required is True


def test_start_and_pause(db, session_factory):
    bot_state.get_state(db)
    state = bot_state.start(db, actor="tester")
    assert state.state == BotState.RUNNING.value
    assert state.accepts_new_orders is True

    state = bot_state.pause(db, actor="tester")
    assert state.state == BotState.PAUSED.value
    assert state.accepts_new_orders is False


def test_emergency_stop_blocks_new_orders(db, session_factory):
    bot_state.start(db, actor="tester")
    state = bot_state.engage_emergency_stop(db, actor="tester", reason="drill")
    assert state.state == BotState.EMERGENCY_STOP.value
    assert state.emergency_stop is True
    assert state.accepts_new_orders is False
    # It also revokes live-resume authority.
    assert state.live_resume_confirmed is False


def test_emergency_stop_is_idempotent(db, session_factory):
    first = bot_state.engage_emergency_stop(db, actor="tester", reason="one")
    stamped_at = first.emergency_stop_at
    second = bot_state.engage_emergency_stop(db, actor="tester", reason="two")
    db.commit()
    assert second.emergency_stop is True
    # The original engagement time is preserved.
    assert second.emergency_stop_at == stamped_at


def test_start_is_refused_while_stopped(db, session_factory):
    bot_state.engage_emergency_stop(db, actor="tester", reason="drill")
    state = bot_state.start(db, actor="tester")
    assert state.state == BotState.EMERGENCY_STOP.value
    assert state.accepts_new_orders is False


def test_pause_does_not_clear_the_kill_switch(db, session_factory):
    bot_state.engage_emergency_stop(db, actor="tester", reason="drill")
    state = bot_state.pause(db, actor="tester")
    assert state.emergency_stop is True
    assert state.state == BotState.EMERGENCY_STOP.value


def test_clearing_the_stop_leaves_the_bot_paused(db, session_factory):
    bot_state.engage_emergency_stop(db, actor="tester", reason="drill")
    state = bot_state.clear_emergency_stop(db, actor="tester", reason="all clear")
    db.commit()
    assert state.emergency_stop is False
    assert state.state == BotState.PAUSED.value  # never auto-resumes
    assert state.reconciliation_required is True


def test_emergency_stop_is_audited(db, session_factory):
    bot_state.engage_emergency_stop(db, actor="alice", reason="market crash")
    db.commit()
    entries = db.query(AuditLog).filter(AuditLog.event_type == "KILL_SWITCH_CHANGED").all()
    assert entries
    assert entries[0].severity == "CRITICAL"
    assert entries[0].actor == "alice"


def test_restart_pauses_the_bot(db, session_factory, monkeypatch):
    """A restart must never silently resume trading."""
    bot_state.start(db, actor="tester")
    db.commit()

    monkeypatch.setattr(
        bot_state, "env",
        Settings(require_live_resume_confirmation=True, jwt_secret="x" * 48),
    )
    state = bot_state.on_process_start(db)
    db.commit()

    assert state.state == BotState.PAUSED.value
    assert state.live_resume_confirmed is False
    assert state.reconciliation_required is True


def test_restart_preserves_the_emergency_stop(db, session_factory, monkeypatch):
    """The kill switch must survive a crash, a restart and a host reboot."""
    bot_state.engage_emergency_stop(db, actor="tester", reason="drill")
    db.commit()

    monkeypatch.setattr(bot_state, "env", Settings(jwt_secret="x" * 48))
    state = bot_state.on_process_start(db)
    db.commit()
    assert state.emergency_stop is True
    assert state.state == BotState.EMERGENCY_STOP.value


def test_live_resume_requires_reconciliation_first(db, session_factory):
    state = bot_state.get_state(db)
    state.reconciliation_required = True
    db.flush()
    with pytest.raises(ConflictError, match="Reconciliation has not completed"):
        bot_state.confirm_live_resume(db, actor="tester")


def test_live_resume_after_reconciliation(db, session_factory):
    bot_state.mark_reconciled(db, {"ok": True})
    state = bot_state.confirm_live_resume(db, actor="tester")
    db.commit()
    assert state.live_resume_confirmed is True
    assert state.live_resume_confirmed_by == "tester"


def test_snapshot_exposes_no_secrets(db, session_factory):
    snapshot = bot_state.snapshot(bot_state.get_state(db))
    serialised = str(snapshot).lower()
    for forbidden in ("secret", "password", "api_key", "token"):
        assert forbidden not in serialised


def test_error_state_stops_new_orders(db, session_factory):
    bot_state.start(db, actor="tester")
    state = bot_state.set_error(db, error="market data pipeline failed")
    db.commit()
    assert state.state == BotState.ERROR.value
    assert state.accepts_new_orders is False


async def test_reconciliation_clears_stale_paper_orders(db, session_factory):
    """A restart mid-order leaves a non-terminal row; reconciliation resolves it."""
    from app.core.enums import OrderStatus
    from app.db.models import Order
    from app.services import reconciliation

    db.add(
        Order(
            client_order_id="stale-1", idempotency_key="stale-1", symbol="ETH_THB",
            side="buy", order_type="market", mode="paper", status=OrderStatus.SUBMITTED.value,
        )
    )
    db.commit()

    class StubExecutor:
        async def available_quote_balance(self, quote_asset: str = "THB"):
            from decimal import Decimal

            return Decimal("50000")

    report = await reconciliation.reconcile(StubExecutor(), TradingMode.PAPER)
    assert report["ok"] is True
    assert any(d["type"] == "stale_paper_order" for d in report["discrepancies"])

    db.expire_all()
    assert db.query(Order).one().status == OrderStatus.FAILED.value
    assert bot_state.get_state(db).reconciliation_required is False
