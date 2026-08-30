"""The most important tests in the suite.

If any of these regress, the system can send a real order when it must not.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.core.config import Settings
from app.core.enums import BotState, TradingMode
from app.core.errors import LiveTradingNotAllowedError
from app.services import bot_state, live_guard, settings_service


def _configure(monkeypatch, **overrides):
    """Build a Settings object and install it everywhere the guard reads from."""
    base = {
        "trading_mode": TradingMode.LIVE,
        "live_trading_enabled": True,
        "bitkub_api_key": "key-that-looks-real",
        "bitkub_api_secret": "secret-that-looks-real",
        "require_live_resume_confirmation": True,
        "jwt_secret": "x" * 48,
    }
    base.update(overrides)
    cfg = Settings(**base)
    monkeypatch.setattr(live_guard, "env", cfg)
    return cfg


def _ready_state(db, *, confirm_resume: bool = True):
    """Put the database into the most permissive state the guard allows."""
    settings_service.ensure_initialised(db)
    settings_service.save(db, {"trading_enabled": True}, actor="test")
    state = bot_state.get_state(db)
    state.state = BotState.RUNNING.value
    state.emergency_stop = False
    state.reconciliation_required = False
    state.live_resume_confirmed = confirm_resume
    db.flush()
    return state


def test_all_conditions_met_allows_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    _ready_state(db)
    report = live_guard.evaluate(db)
    assert report.allowed is True, report.blockers
    live_guard.assert_live_trading_allowed(db)  # must not raise


@pytest.mark.parametrize(
    ("override", "expected_fragment"),
    [
        ({"trading_mode": TradingMode.PAPER}, "not 'live'"),
        ({"live_trading_enabled": False}, "LIVE_TRADING_ENABLED is false"),
        ({"bitkub_api_key": "", "bitkub_api_secret": ""}, "API key and/or secret are not configured"),
    ],
)
def test_environment_switches_block_live(db, monkeypatch, session_factory, override, expected_fragment):
    _configure(monkeypatch, **override)
    _ready_state(db)
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any(expected_fragment in b for b in report.blockers), report.blockers
    with pytest.raises(LiveTradingNotAllowedError):
        live_guard.assert_live_trading_allowed(db)


def test_live_trading_disabled_can_never_pass(db, monkeypatch, session_factory):
    """LIVE_TRADING_ENABLED=false must block regardless of any other state."""
    _configure(monkeypatch, live_trading_enabled=False)
    _ready_state(db)
    for _ in range(3):  # repeated attempts must not wear the guard down
        with pytest.raises(LiveTradingNotAllowedError):
            live_guard.assert_live_trading_allowed(db)
    assert live_guard.evaluate(db).checks["live_trading_enabled"] is False


def test_emergency_stop_blocks_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    _ready_state(db)
    bot_state.engage_emergency_stop(db, actor="test", reason="drill")
    db.flush()
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any("Emergency stop is ACTIVE" in b for b in report.blockers)


def test_paused_bot_blocks_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    state = _ready_state(db)
    state.state = BotState.PAUSED.value
    db.flush()
    assert live_guard.evaluate(db).checks["bot_running"] is False


def test_pending_reconciliation_blocks_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    state = _ready_state(db)
    state.reconciliation_required = True
    db.flush()
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any("reconciliation" in b.lower() for b in report.blockers)


def test_unconfirmed_live_resume_blocks_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    _ready_state(db, confirm_resume=False)
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any("Live resume" in b for b in report.blockers)


def test_resume_confirmation_not_required_when_disabled(db, monkeypatch, session_factory):
    _configure(monkeypatch, require_live_resume_confirmation=False)
    _ready_state(db, confirm_resume=False)
    assert live_guard.evaluate(db).allowed is True


def test_trading_disabled_in_settings_blocks_live(db, monkeypatch, session_factory):
    _configure(monkeypatch)
    _ready_state(db)
    settings_service.save(db, {"trading_enabled": False}, actor="test")
    db.flush()
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any("disabled in runtime settings" in b for b in report.blockers)


def test_guard_reports_every_blocker_not_just_the_first(db, monkeypatch, session_factory):
    _configure(monkeypatch, trading_mode=TradingMode.PAPER, live_trading_enabled=False,
               bitkub_api_key="", bitkub_api_secret="")
    _ready_state(db, confirm_resume=False)
    report = live_guard.evaluate(db)
    assert len(report.blockers) >= 4, report.blockers


def test_exception_during_evaluation_is_a_rejection(db, monkeypatch, session_factory):
    """An error inside the guard must never be read as authorisation."""
    _configure(monkeypatch)
    _ready_state(db)

    def explode(_session):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(live_guard.bot_state, "get_state", explode)
    report = live_guard.evaluate(db)
    assert report.allowed is False
    assert any("failing closed" in b for b in report.blockers)


def test_assert_raises_when_evaluate_itself_explodes(db, monkeypatch, session_factory):
    _configure(monkeypatch)

    def explode(_session):
        raise RuntimeError("total failure")

    monkeypatch.setattr(live_guard, "evaluate", explode)
    with pytest.raises(LiveTradingNotAllowedError):
        live_guard.assert_live_trading_allowed(db)


def test_paper_executor_is_selected_without_live_environment(monkeypatch):
    from app.services.execution import factory
    from app.services.execution.paper import PaperOrderExecutionService

    monkeypatch.setattr(factory, "env", Settings(trading_mode=TradingMode.PAPER, jwt_secret="x" * 48))
    assert factory.effective_mode() is TradingMode.PAPER
    assert isinstance(factory.build_executor(object()), PaperOrderExecutionService)


def test_live_executor_not_built_without_credentials(monkeypatch):
    from app.services.execution import factory
    from app.services.execution.paper import PaperOrderExecutionService

    monkeypatch.setattr(
        factory,
        "env",
        Settings(trading_mode=TradingMode.LIVE, live_trading_enabled=True, jwt_secret="x" * 48),
    )
    assert factory.effective_mode() is TradingMode.PAPER
    assert isinstance(factory.build_executor(object()), PaperOrderExecutionService)


async def test_trading_client_without_guard_refuses_to_trade():
    """A BitkubTradingClient built without a guard must refuse, not trade."""
    from app.exchanges.bitkub.trading import BitkubTradingClient

    client = BitkubTradingClient(http=object())  # no guard injected
    with pytest.raises(RuntimeError, match="Refusing to trade"):
        await client.place_market_buy("BTC_THB", Decimal("1000"), client_order_id="test")
