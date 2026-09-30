"""A fresh PAPER session abandons everything the old one was doing; LIVE never resets."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from app.core.enums import AuditEvent, BotState, ExitReason, TradingMode
from app.core.errors import ConflictError
from app.db.base import utcnow
from app.db.models import AuditLog, Order, OrderEvent, PaperBalance, Position, Trade
from app.services import bot_state, equity, order_state, paper_session, pnl
from app.services.order_manager import count_open_positions
from tests.test_portfolio import open_position, sell
from tests.test_risk_api import client, post  # noqa: F401 - fixture

D = Decimal
PAPER = TradingMode.PAPER
BODY = {"confirmation": "RESET PAPER TRADING"}
URL = "/api/settings/paper-session/reset"


def pending_order(db, symbol, status, *, mode="paper", intent="ENTRY", position_id=None) -> Order:
    order = Order(client_order_id=f"{symbol}-{status}", idempotency_key=f"{symbol}-{status}",
                  symbol=symbol, side="buy", order_type="market", mode=mode, status=status,
                  intent=intent, position_id=position_id)
    db.add(order)
    db.flush()
    return order


def dirty_paper_session(db, settings):
    """Open positions, pending orders of every kind, coins, losses and a latched drawdown."""
    bot_state.get_state(db).state = BotState.PAUSED.value
    near = open_position(db, "NEAR_THB", qty="18.23130841", price="166.92")
    partly = open_position(db, "LINK_THB", qty="100", price="100")
    sell(db, settings, partly, qty="40", price="90", fee="0", reason=ExitReason.PARTIAL_TAKE_PROFIT)
    pending_order(db, "BTC_THB", "new")
    pending_order(db, "ETH_THB", "unknown")
    pending_order(db, "NEAR_THB", "submitted", intent="EXIT", position_id=near.id)
    db.add(PaperBalance(currency="THB", available=D("31000"), reserved=D("0")))
    db.add(PaperBalance(currency="NEAR", available=D("0"), reserved=D("0")))
    db.add(PaperBalance(currency="LINK", available=D("60"), reserved=D("0")))
    daily = pnl.get_or_create_daily(db, PAPER)
    daily.realized_net_pnl = D("-777.98")
    daily.consecutive_losses = 3
    daily.daily_loss_limit_hit = True
    daily.last_loss_at = utcnow()
    risk = equity.ensure_state(db, PAPER, settings)
    risk.drawdown_pause_latched = True
    db.commit()
    return near, partly


def assert_clean(db, settings):
    db.expire_all()
    assert count_open_positions(db, PAPER) == 0
    assert order_state.active_orders(db, PAPER.value) == []
    wallet = {b.currency: b.available for b in db.query(PaperBalance).all()}
    assert wallet == {"THB": settings.paper_initial_balance_thb}
    daily = pnl.daily_state(db, PAPER)
    assert daily.realized_net_pnl == 0 and daily.trades_count == 0
    assert daily.consecutive_losses == 0 and daily.daily_loss_limit_hit is False
    assert daily.last_loss_at is None
    view = equity.view(db, PAPER, settings)
    assert view.equity == view.high_water_mark == settings.paper_initial_balance_thb
    assert view.drawdown.paused is False


# --- the service --------------------------------------------------------------------


def test_reset_abandons_positions_orders_and_coins(db, settings):
    near, partly = dirty_paper_session(db, settings)
    trades_before = db.query(Trade).count()

    summary = paper_session.reset(db, PAPER, settings, actor="op")
    db.commit()

    assert_clean(db, settings)
    assert {p["id"] for p in summary.closed_positions} == {near.id, partly.id}
    assert len(summary.cancelled_orders) == 3
    for position in (near, partly):
        db.refresh(position)
        assert position.status == "CLOSED" and position.base_qty == 0
        assert position.exit_reason == ExitReason.PAPER_RESET.value
        assert position.closed_at is not None and "paper_reset" in position.meta
    # Abandoned positions are not sold: no trade row, no win or loss booked.
    assert db.query(Trade).count() == trades_before
    events = db.query(OrderEvent).filter_by(reason_code="PAPER_RESET").all()
    assert {e.from_status for e in events} == {"new", "unknown", "submitted"}
    assert {e.to_status for e in events} == {"cancelled"}
    log = db.query(AuditLog).filter_by(event_type=AuditEvent.PAPER_SESSION_RESET.value).one()
    assert log.data["closed_positions"] and log.data["cancelled_orders"]


def test_reset_of_an_already_clean_session_is_harmless(db, settings):
    bot_state.get_state(db).state = BotState.PAUSED.value
    db.commit()
    summary = paper_session.reset(db, PAPER, settings, actor="op")
    db.commit()
    assert summary.closed_positions == [] and summary.cancelled_orders == []
    assert_clean(db, settings)


def test_old_paper_trades_no_longer_count_in_the_new_session(db, settings):
    _, partly = dirty_paper_session(db, settings)
    assert pnl.performance_metrics(db, PAPER)["trades"] == 1

    paper_session.reset(db, PAPER, settings, actor="op")
    db.commit()

    started = equity.session_started_at(db, PAPER)
    assert started is not None
    assert pnl.performance_metrics(db, PAPER)["trades"] == 0
    assert all(row.trade_date >= started.date() for row in pnl.history(db, PAPER))
    # History is kept, not deleted.
    assert db.query(Trade).filter_by(position_id=partly.id).count() == 1

    # A trade in the new session counts again.
    fresh = open_position(db, "SOL_THB", qty="1", price="100")
    sell(db, settings, fresh, qty="1", price="110", fee="0", reason=ExitReason.TAKE_PROFIT)
    db.commit()
    assert pnl.performance_metrics(db, PAPER)["trades"] == 1


def test_live_is_never_reset_by_the_service(db, settings):
    position = open_position(db, "BTC_THB", qty="1", price="100", mode=TradingMode.LIVE)
    order = pending_order(db, "BTC_THB", "open", mode="live")
    db.commit()
    with pytest.raises(ConflictError):
        paper_session.reset(db, TradingMode.LIVE, settings, actor="op")
    db.rollback()
    db.expire_all()
    assert db.get(Position, position.id).status == "OPEN"
    assert db.get(Order, order.id).status == "open"
    assert equity.session_started_at(db, TradingMode.LIVE) is None


def test_paper_reset_leaves_live_records_untouched(db, settings):
    dirty_paper_session(db, settings)
    live = open_position(db, "BTC_THB", qty="1", price="100", mode=TradingMode.LIVE)
    live_order = pending_order(db, "BTC_THB", "open", mode="live")
    db.commit()
    paper_session.reset(db, PAPER, settings, actor="op")
    db.commit()
    db.expire_all()
    assert db.get(Position, live.id).status == "OPEN"
    assert db.get(Order, live_order.id).status == "open"
    assert count_open_positions(db, TradingMode.LIVE) == 1


# --- the API --------------------------------------------------------------------------


def test_api_reset_with_open_position_and_pending_orders(client, db, settings):  # noqa: F811
    near, _ = dirty_paper_session(db, settings)
    response = post(client, URL, BODY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["reset"] is True and body["bot_state"] == "PAUSED"
    assert len(body["closed_positions"]) == 2 and len(body["cancelled_orders"]) == 3
    assert_clean(db, settings)


def test_api_reset_still_requires_pause_and_exact_confirmation(client, db, settings):  # noqa: F811
    near, _ = dirty_paper_session(db, settings)
    bot_state.get_state(db).state = BotState.RUNNING.value
    db.commit()
    assert post(client, URL, BODY).status_code == 409
    bot_state.get_state(db).state = BotState.PAUSED.value
    db.commit()
    assert post(client, URL, {"confirmation": "reset"}).status_code in (400, 422)
    db.expire_all()
    assert db.get(Position, near.id).status == "OPEN"  # nothing changed


def test_api_reset_is_refused_in_live_mode(client, db, settings, monkeypatch):  # noqa: F811
    near, _ = dirty_paper_session(db, settings)
    monkeypatch.setattr("app.api.routes.settings.effective_mode", lambda: TradingMode.LIVE)
    response = post(client, URL, BODY)
    assert response.status_code == 409
    db.expire_all()
    assert db.get(Position, near.id).status == "OPEN"
    assert db.query(AuditLog).filter_by(event_type=AuditEvent.PAPER_SESSION_RESET.value).count() == 0


def test_api_reset_requires_csrf(client, db, settings):  # noqa: F811
    dirty_paper_session(db, settings)
    assert post(client, URL, BODY, csrf=False).status_code == 403


def test_old_wallet_only_reset_endpoint_is_gone(client):  # noqa: F811
    response = post(client, "/api/settings/paper-wallet/reset", {"confirmation": "RESET PAPER WALLET"})
    assert response.status_code in (404, 405)


def test_session_start_ignores_resets_older_than_the_latest(db, settings):
    equity.rebase(db, PAPER, settings, D("50000"), reason="PAPER_RESET", actor="op")
    db.commit()
    first = equity.session_started_at(db, PAPER)
    paper_session.reset(db, PAPER, settings, actor="op")
    db.commit()
    latest = equity.session_started_at(db, PAPER)
    assert latest >= first and latest - first < timedelta(minutes=1)
