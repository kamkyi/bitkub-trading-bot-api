"""HTTP API: risk posture, decisions, trade plan, lifecycle, analytics, guards.

Authentication and the DB session are overridden to use the test database; the
CSRF check is the real one (cookie + header), exactly as the dashboard does it.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings as env
from app.core.enums import PolicyMode, TradingMode, VolatilityRegime
from app.db.models import Order, OrderEvent, Position, RiskDecision, Signal, Trade, User
from app.schemas.trading_settings import TradingSettings
from app.services import equity, settings_service
from app.services.risk_policy.policy import profile_for

D = Decimal
CSRF = "t" * 32


@pytest.fixture
def client(db, session_factory):
    from app.api import deps
    from app.main import app

    settings_service.ensure_initialised(db)
    db.commit()

    def _session():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[deps.db_session] = _session
    app.dependency_overrides[deps.get_current_user] = lambda: User(username="op", role="admin", is_active=True)
    test_client = TestClient(app)
    test_client.cookies.set(env.csrf_cookie_name, CSRF)
    yield test_client
    app.dependency_overrides.clear()


def post(client, url, body=None, *, csrf=True):
    headers = {env.csrf_header_name: CSRF} if csrf else {}
    return client.post(url, json=body or {}, headers=headers)


def test_paper_session_reset_requires_pause_and_clears_only_current_paper_controls(client, db):
    from app.core.enums import BotState
    from app.db.models import AuditLog, DailyPnL, PaperBalance
    from app.services import bot_state, pnl

    runtime = bot_state.get_state(db)
    runtime.state = BotState.RUNNING.value
    daily = pnl.get_or_create_daily(db, TradingMode.PAPER)
    daily.realized_gross_pnl = D("-700")
    daily.fees = D("77.98")
    daily.slippage_cost = D("34.35")
    daily.realized_net_pnl = D("-777.98")
    daily.trades_count = 3
    daily.losses = 3
    daily.consecutive_losses = 3
    daily.daily_loss_limit_hit = True
    db.commit()

    body = {"confirmation": "RESET PAPER TRADING"}
    blocked = post(client, "/api/settings/paper-session/reset", body)
    assert blocked.status_code == 409
    assert "Pause the bot" in blocked.json()["message"]

    runtime.state = BotState.PAUSED.value
    db.commit()
    response = post(client, "/api/settings/paper-session/reset", body)
    assert response.status_code == 200
    assert response.json()["daily_controls_reset"] is True
    db.expire_all()
    reset_daily = db.query(DailyPnL).filter_by(mode="paper", trade_date=daily.trade_date).one()
    assert reset_daily.realized_net_pnl == 0
    assert reset_daily.trades_count == reset_daily.losses == reset_daily.consecutive_losses == 0
    assert reset_daily.daily_loss_limit_hit is False
    assert db.query(PaperBalance).filter_by(currency="THB").one().available == D("50000")
    assert db.query(AuditLog).filter_by(event_type="PAPER_SESSION_RESET").count() == 1


def test_paper_session_reset_abandons_open_position(client, db):
    """A fresh PAPER session closes open paper positions itself (no sale, no P&L)."""
    from app.services import bot_state

    bot_state.get_state(db).state = "PAUSED"
    position = Position(symbol="BTC_THB", mode="paper", status="OPEN", base_qty=D("1"),
                        initial_base_qty=D("1"), avg_entry_price=D("100"), cost_basis=D("100"),
                        entry_fees=D("0"))
    db.add(position)
    db.commit()
    response = post(client, "/api/settings/paper-session/reset",
                    {"confirmation": "RESET PAPER TRADING"})
    assert response.status_code == 200
    db.expire_all()
    closed = db.get(Position, position.id)
    assert (closed.status, closed.base_qty, closed.exit_reason) == ("CLOSED", 0, "PAPER_RESET")
    assert db.query(Trade).count() == 0


def test_risk_status_explains_why_entries_are_blocked(client):
    body = client.get("/api/risk/status").json()
    assert body["entries_allowed"] is False
    codes = {b["code"] for b in body["blockers"]}
    assert {"BOT_NOT_RUNNING", "TRADING_DISABLED", "RECONCILIATION_REQUIRED"} <= codes
    assert body["capital"]["risk_basis"] == "ALLOCATED_CAPITAL"
    assert body["drawdown"]["tiers"][1] == {"min_drawdown_pct": "3", "risk_multiplier": "0.7"}
    assert body["policy"]["live"]["effective"] == "LEGACY"
    assert body["policy"]["paper"]["effective"] == "AUTO"
    assert body["state"] == "BLOCKED"


def test_risk_status_names_exposure_block_with_current_and_limit(client, db):
    db.add(Position(symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("299"),
                    initial_base_qty=D("299"), avg_entry_price=D("100"),
                    cost_basis=D("29900"), entry_fees=D("0"), last_price=D("100")))
    db.commit()
    body = client.get("/api/risk/status").json()
    exposure = next(block for block in body["blockers"] if block["code"] == "EXPOSURE_CAP")
    assert "29,900.00 / 30,000.00 THB" in exposure["message"]
    assert body["entries_allowed"] is False


def test_risk_status_exposes_the_auto_profile_table_read_only(client):
    policy = client.get("/api/risk/status").json()["policy"]
    assert policy["auto_version"] == "atr-auto-v2-net-profit-trail"
    by_regime = {p["regime"]: p for p in policy["auto_profiles"]}
    assert set(by_regime) == {"LOW", "NORMAL", "HIGH"}  # EXTREME has no profile: no trade
    high = by_regime["HIGH"]
    assert (high["atr_stop_multiplier"], high["atr_trail_multiplier"], high["size_multiplier"]) == ("2.2", "3.0", "0.7")
    assert (high["profit_lock_trigger_r"], high["partial_trigger_r"], high["trail_trigger_r"]) == ("1.0", "1.5", "2.0")
    assert high["partial_fraction"] == "0.33"
    assert high["partial_enabled"] is False
    assert (high["net_profit_trigger_pct"], high["net_profit_floor_pct"], high["trail_drawdown_pct"]) == ("0.7", "0.6", "1.0")


def test_risk_status_db_work_runs_off_the_event_loop(client, monkeypatch):
    # Regression: on the event loop, a query blocked on a row lock (two requests
    # creating today's daily_pnl row) froze the whole API, /health included.
    import asyncio

    from app.services import risk_status

    real_build = risk_status.build
    seen: dict[str, bool] = {}

    def spy(*args, **kwargs):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return real_build(*args, **kwargs)

    monkeypatch.setattr(risk_status, "build", spy)
    assert client.get("/api/risk/status").status_code == 200
    assert seen["on_loop"] is False


async def test_authenticated_dashboard_pages_concurrently(client, tmp_path, monkeypatch):
    """Regression for /risk/status holding the event loop during parallel page loads."""
    import asyncio

    import httpx
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    import app.db.session as session_module
    from app.api import deps
    from app.db.base import Base
    from app.main import app

    # StaticPool's single in-memory SQLite connection cannot serve concurrent
    # requests. A file database gives each request its own connection.
    database = create_engine(f"sqlite:///{tmp_path / 'pages.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(database)
    factory = sessionmaker(bind=database, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as session:
        settings_service.ensure_initialised(session)
        session.commit()
    monkeypatch.setattr(session_module, "SessionLocal", factory)

    def _session():
        with factory() as session:
            yield session

    app.dependency_overrides[deps.db_session] = _session
    pages = ("/api/risk/status", "/api/settings", "/api/analytics/policies",
             "/api/risk/decisions", "/api/bot/status")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as browser:
        responses = await asyncio.wait_for(
            asyncio.gather(*(browser.get(path) for path in pages)), timeout=10
        )
    assert [r.status_code for r in responses] == [200] * len(pages)
    database.dispose()


def test_risk_status_get_writes_nothing(client, db):
    client.get("/api/risk/status")
    db.expire_all()
    from app.db.models import EquitySnapshot, RiskStateRow

    assert db.query(RiskStateRow).count() == 0
    assert db.query(EquitySnapshot).count() == 0


def test_decisions_list_filter_and_detail(client, db):
    for outcome in ("APPROVED", "REJECTED"):
        db.add(RiskDecision(mode="paper", symbol="ETH_THB", outcome=outcome, policy_mode="AUTO",
                            reasons=[{"code": "X", "kind": "rejection", "message": "m"}], checks={},
                            policy_inputs={}, policy_profile={}, equity=D("50000")))
    db.add(RiskDecision(mode="live", symbol="ETH_THB", outcome="APPROVED", policy_mode="LEGACY",
                        reasons=[], checks={}, policy_inputs={}, policy_profile={}))
    db.commit()
    all_rows = client.get("/api/risk/decisions").json()["decisions"]
    assert len(all_rows) == 2  # live rows never appear in paper mode
    rejected = client.get("/api/risk/decisions?outcome=REJECTED").json()["decisions"]
    assert [r["outcome"] for r in rejected] == ["REJECTED"]
    detail = client.get(f"/api/risk/decisions/{rejected[0]['id']}").json()
    assert detail["decision"]["equity"] == "50000.000000000000"
    live_id = db.query(RiskDecision).filter_by(mode="live").one().id
    assert client.get(f"/api/risk/decisions/{live_id}").status_code == 404


@pytest.mark.parametrize(("code", "stage"), [
    ("RESISTANCE_TOO_CLOSE", "STRATEGY"),
    ("BELOW_MIN_POSITION", "POSITION_SIZING"),
    ("ALLOCATION_EXHAUSTED", "POSITION_SIZING"),
])
def test_historical_pre_sizing_rejection_has_reason_and_no_size(client, db, code, stage):
    row = RiskDecision(mode="paper", symbol="DOGE_THB", outcome="REJECTED", policy_mode="AUTO",
                       primary_reason_code=code,
                       reasons=[{"code": code, "kind": "rejection", "message": "Specific historical reason"}],
                       checks={}, policy_inputs={}, policy_profile={},
                       requested_quote=D("0"), approved_quote=D("0"))
    db.add(row)
    db.commit()
    result = client.get(f"/api/risk/decisions/{row.id}").json()["decision"]
    assert result["reason_code"] == code
    assert result["reason_message"] == "Specific historical reason"
    assert result["decision_stage"] == stage
    assert result["sizing_attempted"] is (code == "BELOW_MIN_POSITION")
    assert result["requested_quote"] is None and result["approved_quote"] is None


def test_approved_risk_then_pre_trade_failure_keeps_both_stages(client, db):
    row = RiskDecision(mode="paper", symbol="ETH_THB", outcome="APPROVED", policy_mode="AUTO",
                       reasons=[], checks={"portfolio_exposure": True}, policy_inputs={},
                       policy_profile={}, requested_quote=D("9000"), approved_quote=D("9000"))
    db.add(row)
    db.flush()
    db.add(Order(client_order_id="pretrade-1", idempotency_key="pretrade-1",
                 symbol="ETH_THB", side="buy", order_type="market", mode="paper",
                 status="failed", intent="ENTRY", reason="ENTRY", risk_decision_id=row.id,
                 error_code="PRICE_DRIFT", error="Price moved 2% since approval."))
    db.commit()
    result = client.get(f"/api/risk/decisions/{row.id}").json()["decision"]
    assert result["risk_status"] == "APPROVED"
    assert result["decision_status"] == "BLOCKED"
    assert result["decision_stage"] == "PRE_TRADE_CHECK"
    assert result["reason_code"] == "PRICE_DRIFT"
    assert "Price moved" in result["reason_message"]


def test_order_manager_failure_does_not_expose_raw_exchange_error(client, db):
    row = RiskDecision(mode="paper", symbol="ETH_THB", outcome="APPROVED", policy_mode="AUTO",
                       reasons=[], checks={}, policy_inputs={}, policy_profile={})
    db.add(row)
    db.flush()
    db.add(Order(client_order_id="failed-1", idempotency_key="failed-1", symbol="ETH_THB",
                 side="buy", order_type="market", mode="paper", status="rejected", intent="ENTRY",
                 reason="ENTRY", risk_decision_id=row.id, error_code="EXCHANGE_REJECTED",
                 error="secret-token-should-not-appear"))
    db.commit()
    response = client.get(f"/api/risk/decisions/{row.id}")
    assert "secret-token-should-not-appear" not in response.text
    assert response.json()["decision"]["reason_code"] == "EXCHANGE_REJECTED"


def test_null_reason_historical_decision_remains_readable(client, db):
    row = RiskDecision(mode="paper", symbol="ADA_THB", outcome="REJECTED", policy_mode="LEGACY",
                       reasons=[], checks={}, policy_inputs={}, policy_profile={})
    db.add(row)
    db.commit()
    result = client.get(f"/api/risk/decisions/{row.id}").json()["decision"]
    assert result["reason_message"]
    assert result["requested_quote"] is None


def test_duplicate_before_order_creation_is_attributed_to_order_manager(client, db):
    signal = Signal(symbol="ADA_THB", strategy="s", mode="paper", score=90,
                    decision="BUY_CANDIDATE", reasons=[], risks=[], indicators={},
                    components={"pipeline_block": {"stage": "ORDER_MANAGER", "code": "DUPLICATE_ORDER",
                                                   "message": "An entry for ADA_THB was already submitted."}})
    db.add(signal)
    db.flush()
    row = RiskDecision(mode="paper", symbol="ADA_THB", outcome="APPROVED", policy_mode="AUTO",
                       signal_id=signal.id, reasons=[], checks={}, policy_inputs={}, policy_profile={},
                       requested_quote=D("9000"), approved_quote=D("9000"))
    db.add(row)
    db.commit()
    result = client.get("/api/risk/decisions").json()["decisions"][0]
    assert result["risk_status"] == "APPROVED"
    assert result["decision_status"] == "BLOCKED"
    assert result["decision_stage"] == "ORDER_MANAGER"
    assert result["reason_code"] == "DUPLICATE_ORDER"


@pytest.mark.parametrize(("outcome", "reason_code", "expected_message"), [
    ("APPROVED", None, "Approved as proposed."),
    ("REDUCED", "REDUCED_EXPOSURE", "Reduced to fit exposure cap."),
])
def test_approved_and_reduced_decisions_keep_their_risk_outcome(
    client, db, outcome, reason_code, expected_message,
):
    reasons = ([{"code": reason_code, "kind": "reduction", "message": expected_message}]
               if reason_code else [])
    row = RiskDecision(mode="paper", symbol="ETH_THB", outcome=outcome, policy_mode="AUTO",
                       reasons=reasons, checks={"portfolio_exposure": True},
                       policy_inputs={}, policy_profile={}, requested_quote=D("9000"),
                       approved_quote=D("5900" if reason_code else "9000"))
    db.add(row)
    db.commit()
    result = client.get(f"/api/risk/decisions/{row.id}").json()["decision"]
    assert result["decision_status"] == outcome
    assert result["decision_stage"] == "RISK_MANAGER"
    assert result["reason_code"] == reason_code
    assert result["reason_message"] == expected_message
    assert result["sizing_attempted"] is True


def test_clear_drawdown_pause_needs_confirmation_and_csrf(client, db):
    equity.ensure_state(db, TradingMode.PAPER, TradingSettings()).drawdown_pause_latched = True
    db.commit()
    assert post(client, "/api/risk/drawdown-pause/clear", {"confirmation": "yes", "reason": "checked"}).status_code == 422
    assert post(client, "/api/risk/drawdown-pause/clear",
                {"confirmation": "CLEAR DRAWDOWN PAUSE", "reason": "checked"}, csrf=False).status_code == 403
    ok = post(client, "/api/risk/drawdown-pause/clear",
              {"confirmation": "CLEAR DRAWDOWN PAUSE", "reason": "reviewed losses"})
    assert ok.status_code == 200 and ok.json()["drawdown"]["drawdown_latched"] is False


def _unknown_order(db, symbol="ETH_THB") -> Order:
    order = Order(client_order_id="u1", idempotency_key="u1", symbol=symbol, side="buy",
                  order_type="market", mode="paper", status="unknown", intent="ENTRY", reason="ENTRY",
                  reference_price=D("100"), requested_quote_amount=D("1000"))
    db.add(order)
    db.commit()
    return order


def test_resolve_unknown_order_as_not_executed(client, db):
    order = _unknown_order(db)
    r = post(client, f"/api/orders/{order.id}/resolve",
             {"confirmation": "RESOLVE ORDER", "outcome": "NOT_EXECUTED", "note": "Not in Bitkub history."})
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    db.expire_all()
    steps = [e.to_status for e in db.query(OrderEvent).filter_by(order_id=order.id).order_by(OrderEvent.id)]
    assert steps == ["reconciling", "cancelled"]


def test_resolve_unknown_order_as_filled_creates_a_protected_position(client, db):
    order = _unknown_order(db)
    r = post(client, f"/api/orders/{order.id}/resolve", {
        "confirmation": "RESOLVE ORDER", "outcome": "FILLED", "note": "Filled per Bitkub history.",
        "filled_base_qty": "9.9", "filled_quote_amount": "990", "fee": "2.47", "exchange_order_id": "EX7",
    })
    assert r.status_code == 200
    db.expire_all()
    position = db.get(Position, r.json()["position_id"])
    assert position.base_qty == D("9.9") and position.stop_price < position.avg_entry_price


def test_only_unknown_orders_can_be_resolved(client, db):
    order = _unknown_order(db)
    order.status = "filled"
    db.commit()
    r = post(client, f"/api/orders/{order.id}/resolve",
             {"confirmation": "RESOLVE ORDER", "outcome": "NOT_EXECUTED", "note": "whatever it is"})
    assert r.status_code == 409


def test_order_events_timeline(client, db):
    order = _unknown_order(db)
    db.add_all([OrderEvent(order_id=order.id, from_status=None, to_status="new"),
                OrderEvent(order_id=order.id, from_status="new", to_status="submitted"),
                OrderEvent(order_id=order.id, from_status="submitted", to_status="unknown",
                           reason_code="TIMEOUT_UNKNOWN")])
    db.commit()
    events = client.get(f"/api/orders/{order.id}/events").json()["events"]
    assert [e["to"] for e in events] == ["new", "submitted", "unknown"]
    orders = client.get("/api/orders").json()["orders"]
    assert "error_code" in orders[0] and "expected_price" in orders[0]


def test_live_policy_cannot_be_switched_from_the_dashboard(client):
    r = client.put("/api/settings", json={"live_policy": "AUTO"}, headers={env.csrf_header_name: CSRF})
    assert r.status_code == 422
    assert "ADAPTIVE_POLICY_LIVE_ALLOWED" in r.json()["message"]
    settings_body = client.get("/api/settings").json()
    assert settings_body["settings"]["live_policy"] == "LEGACY"
    assert settings_body["environment"]["adaptive_policy_live_allowed"] is False


def test_recommended_settings_endpoint_is_versioned_and_keeps_live_guard(client):
    before = client.get("/api/settings").json()
    response = client.post(
        "/api/settings/recommended", headers={env.csrf_header_name: CSRF}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["version"] == before["version"] + 1
    assert body["preset"] == {
        "name": "recommended-auto-v2",
        "net_profit_trigger_pct": "0.7",
        "net_profit_floor_pct": "0.6",
        "trail_drawdown_pct": "1.0",
        "live_policy_applied": "LEGACY",
    }
    settings = body["settings"]
    assert settings["paper_policy"] == "AUTO"
    assert settings["live_policy"] == "LEGACY"
    assert settings["trading_enabled"] is False
    assert settings["allocated_capital_thb"] == before["settings"]["allocated_capital_thb"]


def test_trade_plan_levels(client, db):
    profile = profile_for(PolicyMode.AUTO, VolatilityRegime.NORMAL, TradingSettings())
    position = Position(
        symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("10"), initial_base_qty=D("10"),
        avg_entry_price=D("100"), cost_basis=D("1000"), entry_fees=D("2.5"), stop_price=D("100.7"),
        initial_stop_price=D("98"), trailing_high_price=D("103"), last_price=D("103"),
        exit_policy="ADAPTIVE", exit_stage="PROFIT_PROTECTION", breakeven_moved=True,
        risk_plan={"policy_mode": "AUTO", "policy_version": "atr-auto-v2-net-profit-trail", "profile": profile.to_dict(),
                   "regime": "NORMAL", "round_trip_cost_rate": "0.007"},
    )
    db.add(position)
    db.commit()
    plan = client.get(f"/api/positions/{position.id}/plan").json()
    assert plan["state"] == "PROFIT_PROTECTION"
    assert plan["profit_protection_level"] == "101.40"  # costs + 0.7% net
    assert plan["profit_floor_level"] == "101.30"       # costs + 0.6% net
    assert plan["partial_level"] is None
    assert plan["trailing_activation_level"] == "101.40"
    assert plan["r_now"] == "1.50"
    # Entry + 0.7% round-trip cost is BREAK-EVEN protection, not locked profit:
    # with pessimistic stop slippage a stop-out here nets about -0.03 THB.
    assert D(plan["outcome_if_stopped_now"]) == D("-0.03")
    assert plan["profit_locked"] is False

    position = db.get(Position, position.id)
    position.stop_price = D("101.5")
    db.commit()
    assert client.get(f"/api/positions/{position.id}/plan").json()["profit_locked"] is True


def test_positions_api_returns_partial_and_stopped_with_explicit_totals(client, db):
    partial = Position(
        symbol="ADA_THB", mode="paper", status="PARTIALLY_CLOSED",
        base_qty=D("50"), initial_base_qty=D("100"), avg_entry_price=D("8"),
        cost_basis=D("400"), entry_fees=D("2"), exit_fees=D("1"),
        realized_pnl=D("25"), realized_proceeds=D("425"), last_price=D("9"),
        stop_price=D("8.2"), initial_stop_price=D("7.5"),
    )
    stopped = Position(
        symbol="DOGE_THB", mode="paper", status="STOPPED_OUT",
        base_qty=D("0"), initial_base_qty=D("1000"), avg_entry_price=D("3"),
        cost_basis=D("0"), entry_fees=D("3"), exit_fees=D("3"),
        realized_pnl=D("-50"), realized_proceeds=D("2950"), last_price=D("2.95"),
        closed_at=datetime.now(UTC), exit_reason="STOP_LOSS",
    )
    db.add_all([partial, stopped])
    db.commit()

    body = client.get("/api/positions?limit=500").json()
    assert {row["status"] for row in body["positions"]} == {"PARTIALLY_CLOSED", "STOPPED_OUT"}
    assert body["summary"]["active_count"] == 1
    assert body["summary"]["historical_count"] == 1
    assert body["summary"]["status_counts"] == {"PARTIALLY_CLOSED": 1, "STOPPED_OUT": 1}
    assert D(body["summary"]["deployed_cost_basis"]) == D("400")
    assert D(body["summary"]["market_value"]) == D("450")
    historical = next(row for row in body["positions"] if row["status"] == "STOPPED_OUT")
    assert D(historical["initial_cost_basis"]) == D("3000")


def test_policy_analytics_are_deterministic(client, db):
    closed = datetime.now(UTC) - timedelta(days=1)
    for net, r, policy in [("30", "1.5", "ADAPTIVE"), ("-20", "-1", "ADAPTIVE"), ("-10", "-0.5", "LEGACY")]:
        db.add(Trade(symbol="ETH_THB", mode="paper", base_qty=D("1"), entry_price=D("100"),
                     exit_price=D("100"), gross_pnl=D(net), net_pnl=D(net), entry_fee=D("1"),
                     exit_fee=D("1"), slippage_cost=D("0.5"), opened_at=closed - timedelta(hours=2),
                     closed_at=closed, hold_seconds=7200, exit_policy=policy, r_multiple=D(r)))
    db.commit()
    body = client.get("/api/analytics/policies?days=30").json()
    adaptive = body["policies"]["ADAPTIVE"]
    assert adaptive["trades"] == 2 and adaptive["net_pnl"] == "10.00"
    assert adaptive["win_rate_pct"] == "50.00" and adaptive["profit_factor"] == "1.50"
    assert adaptive["average_r"] == "0.2500" and adaptive["expectancy_thb"] == "5.00"
    assert adaptive["average_fees"] == "2.00" and adaptive["sample_size_sufficient"] is False
    assert body["policies"]["LEGACY"]["max_consecutive_losses"] == 1


def test_no_secret_values_in_new_responses(client, monkeypatch):
    from pydantic import SecretStr

    monkeypatch.setattr(env, "bitkub_api_secret", SecretStr("SUPER-SECRET-VALUE-123"), raising=False)
    for url in ("/api/risk/status", "/api/risk/decisions", "/api/settings", "/api/analytics/policies"):
        assert "SUPER-SECRET-VALUE-123" not in client.get(url).text
