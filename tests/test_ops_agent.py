"""Ops Agent: permissions, detection (replay scenarios), grounding, fail-closed fallback."""

from __future__ import annotations

import ast
import pathlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from types import SimpleNamespace as NS

import pytest

from app.agent import detectors, runner
from app.agent.schemas import OpsReport
from app.agent.validator import validate
from app.db.models import AgentRun, BotRuntimeState, Order, Position, RiskDecision

NOW = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
AGENT_DIR = pathlib.Path(__file__).resolve().parents[1] / "app" / "agent"
FORBIDDEN = ("app.services.order_manager", "app.services.execution", "app.exchanges", "app.runtime",
             "app.services.position_manager", "app.services.settings_service")


# -- permissions ---------------------------------------------------------------

def test_agent_package_cannot_reach_trading_or_settings_code():
    for path in AGENT_DIR.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for n in names:
                assert not n.startswith(FORBIDDEN), f"{path.name} imports {n}"


def test_tools_do_not_write(db):
    before = {t: db.execute(__import__("sqlalchemy").text(f"select count(*) from {t}")).scalar()
              for t in ("orders", "positions", "bot_settings", "bot_runtime_state")}
    runner.collect(db, "paper", NOW)
    assert not db.new and not db.dirty and not db.deleted
    after = {t: db.execute(__import__("sqlalchemy").text(f"select count(*) from {t}")).scalar() for t in before}
    assert before == after


# -- replay scenarios (eval set for detection) -----------------------------------

def _runtime(db, **kw):
    row = BotRuntimeState(id=1, state="RUNNING", emergency_stop=False, reconciliation_required=False,
                          last_heartbeat_at=NOW - timedelta(seconds=10))
    for k, v in kw.items():
        setattr(row, k, v)
    db.add(row)


def _position(db, symbol="ETH_THB", price_age=30):
    db.add(Position(symbol=symbol, mode="paper", status="OPEN", base_qty=D("1"), initial_base_qty=D("1"),
                    avg_entry_price=D("100"), cost_basis=D("100"), entry_fees=D("0"), stop_price=D("98"),
                    initial_stop_price=D("98"), last_price=D("101"),
                    last_price_at=NOW - timedelta(seconds=price_age)))


SCENARIOS = {
    # Real incident: socket connected but silent -> open position on an old price.
    "silent_websocket": (lambda db: (_runtime(db), _position(db, price_age=900)), {"STALE_PRICE_OPEN_POSITION"}),
    # Real incident class: engine wedged (event loop blocked) while state says RUNNING.
    "frozen_engine": (lambda db: _runtime(db, last_heartbeat_at=NOW - timedelta(minutes=20)), {"HEARTBEAT_STALE"}),
    "unknown_order": (lambda db: (_runtime(db), db.add(Order(
        client_order_id="c1", idempotency_key="k1", symbol="BTC_THB", side="buy", order_type="limit",
        mode="paper", status="unknown", created_at=NOW - timedelta(minutes=2)))), {"STUCK_ORDER"}),
    "emergency_stop": (lambda db: _runtime(db, emergency_stop=True, emergency_stop_reason="manual"),
                       {"EMERGENCY_STOP_ACTIVE"}),
    "rejection_spike": (lambda db: (_runtime(db), [db.add(RiskDecision(
        mode="paper", symbol="SOL_THB", outcome="REJECTED", primary_reason_code="STOP_TOO_WIDE", policy_mode="AUTO",
        created_at=NOW - timedelta(hours=1))) for _ in range(12)]), {"REJECTION_SPIKE"}),
    "healthy": (lambda db: (_runtime(db), _position(db)), set()),
}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_replay_scenario_detection(db, name):
    setup, expected = SCENARIOS[name]
    try:
        setup(db)
        db.flush()
    except Exception as exc:  # a fixture that needs columns this schema lacks is a test bug
        pytest.fail(f"scenario setup failed: {exc}")
    found = {f.code for f in detectors.detect(runner.collect(db, "paper", NOW))}
    assert found == expected  # recall AND no false alarms


# -- grounding / coverage ------------------------------------------------------------

def _report(**kw):
    base = {"headline": "h", "overall_status": "CRITICAL", "summary": "s", "proposals": [],
            "findings": [{"detector_id": "pos-1-stale", "severity": "CRITICAL", "title": "t",
                          "likely_cause": "c", "recommended_check": "r",
                          "evidence": [{"tool": "get_open_positions", "field": "price_age_s", "value": "900"}]}]}
    base.update(kw)
    return OpsReport.model_validate(base)


def _stale_data():
    data = {"get_open_positions": {"positions": [{"id": 1, "symbol": "ETH_THB", "price_age_s": 900}]}}
    return data, detectors.detect(data)


def test_grounded_report_passes():
    data, f = _stale_data()
    assert validate(_report(), data, f) == []


def test_invented_number_is_rejected():
    data, f = _stale_data()
    bad = _report()
    bad.findings[0].evidence[0].value = "45"
    assert any("not present" in e for e in validate(bad, data, f))


def test_missing_critical_is_rejected():
    data, f = _stale_data()
    assert any("not addressed" in e for e in validate(_report(findings=[], overall_status="CRITICAL"), data, f))


# -- end-to-end with a scripted model --------------------------------------------------

class ScriptedClient:
    def __init__(self, report_input, fail=None):
        self.report_input, self.fail, self.calls = report_input, fail, 0

    def create(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise self.fail
        usage = NS(input_tokens=1000, output_tokens=200)
        if self.calls == 1:
            return NS(stop_reason="tool_use", usage=usage, model="claude-opus-5-5",
                      content=[NS(type="tool_use", id="t1", name="get_open_positions", input={})])
        return NS(stop_reason="tool_use", usage=usage, model="claude-opus-5-5",
                  content=[NS(type="tool_use", id="t2", name="submit_report", input=self.report_input)])


def _seed_stale(db):
    _runtime(db)
    _position(db, price_age=900)
    db.flush()
    return db.query(Position).one().id


def test_run_ok_is_persisted_with_cost(db):
    pid = _seed_stale(db)
    good = _report().model_dump()
    good["findings"][0]["detector_id"] = f"pos-{pid}-stale"
    row = runner.run(db, "paper", client=ScriptedClient(good), now=NOW)
    assert row.status == "OK" and row.input_tokens == 2000 and float(row.cost_usd) > 0
    assert db.query(AgentRun).count() == 1


def test_hallucinated_report_falls_back_to_detectors(db):
    pid = _seed_stale(db)
    bad = _report().model_dump()
    bad["findings"][0]["detector_id"] = f"pos-{pid}-stale"
    bad["findings"][0]["evidence"][0]["value"] = "12"
    row = runner.run(db, "paper", client=ScriptedClient(bad), now=NOW)
    assert row.status == "DEGRADED" and row.validation_errors
    assert row.report["overall_status"] == "CRITICAL"  # operator still sees the problem


def test_api_outage_falls_back_to_detectors(db):
    _seed_stale(db)
    row = runner.run(db, "paper", client=ScriptedClient(None, fail=TimeoutError("api down")), now=NOW)
    assert row.status == "DEGRADED" and "TimeoutError" in row.degraded_reason
    assert row.report["findings"][0]["severity"] == "CRITICAL"
