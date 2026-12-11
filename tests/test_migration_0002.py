"""Migration 0002: additive, reversible, and in sync with the ORM models."""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from alembic import command
from app.db import models  # noqa: F401 - registers tables
from app.db.base import Base

API_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def alembic_sqlite(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'migrate.db'}"
    from app.core import config as config_module

    monkeypatch.setattr(config_module.settings, "database_url", url)
    cfg = Config(str(API_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(API_ROOT / "alembic"))
    return cfg, url


def _seed_v1_rows(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO positions (id, symbol, mode, status, base_qty, initial_base_qty, avg_entry_price, "
            "cost_basis, entry_fees, exit_fees, realized_pnl, realized_proceeds, trailing_active, "
            "breakeven_moved, partial_tp_taken, opened_at, updated_at) VALUES "
            "(1, 'ETH_THB', 'paper', 'OPEN', 1, 1, 100, 100, 0.25, 0, 0, 0, 0, 0, 0, "
            "'2026-09-01 00:00:00', '2026-09-01 00:00:00')"
        ))
        conn.execute(text(
            "INSERT INTO trades (id, position_id, symbol, mode, base_qty, entry_price, exit_price, gross_pnl, "
            "entry_fee, exit_fee, slippage_cost, net_pnl, opened_at, closed_at) VALUES "
            "(1, 1, 'ETH_THB', 'paper', 0.5, 100, 102, 1, 0.1, 0.1, 0, 0.8, "
            "'2026-09-01 00:00:00', '2026-09-01 01:00:00')"
        ))
    engine.dispose()


def test_upgrade_marks_existing_rows_legacy_and_downgrade_reverts(alembic_sqlite):
    cfg, url = alembic_sqlite
    command.upgrade(cfg, "0001_initial")
    _seed_v1_rows(url)

    command.upgrade(cfg, "head")
    engine = create_engine(url)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT exit_policy FROM positions WHERE id = 1")).scalar_one() == "LEGACY"
        assert conn.execute(text("SELECT exit_policy FROM trades WHERE id = 1")).scalar_one() == "LEGACY"
        # Existing data untouched.
        assert conn.execute(text("SELECT symbol FROM positions WHERE id = 1")).scalar_one() == "ETH_THB"
    tables = set(inspect(engine).get_table_names())
    assert {"risk_decisions", "risk_state", "equity_snapshots", "capital_adjustments", "order_events"} <= tables
    engine.dispose()

    command.downgrade(cfg, "0001_initial")
    engine = create_engine(url)
    inspector = inspect(engine)
    assert "risk_decisions" not in inspector.get_table_names()
    assert "exit_policy" not in {c["name"] for c in inspector.get_columns("positions")}
    with engine.connect() as conn:
        # Downgrade keeps the original rows.
        assert conn.execute(text("SELECT count(*) FROM trades")).scalar_one() == 1
    engine.dispose()


def test_migrated_schema_matches_models(alembic_sqlite):
    cfg, url = alembic_sqlite
    command.upgrade(cfg, "head")
    engine = create_engine(url)
    with engine.connect() as conn:
        context = MigrationContext.configure(conn, opts={"compare_type": False})
        diff = compare_metadata(context, Base.metadata)
    engine.dispose()
    # Ignore differences SQLite cannot represent faithfully (named FKs added in
    # batch mode are reflected without names on some SQLite versions).
    relevant = [
        d for d in diff
        if not (isinstance(d, tuple) and d[0] in {"add_fk", "remove_fk"})
    ]
    assert relevant == [], relevant
