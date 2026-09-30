"""Adaptive risk: decision snapshots, equity/drawdown state, order events,
and additive position/order/trade columns.

Additive only. Every pre-existing position and trade is marked LEGACY via a
server default, so its exit behaviour and meaning are unchanged. No trading
switch (mode, live enablement, live policy) is written by this migration.

Revision ID: 0002_adaptive_risk
Revises: 0001_initial
Create Date: 2026-09-26
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002_adaptive_risk"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

MONEY = sa.Numeric(precision=30, scale=12)

# Tables the application only ever inserts into. On PostgreSQL a trigger makes
# UPDATE and DELETE on them fail loudly.
APPEND_ONLY_TABLES = (
    "audit_logs",
    "trades",
    "order_fills",
    "risk_decisions",
    "equity_snapshots",
    "capital_adjustments",
    "order_events",
)


def upgrade() -> None:
    op.create_table(
        "risk_decisions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("mode", sa.String(length=8), nullable=False),
        sa.Column("symbol", sa.String(length=32), nullable=False),
        sa.Column("strategy", sa.String(length=64), nullable=True),
        sa.Column("signal_id", sa.Integer(), nullable=True),
        sa.Column("settings_version", sa.Integer(), nullable=True),
        sa.Column("outcome", sa.String(length=16), nullable=False),
        sa.Column("primary_reason_code", sa.String(length=48), nullable=True),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.Column("checks", sa.JSON(), nullable=False),
        sa.Column("policy_mode", sa.String(length=16), nullable=False),
        sa.Column("policy_version", sa.String(length=32), nullable=True),
        sa.Column("volatility_regime", sa.String(length=16), nullable=True),
        sa.Column("policy_inputs", sa.JSON(), nullable=False),
        sa.Column("policy_profile", sa.JSON(), nullable=False),
        sa.Column("equity", MONEY, nullable=True),
        sa.Column("available_balance", MONEY, nullable=True),
        sa.Column("allocated_capital", MONEY, nullable=True),
        sa.Column("exposure", MONEY, nullable=True),
        sa.Column("open_positions", sa.Integer(), nullable=True),
        sa.Column("high_water_mark", MONEY, nullable=True),
        sa.Column("drawdown_pct", MONEY, nullable=True),
        sa.Column("risk_tier", sa.Integer(), nullable=True),
        sa.Column("drawdown_multiplier", MONEY, nullable=True),
        sa.Column("volatility_multiplier", MONEY, nullable=True),
        sa.Column("btc_regime", sa.String(length=16), nullable=True),
        sa.Column("btc_multiplier", MONEY, nullable=True),
        sa.Column("signal_score", sa.Integer(), nullable=True),
        sa.Column("entry_reference", MONEY, nullable=True),
        sa.Column("atr", MONEY, nullable=True),
        sa.Column("atr_pct", MONEY, nullable=True),
        sa.Column("atr_stop_multiplier", MONEY, nullable=True),
        sa.Column("atr_trail_multiplier", MONEY, nullable=True),
        sa.Column("stop_price", MONEY, nullable=True),
        sa.Column("stop_method", sa.String(length=24), nullable=True),
        sa.Column("stop_distance_pct", MONEY, nullable=True),
        sa.Column("take_profit_price", MONEY, nullable=True),
        sa.Column("reward_risk", MONEY, nullable=True),
        sa.Column("estimated_fees", MONEY, nullable=True),
        sa.Column("estimated_slippage", MONEY, nullable=True),
        sa.Column("risk_basis", sa.String(length=24), nullable=True),
        sa.Column("risk_basis_value", MONEY, nullable=True),
        sa.Column("base_risk_pct", MONEY, nullable=True),
        sa.Column("effective_risk_pct", MONEY, nullable=True),
        sa.Column("risk_budget", MONEY, nullable=True),
        sa.Column("requested_quote", MONEY, nullable=True),
        sa.Column("approved_quote", MONEY, nullable=True),
        sa.Column("approved_qty", MONEY, nullable=True),
        sa.Column("expected_max_loss", MONEY, nullable=True),
        sa.ForeignKeyConstraint(
            ["signal_id"], ["signals.id"],
            name=op.f("fk_risk_decisions_signal_id_signals"), ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_risk_decisions")),
    )
    op.create_index(op.f("ix_risk_decisions_created_at"), "risk_decisions", ["created_at"])
    op.create_index(op.f("ix_risk_decisions_signal_id"), "risk_decisions", ["signal_id"])
    op.create_index("ix_risk_decisions_mode_created", "risk_decisions", ["mode", "created_at"])
    op.create_index("ix_risk_decisions_symbol_created", "risk_decisions", ["symbol", "created_at"])
    op.create_index("ix_risk_decisions_outcome_created", "risk_decisions", ["outcome", "created_at"])

    op.create_table(
        "risk_state",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("mode", sa.String(length=8), nullable=False),
        sa.Column("equity_baseline", MONEY, nullable=False),
        sa.Column("realized_equity", MONEY, nullable=False),
        sa.Column("current_equity", MONEY, nullable=False),
        sa.Column("high_water_mark", MONEY, nullable=False),
        sa.Column("current_drawdown_pct", MONEY, nullable=False),
        sa.Column("max_drawdown_pct", MONEY, nullable=False),
        sa.Column("risk_tier", sa.Integer(), nullable=False),
        sa.Column("drawdown_pause_latched", sa.Boolean(), nullable=False),
        sa.Column("drawdown_pause_latched_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_risk_state")),
        sa.UniqueConstraint("mode", name="uq_risk_state_mode"),
    )

    op.create_table(
        "equity_snapshots",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("mode", sa.String(length=8), nullable=False),
        sa.Column("equity", MONEY, nullable=False),
        sa.Column("realized_equity", MONEY, nullable=False),
        sa.Column("high_water_mark", MONEY, nullable=False),
        sa.Column("drawdown_pct", MONEY, nullable=False),
        sa.Column("risk_tier", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_equity_snapshots")),
    )
    op.create_index("ix_equity_snapshots_mode_ts", "equity_snapshots", ["mode", "ts"])

    op.create_table(
        "capital_adjustments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("mode", sa.String(length=8), nullable=False),
        sa.Column("delta", MONEY, nullable=False),
        sa.Column("reason", sa.String(length=64), nullable=False),
        sa.Column("actor", sa.String(length=64), nullable=False),
        sa.Column("note", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_capital_adjustments")),
    )
    op.create_index("ix_capital_adjustments_mode_ts", "capital_adjustments", ["mode", "ts"])

    op.create_table(
        "order_events",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("order_id", sa.Integer(), nullable=False),
        sa.Column("ts", sa.DateTime(timezone=True), nullable=False),
        sa.Column("from_status", sa.String(length=24), nullable=True),
        sa.Column("to_status", sa.String(length=24), nullable=False),
        sa.Column("reason_code", sa.String(length=48), nullable=True),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["order_id"], ["orders.id"],
            name=op.f("fk_order_events_order_id_orders"), ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_order_events")),
    )
    op.create_index("ix_order_events_order_ts", "order_events", ["order_id", "ts"])

    # batch mode keeps this runnable on SQLite (tests) as well as PostgreSQL.
    with op.batch_alter_table("positions") as batch:
        batch.add_column(sa.Column("exit_policy", sa.String(length=16), nullable=False, server_default="LEGACY"))
        batch.add_column(sa.Column("exit_stage", sa.String(length=24), nullable=True))
        batch.add_column(sa.Column("risk_plan", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("risk_decision_id", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("settings_version", sa.Integer(), nullable=True))
        batch.create_foreign_key(
            "fk_positions_risk_decision_id_risk_decisions",
            "risk_decisions", ["risk_decision_id"], ["id"], ondelete="SET NULL",
        )

    # At most one live entry order per symbol per mode (durable duplicate guard).
    live_entry = sa.text(
        "intent = 'ENTRY' AND status IN "
        "('new', 'submitted', 'open', 'partial_fill', 'unknown', 'reconciling')"
    )
    op.create_index(
        "uq_orders_one_live_entry_per_symbol", "orders", ["mode", "symbol"], unique=True,
        postgresql_where=live_entry, sqlite_where=live_entry,
    )

    with op.batch_alter_table("orders") as batch:
        batch.add_column(sa.Column("error_code", sa.String(length=32), nullable=True))
        batch.add_column(sa.Column("risk_decision_id", sa.Integer(), nullable=True))
        batch.add_column(sa.Column("settings_version", sa.Integer(), nullable=True))
        batch.create_foreign_key(
            "fk_orders_risk_decision_id_risk_decisions",
            "risk_decisions", ["risk_decision_id"], ["id"], ondelete="SET NULL",
        )

    with op.batch_alter_table("trades") as batch:
        batch.add_column(sa.Column("exit_policy", sa.String(length=16), nullable=False, server_default="LEGACY"))
        batch.add_column(sa.Column("initial_risk_thb", MONEY, nullable=True))
        batch.add_column(sa.Column("r_multiple", MONEY, nullable=True))

    if op.get_bind().dialect.name == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION bkb_forbid_mutation() RETURNS trigger AS $$
            BEGIN
                RAISE EXCEPTION 'table % is append-only; % is not permitted', TG_TABLE_NAME, TG_OP;
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        for table in APPEND_ONLY_TABLES:
            op.execute(
                f"CREATE TRIGGER trg_{table}_append_only BEFORE UPDATE OR DELETE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION bkb_forbid_mutation();"
            )


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for table in APPEND_ONLY_TABLES:
            op.execute(f"DROP TRIGGER IF EXISTS trg_{table}_append_only ON {table};")
        op.execute("DROP FUNCTION IF EXISTS bkb_forbid_mutation();")

    with op.batch_alter_table("trades") as batch:
        batch.drop_column("r_multiple")
        batch.drop_column("initial_risk_thb")
        batch.drop_column("exit_policy")

    with op.batch_alter_table("orders") as batch:
        batch.drop_constraint("fk_orders_risk_decision_id_risk_decisions", type_="foreignkey")
        batch.drop_column("settings_version")
        batch.drop_column("risk_decision_id")
        batch.drop_column("error_code")
    op.drop_index("uq_orders_one_live_entry_per_symbol", table_name="orders")

    with op.batch_alter_table("positions") as batch:
        batch.drop_constraint("fk_positions_risk_decision_id_risk_decisions", type_="foreignkey")
        batch.drop_column("settings_version")
        batch.drop_column("risk_decision_id")
        batch.drop_column("risk_plan")
        batch.drop_column("exit_stage")
        batch.drop_column("exit_policy")

    op.drop_index("ix_order_events_order_ts", table_name="order_events")
    op.drop_table("order_events")
    op.drop_index("ix_capital_adjustments_mode_ts", table_name="capital_adjustments")
    op.drop_table("capital_adjustments")
    op.drop_index("ix_equity_snapshots_mode_ts", table_name="equity_snapshots")
    op.drop_table("equity_snapshots")
    op.drop_table("risk_state")
    op.drop_index("ix_risk_decisions_outcome_created", table_name="risk_decisions")
    op.drop_index("ix_risk_decisions_symbol_created", table_name="risk_decisions")
    op.drop_index("ix_risk_decisions_mode_created", table_name="risk_decisions")
    op.drop_index(op.f("ix_risk_decisions_signal_id"), table_name="risk_decisions")
    op.drop_index(op.f("ix_risk_decisions_created_at"), table_name="risk_decisions")
    op.drop_table("risk_decisions")
