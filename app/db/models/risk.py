"""Risk decisions, equity / drawdown state and the order event timeline.

``risk_decisions``, ``equity_snapshots``, ``capital_adjustments`` and
``order_events`` are append-only: the application never updates or deletes a
row, and on PostgreSQL a trigger enforces that. They exist so that any
historical trade can be traced to exactly what the risk manager saw, which
configuration version was active, and every state its order passed through.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utcnow


class RiskDecision(Base):
    """Immutable snapshot of one risk evaluation (approval, reduction or rejection)."""

    __tablename__ = "risk_decisions"
    __table_args__ = (
        Index("ix_risk_decisions_mode_created", "mode", "created_at"),
        Index("ix_risk_decisions_symbol_created", "symbol", "created_at"),
        Index("ix_risk_decisions_outcome_created", "outcome", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    signal_id: Mapped[int | None] = mapped_column(ForeignKey("signals.id", ondelete="SET NULL"), nullable=True, index=True)
    settings_version: Mapped[int | None] = mapped_column(Integer, nullable=True)

    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    primary_reason_code: Mapped[str | None] = mapped_column(String(48), nullable=True)
    # [{"code": ..., "kind": "rejection|reduction|warning", "message": ...}]
    reasons: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    checks: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    # policy
    policy_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    policy_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    volatility_regime: Mapped[str | None] = mapped_column(String(16), nullable=True)
    # Raw inputs and the selected profile, so an AUTO choice is reproducible.
    policy_inputs: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    policy_profile: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    # account state at decision time
    equity: Mapped[Decimal | None] = mapped_column(nullable=True)
    available_balance: Mapped[Decimal | None] = mapped_column(nullable=True)
    allocated_capital: Mapped[Decimal | None] = mapped_column(nullable=True)
    exposure: Mapped[Decimal | None] = mapped_column(nullable=True)
    open_positions: Mapped[int | None] = mapped_column(Integer, nullable=True)
    high_water_mark: Mapped[Decimal | None] = mapped_column(nullable=True)
    drawdown_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    risk_tier: Mapped[int | None] = mapped_column(Integer, nullable=True)
    drawdown_multiplier: Mapped[Decimal | None] = mapped_column(nullable=True)
    volatility_multiplier: Mapped[Decimal | None] = mapped_column(nullable=True)
    btc_regime: Mapped[str | None] = mapped_column(String(16), nullable=True)
    btc_multiplier: Mapped[Decimal | None] = mapped_column(nullable=True)

    # trade parameters
    signal_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    entry_reference: Mapped[Decimal | None] = mapped_column(nullable=True)
    atr: Mapped[Decimal | None] = mapped_column(nullable=True)
    atr_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    atr_stop_multiplier: Mapped[Decimal | None] = mapped_column(nullable=True)
    atr_trail_multiplier: Mapped[Decimal | None] = mapped_column(nullable=True)
    stop_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    stop_method: Mapped[str | None] = mapped_column(String(24), nullable=True)
    stop_distance_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    take_profit_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    reward_risk: Mapped[Decimal | None] = mapped_column(nullable=True)
    estimated_fees: Mapped[Decimal | None] = mapped_column(nullable=True)
    estimated_slippage: Mapped[Decimal | None] = mapped_column(nullable=True)

    # sizing
    risk_basis: Mapped[str | None] = mapped_column(String(24), nullable=True)
    risk_basis_value: Mapped[Decimal | None] = mapped_column(nullable=True)
    base_risk_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    effective_risk_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    risk_budget: Mapped[Decimal | None] = mapped_column(nullable=True)
    requested_quote: Mapped[Decimal | None] = mapped_column(nullable=True)
    approved_quote: Mapped[Decimal | None] = mapped_column(nullable=True)
    approved_qty: Mapped[Decimal | None] = mapped_column(nullable=True)
    expected_max_loss: Mapped[Decimal | None] = mapped_column(nullable=True)


class RiskStateRow(Base):
    """Current equity / drawdown posture, one row per trading mode."""

    __tablename__ = "risk_state"
    __table_args__ = (UniqueConstraint("mode", name="uq_risk_state_mode"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    equity_baseline: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    realized_equity: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    current_equity: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    # Moves up only when REALIZED equity confirms a new high. Never reset by a restart.
    high_water_mark: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    current_drawdown_pct: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    max_drawdown_pct: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    risk_tier: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    drawdown_pause_latched: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    drawdown_pause_latched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)


class EquitySnapshot(Base):
    """Append-only equity history, written when equity or drawdown changes."""

    __tablename__ = "equity_snapshots"
    __table_args__ = (Index("ix_equity_snapshots_mode_ts", "mode", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    equity: Mapped[Decimal] = mapped_column(nullable=False)
    realized_equity: Mapped[Decimal] = mapped_column(nullable=False)
    high_water_mark: Mapped[Decimal] = mapped_column(nullable=False)
    drawdown_pct: Mapped[Decimal] = mapped_column(nullable=False)
    risk_tier: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class CapitalAdjustment(Base):
    """A deliberate change of the capital base (allocation change, paper reset).

    It shifts both the equity baseline and the high-water mark by the same
    delta, so moving money is never mistaken for profit or drawdown.
    """

    __tablename__ = "capital_adjustments"
    __table_args__ = (Index("ix_capital_adjustments_mode_ts", "mode", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    delta: Mapped[Decimal] = mapped_column(nullable=False)
    reason: Mapped[str] = mapped_column(String(64), nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    note: Mapped[str | None] = mapped_column(Text, nullable=True)


class OrderEvent(Base):
    """One order state transition. The Orders page timeline is built from these."""

    __tablename__ = "order_events"
    __table_args__ = (Index("ix_order_events_order_ts", "order_id", "ts"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), nullable=False)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    from_status: Mapped[str | None] = mapped_column(String(24), nullable=True)
    to_status: Mapped[str] = mapped_column(String(24), nullable=False)
    reason_code: Mapped[str | None] = mapped_column(String(48), nullable=True)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
