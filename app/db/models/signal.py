"""Strategy output. Every scored opportunity is persisted, including WAIT."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import SignalDecision
from app.db.base import Base, utcnow


class StrategyRun(Base):
    """One full pass of the scanner over the active watchlist."""

    __tablename__ = "strategy_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="running")
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    markets_scanned: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    signals_generated: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    candidates: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    orders_placed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    notes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class Signal(Base):
    __tablename__ = "signals"
    __table_args__ = (
        Index("ix_signals_symbol_created", "symbol", "created_at"),
        Index("ix_signals_decision_created", "decision", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_runs.id", ondelete="SET NULL"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)

    score: Mapped[int] = mapped_column(Integer, nullable=False)
    decision: Mapped[str] = mapped_column(String(24), nullable=False, default=SignalDecision.WAIT.value)

    price: Mapped[Decimal | None] = mapped_column(nullable=True)
    atr: Mapped[Decimal | None] = mapped_column(nullable=True)
    suggested_stop: Mapped[Decimal | None] = mapped_column(nullable=True)
    suggested_take_profit: Mapped[Decimal | None] = mapped_column(nullable=True)
    reward_risk: Mapped[Decimal | None] = mapped_column(nullable=True)
    spread_pct: Mapped[Decimal | None] = mapped_column(nullable=True)
    volatility_pct: Mapped[Decimal | None] = mapped_column(nullable=True)

    # Human-readable explanation. The dashboard never shows an opaque verdict.
    reasons: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    risks: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    components: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    indicators: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    data_age_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    acted_on: Mapped[bool] = mapped_column(default=False, nullable=False)
    rejection_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
