"""Open positions and the closed round-trip trades derived from them."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import PositionStatus
from app.db.base import Base, utcnow


class Position(Base):
    __tablename__ = "positions"
    __table_args__ = (
        Index("ix_positions_symbol_status_mode", "symbol", "status", "mode"),
        Index("ix_positions_status_mode", "status", "mode"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default=PositionStatus.OPEN.value)
    strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    entry_signal_id: Mapped[int | None] = mapped_column(ForeignKey("signals.id", ondelete="SET NULL"), nullable=True)

    # Quantities reflect ACTUAL fills, never requested amounts.
    base_qty: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    initial_base_qty: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    avg_entry_price: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    cost_basis: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))

    entry_fees: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    exit_fees: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    realized_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    realized_proceeds: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))

    stop_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    initial_stop_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    take_profit_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    trailing_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    trailing_high_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    breakeven_moved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    partial_tp_taken: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    last_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    last_price_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    exit_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    meta: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # -- adaptive risk (additive; pre-existing rows are LEGACY) -------------
    # Chosen once at entry; the position is managed by this logic for life.
    exit_policy: Mapped[str] = mapped_column(
        String(16), nullable=False, default="LEGACY", server_default="LEGACY"
    )
    exit_stage: Mapped[str | None] = mapped_column(String(24), nullable=True)
    # Immutable snapshot of the effective risk/exit configuration at entry.
    # Later settings changes never rewrite it.
    risk_plan: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    risk_decision_id: Mapped[int | None] = mapped_column(
        ForeignKey("risk_decisions.id", ondelete="SET NULL"), nullable=True
    )
    settings_version: Mapped[int | None] = mapped_column(Integer, nullable=True)

    @property
    def is_open(self) -> bool:
        return self.status in {PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value}

    @property
    def gross_exposure(self) -> Decimal:
        price = self.last_price if self.last_price else self.avg_entry_price
        return (self.base_qty or Decimal("0")) * (price or Decimal("0"))

    def unrealized_pnl(self, price: Decimal | None = None) -> Decimal:
        """Mark-to-market on the remaining quantity, net of the estimated exit fee."""
        mark = price if price is not None else self.last_price
        if mark is None or self.base_qty <= 0:
            return Decimal("0")
        return (mark - self.avg_entry_price) * self.base_qty


class Trade(Base):
    """A completed (or partially completed) round trip. One row per exit."""

    __tablename__ = "trades"
    __table_args__ = (
        Index("ix_trades_closed_mode", "closed_at", "mode"),
        Index("ix_trades_symbol_closed", "symbol", "closed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    position_id: Mapped[int | None] = mapped_column(ForeignKey("positions.id", ondelete="SET NULL"), nullable=True, index=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)

    base_qty: Mapped[Decimal] = mapped_column(nullable=False)
    entry_price: Mapped[Decimal] = mapped_column(nullable=False)
    exit_price: Mapped[Decimal] = mapped_column(nullable=False)

    gross_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    entry_fee: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    exit_fee: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    slippage_cost: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    net_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    return_pct: Mapped[Decimal | None] = mapped_column(nullable=True)

    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    closed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    hold_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    exit_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # -- adaptive risk (additive) --------------------------------------------
    exit_policy: Mapped[str] = mapped_column(
        String(16), nullable=False, default="LEGACY", server_default="LEGACY"
    )
    # THB lost if this closed quantity had hit its initial stop (1R).
    initial_risk_thb: Mapped[Decimal | None] = mapped_column(nullable=True)
    r_multiple: Mapped[Decimal | None] = mapped_column(nullable=True)

    @property
    def is_win(self) -> bool:
        return self.net_pnl > 0
