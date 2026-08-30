"""Daily profit/loss aggregation and the simulated paper wallet."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import Boolean, Date, DateTime, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, utcnow


class DailyPnL(Base):
    """One row per trading day per mode. NET is the headline figure everywhere."""

    __tablename__ = "daily_pnl"
    __table_args__ = (
        UniqueConstraint("trade_date", "mode", name="uq_daily_pnl_trade_date_mode"),
        Index("ix_daily_pnl_date_mode", "trade_date", "mode"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    trade_date: Mapped[date] = mapped_column(Date, nullable=False)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)

    realized_gross_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    fees: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    slippage_cost: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    realized_net_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))

    trades_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    wins: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    losses: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    consecutive_losses: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # Profit protection state
    peak_net_pnl: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    protected_floor: Mapped[Decimal | None] = mapped_column(nullable=True)
    milestone_reached: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    daily_loss_limit_hit: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_loss_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)


class PaperBalance(Base):
    """Virtual wallet. Only ever touched when mode == paper."""

    __tablename__ = "paper_balances"
    __table_args__ = (UniqueConstraint("currency", name="uq_paper_balances_currency"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    currency: Mapped[str] = mapped_column(String(16), nullable=False)
    available: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    reserved: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    @property
    def total(self) -> Decimal:
        return self.available + self.reserved
