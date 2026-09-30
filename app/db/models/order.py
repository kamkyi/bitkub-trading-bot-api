"""Orders and their fills.

`client_order_id` and `idempotency_key` are both unique. The idempotency key is
derived from the trade intent (symbol + side + intent hash + time bucket) so a
retried or duplicated signal cannot produce a second exchange order.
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
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.enums import OrderStatus
from app.db.base import Base, utcnow

LIVE_ENTRY_WHERE = (
    "intent = 'ENTRY' AND status IN "
    "('new', 'submitted', 'open', 'partial_fill', 'unknown', 'reconciling')"
)


class Order(Base):
    __tablename__ = "orders"
    __table_args__ = (
        UniqueConstraint("client_order_id", name="uq_orders_client_order_id"),
        UniqueConstraint("idempotency_key", name="uq_orders_idempotency_key"),
        # At most ONE live entry order per symbol per mode. Durable across a
        # Redis outage and across repeated scans creating new signal ids.
        Index(
            "uq_orders_one_live_entry_per_symbol",
            "mode",
            "symbol",
            unique=True,
            postgresql_where=text(LIVE_ENTRY_WHERE),
            sqlite_where=text(LIVE_ENTRY_WHERE),
        ),
        Index("ix_orders_symbol_status", "symbol", "status"),
        Index("ix_orders_mode_created", "mode", "created_at"),
        Index("ix_orders_status_mode", "status", "mode"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_order_id: Mapped[str] = mapped_column(String(64), nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), nullable=False)
    exchange_order_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    symbol: Mapped[str] = mapped_column(String(32), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    order_type: Mapped[str] = mapped_column(String(16), nullable=False)
    mode: Mapped[str] = mapped_column(String(8), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default=OrderStatus.NEW.value)

    # BUY orders are sized in quote currency (THB spent).
    # SELL orders are sized in base currency (crypto sold).
    requested_quote_amount: Mapped[Decimal | None] = mapped_column(nullable=True)
    requested_base_qty: Mapped[Decimal | None] = mapped_column(nullable=True)
    limit_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    reference_price: Mapped[Decimal | None] = mapped_column(nullable=True)

    filled_base_qty: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    filled_quote_amount: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    avg_fill_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    fee_paid: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    slippage_cost: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))

    position_id: Mapped[int | None] = mapped_column(ForeignKey("positions.id", ondelete="SET NULL"), nullable=True, index=True)
    signal_id: Mapped[int | None] = mapped_column(ForeignKey("signals.id", ondelete="SET NULL"), nullable=True)
    strategy: Mapped[str | None] = mapped_column(String(64), nullable=True)
    intent: Mapped[str] = mapped_column(String(32), nullable=False, default="ENTRY")
    reason: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_response: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    # -- adaptive risk / lifecycle (additive) --------------------------------
    # Safe category (OrderErrorCode) shown to users instead of raw error text.
    error_code: Mapped[str | None] = mapped_column(String(32), nullable=True)
    risk_decision_id: Mapped[int | None] = mapped_column(
        ForeignKey("risk_decisions.id", ondelete="SET NULL"), nullable=True
    )
    settings_version: Mapped[int | None] = mapped_column(Integer, nullable=True)

    fills: Mapped[list[OrderFill]] = relationship(
        back_populates="order", cascade="all, delete-orphan", lazy="selectin"
    )

    @property
    def remaining_quote_amount(self) -> Decimal:
        if self.requested_quote_amount is None:
            return Decimal("0")
        return max(Decimal("0"), self.requested_quote_amount - self.filled_quote_amount)

    @property
    def remaining_base_qty(self) -> Decimal:
        if self.requested_base_qty is None:
            return Decimal("0")
        return max(Decimal("0"), self.requested_base_qty - self.filled_base_qty)

    @property
    def is_terminal(self) -> bool:
        return OrderStatus(self.status).is_terminal


class OrderFill(Base):
    __tablename__ = "order_fills"
    __table_args__ = (
        UniqueConstraint("order_id", "exchange_fill_id", name="uq_order_fills_order_id_exchange_fill_id"),
        Index("ix_order_fills_order", "order_id", "filled_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id", ondelete="CASCADE"), nullable=False)
    exchange_fill_id: Mapped[str] = mapped_column(String(64), nullable=False)
    price: Mapped[Decimal] = mapped_column(nullable=False)
    base_qty: Mapped[Decimal] = mapped_column(nullable=False)
    quote_amount: Mapped[Decimal] = mapped_column(nullable=False)
    fee: Mapped[Decimal] = mapped_column(nullable=False, default=Decimal("0"))
    is_maker: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    filled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    raw: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    order: Mapped[Order] = relationship(back_populates="fills")
