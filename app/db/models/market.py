"""Exchange market catalogue and the user-managed dynamic watchlist."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Index, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin


class Market(Base, TimestampMixin):
    """A tradable symbol as reported by the exchange.

    Canonical `symbol` is always BASE_QUOTE uppercase (e.g. ``BTC_THB``).
    Endpoint-specific casing/ordering is handled in ``app.exchanges.bitkub.symbols``.
    """

    __tablename__ = "markets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    exchange: Mapped[str] = mapped_column(String(32), nullable=False, default="bitkub")
    base_asset: Mapped[str] = mapped_column(String(16), nullable=False)
    quote_asset: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="unknown")
    price_step: Mapped[Decimal | None] = mapped_column(nullable=True)
    quantity_step: Mapped[Decimal | None] = mapped_column(nullable=True)
    min_order_thb: Mapped[Decimal | None] = mapped_column(nullable=True)
    last_price: Mapped[Decimal | None] = mapped_column(nullable=True)
    percent_change_24h: Mapped[Decimal | None] = mapped_column(nullable=True)
    quote_volume_24h: Mapped[Decimal | None] = mapped_column(nullable=True)
    highest_bid: Mapped[Decimal | None] = mapped_column(nullable=True)
    lowest_ask: Mapped[Decimal | None] = mapped_column(nullable=True)
    ticker_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    raw: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    @property
    def is_tradable(self) -> bool:
        return self.status.lower() in {"active", "unknown"}


class WatchlistItem(Base, TimestampMixin):
    """A market the bot is allowed to scan, with optional per-market overrides.

    Never hard-code a watchlist. Rows here are created from
    ``DEFAULT_WATCHLIST`` on first boot only, and are fully user-managed after.
    """

    __tablename__ = "watchlist_items"
    __table_args__ = (
        UniqueConstraint("symbol", name="uq_watchlist_items_symbol"),
        Index("ix_watchlist_items_enabled_priority", "enabled", "priority"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    paused: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    paused_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    strategy_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    min_score_override: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_position_thb_override: Mapped[Decimal | None] = mapped_column(nullable=True)
    notes: Mapped[str | None] = mapped_column(String(512), nullable=True)

    @property
    def is_active(self) -> bool:
        """Enabled, not paused, and any temporary pause window has elapsed."""
        if not self.enabled or self.paused:
            return False
        if self.paused_until is not None:
            from app.db.base import utcnow

            return utcnow() >= self.paused_until
        return True
