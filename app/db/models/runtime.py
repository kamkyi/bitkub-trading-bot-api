"""Durable bot runtime state.

Bot state is a persisted fact, never inferred from "is a background task
object currently alive". A restart must therefore not silently re-enable
anything: the emergency stop and the live-resume gate survive process death.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.enums import BotState
from app.db.base import Base, utcnow

RUNTIME_STATE_ID = 1


class BotRuntimeState(Base):
    """Single-row table (id == 1)."""

    __tablename__ = "bot_runtime_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=RUNTIME_STATE_ID)
    state: Mapped[str] = mapped_column(String(24), nullable=False, default=BotState.PAUSED.value)

    # Kill switch. Persistent and idempotent: setting it twice is a no-op.
    emergency_stop: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    emergency_stop_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    emergency_stop_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    emergency_stop_by: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Live-resume gate. Cleared on every process start when
    # REQUIRE_LIVE_RESUME_CONFIRMATION is true.
    live_resume_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    live_resume_confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    live_resume_confirmed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)

    reconciliation_required: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    last_reconciled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    reconciliation_report: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_scan_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    last_error_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    @property
    def accepts_new_orders(self) -> bool:
        """Backend-enforced. The UI mirrors this; it does not decide it."""
        return not self.emergency_stop and self.state == BotState.RUNNING.value
