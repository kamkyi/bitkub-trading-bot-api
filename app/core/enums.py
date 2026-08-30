"""Domain enumerations.

These are stored in the database as plain strings (not native PostgreSQL enums)
so that adding a value is a code change, not a migration + table rewrite.
"""

from __future__ import annotations

from enum import StrEnum


class TradingMode(StrEnum):
    """Paper and live records must never be mixed in aggregates."""

    PAPER = "paper"
    LIVE = "live"


class BotState(StrEnum):
    STARTING = "STARTING"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    ERROR = "ERROR"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(StrEnum):
    NEW = "new"
    SUBMITTED = "submitted"
    OPEN = "open"
    PARTIAL_FILL = "partial_fill"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self in {
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
            OrderStatus.EXPIRED,
            OrderStatus.FAILED,
        }


class PositionStatus(StrEnum):
    OPEN = "OPEN"
    PARTIALLY_CLOSED = "PARTIALLY_CLOSED"
    CLOSED = "CLOSED"
    STOPPED_OUT = "STOPPED_OUT"


class SignalDecision(StrEnum):
    BUY_CANDIDATE = "BUY_CANDIDATE"
    WATCH = "WATCH"
    WAIT = "WAIT"


class Timeframe(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"
    D1 = "1d"

    @property
    def seconds(self) -> int:
        return _TIMEFRAME_SECONDS[self]

    @property
    def bitkub_resolution(self) -> str:
        """Resolution string accepted by GET /tradingview/history."""
        return _TIMEFRAME_RESOLUTION[self]


_TIMEFRAME_SECONDS: dict[Timeframe, int] = {
    Timeframe.M1: 60,
    Timeframe.M5: 300,
    Timeframe.M15: 900,
    Timeframe.H1: 3600,
    Timeframe.H4: 14400,
    Timeframe.D1: 86400,
}

_TIMEFRAME_RESOLUTION: dict[Timeframe, str] = {
    Timeframe.M1: "1",
    Timeframe.M5: "5",
    Timeframe.M15: "15",
    Timeframe.H1: "60",
    Timeframe.H4: "240",
    Timeframe.D1: "1D",
}


class PositionSizingMode(StrEnum):
    FIXED_AMOUNT = "FIXED_AMOUNT"
    PERCENT_OF_CAPITAL = "PERCENT_OF_CAPITAL"
    RISK_BASED = "RISK_BASED"
    SIGNAL_WEIGHTED = "SIGNAL_WEIGHTED"


class StopLossMode(StrEnum):
    PERCENT = "PERCENT"
    ATR = "ATR"
    TECHNICAL = "TECHNICAL"


class RiskLevel(StrEnum):
    CONSERVATIVE = "CONSERVATIVE"
    MODERATE = "MODERATE"
    ELEVATED = "ELEVATED"
    HIGH = "HIGH"


class TargetDifficulty(StrEnum):
    CONSERVATIVE = "Conservative"
    MODERATE = "Moderate"
    AGGRESSIVE = "Aggressive"
    VERY_AGGRESSIVE = "Very Aggressive"
    EXTREME = "Extreme"


class ExitReason(StrEnum):
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    TRAILING_STOP = "TRAILING_STOP"
    PARTIAL_TAKE_PROFIT = "PARTIAL_TAKE_PROFIT"
    STRATEGY_EXIT = "STRATEGY_EXIT"
    MANUAL = "MANUAL"
    EMERGENCY_STOP = "EMERGENCY_STOP"
    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT"


class AuditEvent(StrEnum):
    STRATEGY_DECISION = "STRATEGY_DECISION"
    RISK_APPROVED = "RISK_APPROVED"
    RISK_REJECTED = "RISK_REJECTED"
    ALLOCATION_RECOMMENDATION = "ALLOCATION_RECOMMENDATION"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    ORDER_STATE_CHANGE = "ORDER_STATE_CHANGE"
    POSITION_OPENED = "POSITION_OPENED"
    POSITION_CLOSED = "POSITION_CLOSED"
    KILL_SWITCH_CHANGED = "KILL_SWITCH_CHANGED"
    BOT_STATE_CHANGED = "BOT_STATE_CHANGED"
    CONFIG_CHANGED = "CONFIG_CHANGED"
    MODE_CHANGED = "MODE_CHANGED"
    AUTH_EVENT = "AUTH_EVENT"
    LIVE_RESUME_CONFIRMED = "LIVE_RESUME_CONFIRMED"
    LIVE_GUARD_REJECTED = "LIVE_GUARD_REJECTED"
    WATCHLIST_CHANGED = "WATCHLIST_CHANGED"
    PAPER_WALLET_RESET = "PAPER_WALLET_RESET"
    RECONCILIATION = "RECONCILIATION"
    SYSTEM_ERROR = "SYSTEM_ERROR"


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
