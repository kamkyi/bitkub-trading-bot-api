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
    # The outcome at the exchange is not known (timeout, transport error,
    # unconfirmed fill). Never terminal: it must be reconciled before any
    # further order for the same symbol is sent.
    UNKNOWN = "unknown"
    RECONCILING = "reconciling"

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
    # PAPER only: a position abandoned by a fresh PAPER session (no sale, no P&L).
    PAPER_RESET = "PAPER_RESET"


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
    PAPER_SESSION_RESET = "PAPER_SESSION_RESET"
    MODE_CHANGED = "MODE_CHANGED"
    AUTH_EVENT = "AUTH_EVENT"
    LIVE_RESUME_CONFIRMED = "LIVE_RESUME_CONFIRMED"
    LIVE_GUARD_REJECTED = "LIVE_GUARD_REJECTED"
    WATCHLIST_CHANGED = "WATCHLIST_CHANGED"
    PAPER_WALLET_RESET = "PAPER_WALLET_RESET"
    RECONCILIATION = "RECONCILIATION"
    SYSTEM_ERROR = "SYSTEM_ERROR"
    # -- adaptive risk / order lifecycle -------------------------------------
    SIGNAL_CREATED = "SIGNAL_CREATED"
    VOLATILITY_REGIME_SELECTED = "VOLATILITY_REGIME_SELECTED"
    ATR_POLICY_SELECTED = "ATR_POLICY_SELECTED"
    RISK_TIER_CHANGED = "RISK_TIER_CHANGED"
    POSITION_SIZE_REDUCED = "POSITION_SIZE_REDUCED"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_PARTIALLY_FILLED = "ORDER_PARTIALLY_FILLED"
    ORDER_REJECTED = "ORDER_REJECTED"
    ORDER_UNKNOWN = "ORDER_UNKNOWN"
    STOP_UPDATED = "STOP_UPDATED"
    PROFIT_LOCK_ACTIVATED = "PROFIT_LOCK_ACTIVATED"
    PARTIAL_EXIT_REQUESTED = "PARTIAL_EXIT_REQUESTED"
    TRAILING_ACTIVATED = "TRAILING_ACTIVATED"
    TRADING_PAUSED = "TRADING_PAUSED"
    TRADING_RESUMED = "TRADING_RESUMED"
    DRAWDOWN_PAUSE_CLEARED = "DRAWDOWN_PAUSE_CLEARED"
    CAPITAL_ADJUSTED = "CAPITAL_ADJUSTED"
    RECONCILIATION_STARTED = "RECONCILIATION_STARTED"
    RECONCILIATION_COMPLETED = "RECONCILIATION_COMPLETED"


class Severity(StrEnum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


# -- adaptive risk ------------------------------------------------------------


class PolicyMode(StrEnum):
    """How entries are sized/stopped and exits managed for a trading mode.

    LEGACY is the pre-existing behaviour and the LIVE default. AUTO selects
    bounded, versioned ATR profiles from measured market state. MANUAL uses
    operator-set values inside validated bounds.
    """

    LEGACY = "LEGACY"
    AUTO = "AUTO"
    MANUAL = "MANUAL"


class ExitPolicy(StrEnum):
    """Stored per position: which exit logic manages it for its whole life."""

    LEGACY = "LEGACY"
    ADAPTIVE = "ADAPTIVE"


class ExitStage(StrEnum):
    INITIAL_RISK = "INITIAL_RISK"
    PROFIT_PROTECTION = "PROFIT_PROTECTION"
    PARTIAL_TAKEN = "PARTIAL_TAKEN"
    TRAILING = "TRAILING"
    EXIT_PENDING = "EXIT_PENDING"
    CLOSED = "CLOSED"


class VolatilityRegime(StrEnum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    EXTREME = "EXTREME"


class RiskBasis(StrEnum):
    """Which capital figure the per-trade risk percentage is applied to."""

    ALLOCATED_CAPITAL = "ALLOCATED_CAPITAL"
    EQUITY = "EQUITY"


class RiskOutcome(StrEnum):
    APPROVED = "APPROVED"
    REDUCED = "REDUCED"
    REJECTED = "REJECTED"


class RiskState(StrEnum):
    """Headline risk posture shown on the dashboard."""

    NORMAL = "NORMAL"
    REDUCED = "REDUCED"
    PAUSED = "PAUSED"
    BLOCKED = "BLOCKED"


class RiskReasonCode(StrEnum):
    """Machine-readable reason attached to every risk rejection/reduction."""

    EMERGENCY_STOP = "EMERGENCY_STOP"
    BOT_NOT_RUNNING = "BOT_NOT_RUNNING"
    TRADING_DISABLED = "TRADING_DISABLED"
    SYMBOL_NOT_ALLOWED = "SYMBOL_NOT_ALLOWED"
    QUOTE_CURRENCY_UNSUPPORTED = "QUOTE_CURRENCY_UNSUPPORTED"
    STALE_DATA = "STALE_DATA"
    BALANCE_UNKNOWN = "BALANCE_UNKNOWN"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    SCORE_BELOW_MIN = "SCORE_BELOW_MIN"
    STOP_INVALID = "STOP_INVALID"
    STOP_TOO_WIDE = "STOP_TOO_WIDE"
    RR_BELOW_MIN = "RR_BELOW_MIN"
    NO_TARGET = "NO_TARGET"
    TARGET_BELOW_COSTS = "TARGET_BELOW_COSTS"
    SPREAD_UNKNOWN = "SPREAD_UNKNOWN"
    SPREAD_TOO_WIDE = "SPREAD_TOO_WIDE"
    INSUFFICIENT_LIQUIDITY = "INSUFFICIENT_LIQUIDITY"
    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT"
    DAILY_TRADE_LIMIT = "DAILY_TRADE_LIMIT"
    CONSECUTIVE_LOSSES = "CONSECUTIVE_LOSSES"
    LOSS_COOLDOWN = "LOSS_COOLDOWN"
    PROFIT_PROTECTION = "PROFIT_PROTECTION"
    MILESTONE_POLICY = "MILESTONE_POLICY"
    MAX_POSITIONS = "MAX_POSITIONS"
    SYMBOL_POSITION_LIMIT = "SYMBOL_POSITION_LIMIT"
    EXPOSURE_CAP = "EXPOSURE_CAP"
    ALLOCATION_EXHAUSTED = "ALLOCATION_EXHAUSTED"
    RISK_BUDGET = "RISK_BUDGET"
    DAILY_RISK_BUDGET = "DAILY_RISK_BUDGET"
    BELOW_MIN_POSITION = "BELOW_MIN_POSITION"
    OUTSIDE_TRADING_HOURS = "OUTSIDE_TRADING_HOURS"
    DRAWDOWN_PAUSE = "DRAWDOWN_PAUSE"
    BTC_CRASH = "BTC_CRASH"
    BTC_REGIME_UNKNOWN = "BTC_REGIME_UNKNOWN"
    ABNORMAL_PUMP = "ABNORMAL_PUMP"
    RESISTANCE_TOO_CLOSE = "RESISTANCE_TOO_CLOSE"
    EXTREME_VOLATILITY = "EXTREME_VOLATILITY"
    ATR_UNAVAILABLE = "ATR_UNAVAILABLE"
    ATR_STALE = "ATR_STALE"
    PRECISION_UNAVAILABLE = "PRECISION_UNAVAILABLE"
    MARKET_FROZEN = "MARKET_FROZEN"
    MARKET_INACTIVE = "MARKET_INACTIVE"
    BELOW_EXCHANGE_MINIMUM = "BELOW_EXCHANGE_MINIMUM"
    RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"
    RISK_EVALUATION_ERROR = "RISK_EVALUATION_ERROR"
    # reductions
    REDUCED_ORDERBOOK = "REDUCED_ORDERBOOK"
    REDUCED_EXPOSURE = "REDUCED_EXPOSURE"
    REDUCED_ALLOCATION = "REDUCED_ALLOCATION"
    REDUCED_RISK_BUDGET = "REDUCED_RISK_BUDGET"
    REDUCED_MAX_POSITION = "REDUCED_MAX_POSITION"
    REDUCED_DRAWDOWN = "REDUCED_DRAWDOWN"
    REDUCED_VOLATILITY = "REDUCED_VOLATILITY"
    REDUCED_BTC_REGIME = "REDUCED_BTC_REGIME"
    REDUCED_ROUNDING = "REDUCED_ROUNDING"


class OrderErrorCode(StrEnum):
    """Safe, user-displayable order failure categories. Never raw exchange text."""

    EXCHANGE_REJECTED = "EXCHANGE_REJECTED"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    PRICE_DRIFT = "PRICE_DRIFT"
    QUOTE_STALE = "QUOTE_STALE"
    DECISION_EXPIRED = "DECISION_EXPIRED"
    TIMEOUT_UNKNOWN = "TIMEOUT_UNKNOWN"
    PARTIAL_FILL = "PARTIAL_FILL"
    NOT_FILLED = "NOT_FILLED"
    STOP_EXIT_FAILED = "STOP_EXIT_FAILED"
    GUARD_REFUSED = "GUARD_REFUSED"
    STATE_CHANGED = "STATE_CHANGED"
    PRECISION_INVALID = "PRECISION_INVALID"
    DUPLICATE = "DUPLICATE"
    INTERRUPTED = "INTERRUPTED"
    INTERNAL_ERROR = "INTERNAL_ERROR"
