"""All ORM models. Importing this package registers every table on Base.metadata."""

from app.db.models.agent import AgentRun
from app.db.models.audit import AuditLog
from app.db.models.backtest import Backtest
from app.db.models.candle import Candle
from app.db.models.market import Market, WatchlistItem
from app.db.models.order import Order, OrderFill
from app.db.models.pnl import DailyPnL, PaperBalance
from app.db.models.position import Position, Trade
from app.db.models.risk import (
    CapitalAdjustment,
    EquitySnapshot,
    OrderEvent,
    RiskDecision,
    RiskStateRow,
)
from app.db.models.runtime import RUNTIME_STATE_ID, BotRuntimeState
from app.db.models.settings import BotSettings
from app.db.models.signal import Signal, StrategyRun
from app.db.models.user import User

__all__ = [
    "RUNTIME_STATE_ID",
    "AgentRun",
    "AuditLog",
    "Backtest",
    "BotRuntimeState",
    "BotSettings",
    "Candle",
    "CapitalAdjustment",
    "DailyPnL",
    "EquitySnapshot",
    "Market",
    "Order",
    "OrderEvent",
    "OrderFill",
    "PaperBalance",
    "Position",
    "RiskDecision",
    "RiskStateRow",
    "Signal",
    "StrategyRun",
    "Trade",
    "User",
    "WatchlistItem",
]
