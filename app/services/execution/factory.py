"""The single place where paper-vs-live execution is decided.

Constructing a live executor requires ``TRADING_MODE=live`` *and*
``LIVE_TRADING_ENABLED=true`` *and* credentials. Anything else yields the paper
executor. This is belt-and-braces: even if a live executor were somehow
constructed, every order it places still passes through the live-trading guard.
"""

from __future__ import annotations

from app.core.config import settings as env
from app.core.enums import TradingMode
from app.core.logging import get_logger
from app.exchanges.bitkub.account import BitkubAccountClient
from app.exchanges.bitkub.client import BitkubHTTPClient
from app.exchanges.bitkub.trading import BitkubTradingClient
from app.services import live_guard
from app.services.execution.base import OrderExecutionService
from app.services.execution.bitkub_live import BitkubOrderExecutionService
from app.services.execution.paper import PaperOrderExecutionService
from app.services.fees import FeeModel

logger = get_logger(__name__)


def effective_mode() -> TradingMode:
    """The mode actually in force, which is paper unless everything lines up."""
    if (
        env.trading_mode is TradingMode.LIVE
        and env.live_trading_enabled
        and env.has_exchange_credentials
    ):
        return TradingMode.LIVE
    return TradingMode.PAPER


def build_executor(market_data, fee_model: FeeModel | None = None) -> OrderExecutionService:  # noqa: ANN001
    mode = effective_mode()
    if mode is TradingMode.PAPER:
        reason = []
        if env.trading_mode is not TradingMode.LIVE:
            reason.append("TRADING_MODE is not 'live'")
        if not env.live_trading_enabled:
            reason.append("LIVE_TRADING_ENABLED is false")
        if not env.has_exchange_credentials:
            reason.append("Bitkub credentials are absent")
        logger.info("execution.paper_selected", extra={"reasons": reason})
        return PaperOrderExecutionService(market_data, fee_model)

    logger.critical(
        "execution.live_selected",
        extra={"note": "LIVE execution service constructed. Real money is at risk."},
    )
    http = BitkubHTTPClient()

    async def guard() -> None:
        await live_guard.guard_callable("live_order")

    return BitkubOrderExecutionService(
        BitkubTradingClient(http, guard=guard),
        BitkubAccountClient(http),
        fee_model,
    )
