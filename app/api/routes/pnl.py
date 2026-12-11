"""P&L, portfolio overview and analytics endpoints. NET is always primary."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Query
from fastapi.concurrency import run_in_threadpool

from app.api.deps import CurrentUser, DbSession
from app.core.enums import TradingMode
from app.services import bot_state, pnl, portfolio, settings_service
from app.services.execution.factory import effective_mode
from app.services.fees import ZERO, infrastructure_cost_for_period, q_money
from app.services.order_manager import open_positions
from app.services.position_manager import position_summary

router = APIRouter(tags=["pnl"])


@router.get("/pnl/today")
def pnl_today(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Today's realised and unrealised position, plus milestone progress.

    The milestone is reported as a *milestone*, not a quota. Progress above 100%
    is reported honestly rather than capped.
    """
    mode = effective_mode()
    cfg = settings_service.load(db)
    daily = pnl.daily_state(db, mode)
    unrealized = pnl.unrealized_total(db, mode)

    milestone = cfg.daily_profit_milestone_thb
    progress_pct = (
        q_money(daily.realized_net_pnl / milestone * Decimal("100")) if milestone > 0 else None
    )

    return {
        "date": daily.trade_date.isoformat(),
        "mode": mode.value,
        "realized_gross_pnl": str(daily.realized_gross_pnl),
        "realized_net_pnl": str(daily.realized_net_pnl),
        "unrealized_pnl": str(unrealized),
        "total_net_pnl": str(q_money(daily.realized_net_pnl + unrealized)),
        "fees": str(daily.fees),
        "trades_count": daily.trades_count,
        "wins": daily.wins,
        "losses": daily.losses,
        "consecutive_losses": daily.consecutive_losses,
        "milestone": {
            "user_desired_target": str(milestone),
            "realized_net": str(daily.realized_net_pnl),
            "progress_pct": str(progress_pct) if progress_pct is not None else None,
            "reached": daily.milestone_reached,
            "note": (
                "The daily milestone is a target, not an obligation. Zero trades and zero "
                "profit is a valid outcome when no acceptable setup exists."
            ),
        },
        "profit_protection": {
            "enabled": cfg.profit_protection.enabled,
            "peak_net_pnl": str(daily.peak_net_pnl),
            "protected_floor": str(daily.protected_floor) if daily.protected_floor else None,
            "activation_ratio": str(cfg.profit_protection.activation_ratio),
            "lock_in_ratio": str(cfg.profit_protection.lock_in_ratio),
            "active": daily.protected_floor is not None,
        },
        "daily_loss_limit": {
            "limit": str(cfg.daily_max_loss_thb),
            "used": str(q_money(max(ZERO, -daily.realized_net_pnl))),
            "hit": daily.daily_loss_limit_hit,
            "remaining": str(
                q_money(max(ZERO, cfg.daily_max_loss_thb + min(ZERO, daily.realized_net_pnl)))
            ),
        },
    }


@router.get("/pnl/history")
def pnl_history(
    db: DbSession,
    _user: CurrentUser,
    days: int = Query(default=30, ge=1, le=3650),
) -> dict[str, Any]:
    mode = effective_mode()
    cfg = settings_service.load(db)
    rows = pnl.history(db, mode, days=days)

    cumulative = ZERO
    series = []
    for row in rows:
        cumulative += row.realized_net_pnl
        series.append(
            {
                "date": row.trade_date.isoformat(),
                "realized_gross_pnl": str(row.realized_gross_pnl),
                "realized_net_pnl": str(row.realized_net_pnl),
                "cumulative_net_pnl": str(q_money(cumulative)),
                "fees": str(row.fees),
                "slippage_cost": str(row.slippage_cost),
                "trades": row.trades_count,
                "wins": row.wins,
                "losses": row.losses,
                "milestone_reached": row.milestone_reached,
                "protected_floor": str(row.protected_floor) if row.protected_floor else None,
            }
        )

    metrics = pnl.performance_metrics(db, mode, days=days, settings=cfg)
    infra = infrastructure_cost_for_period(cfg.server_monthly_cost_thb, days)
    return {
        "mode": mode.value,
        "window_days": days,
        "series": series,
        "metrics": metrics,
        "costs": {
            "server_monthly_cost_thb": str(cfg.server_monthly_cost_thb),
            "infrastructure_cost_for_period": str(infra),
            "trading_net_profit": metrics["net_pnl"],
            "operational_net_profit": metrics["operational_net_pnl"],
            "note": (
                "Infrastructure cost is pro-rated across the reporting window "
                "(monthly cost / 30.44 days), never charged in full to a single day."
            ),
        },
    }


@router.get("/portfolio/overview")
def overview(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Everything the Overview page needs in one round trip."""
    from app.runtime.engine import engine

    mode = effective_mode()
    cfg = settings_service.load(db)
    state = bot_state.get_state(db)
    daily = pnl.daily_state(db, mode)
    deployed = pnl.deployed_capital(db, mode)
    exposure = pnl.gross_exposure(db, mode)
    unrealized = pnl.unrealized_total(db, mode)
    positions = open_positions(db, mode)

    position_views = []
    for position in positions:
        price = engine.market_data.reference_price(db, position.symbol)
        position_views.append(position_summary(position, price))

    allocated = cfg.allocated_capital_thb
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": mode.value,
        "is_paper": mode is TradingMode.PAPER,
        "bot": bot_state.snapshot(state),
        "capital": {
            "allocated_capital": str(allocated),
            "max_bot_capital": str(cfg.max_bot_capital_thb),
            "deployed_capital": str(deployed),
            "available_capital": str(q_money(max(ZERO, allocated - deployed))),
            "gross_exposure": str(exposure),
            "max_portfolio_exposure": str(cfg.max_portfolio_exposure_thb),
            "exposure_utilisation_pct": (
                str(q_money(exposure / cfg.max_portfolio_exposure_thb * Decimal("100")))
                if cfg.max_portfolio_exposure_thb > 0
                else "0"
            ),
        },
        "pnl": {
            "realized_net_today": str(daily.realized_net_pnl),
            "realized_gross_today": str(daily.realized_gross_pnl),
            "unrealized": str(unrealized),
            "total_net_today": str(q_money(daily.realized_net_pnl + unrealized)),
            "fees_today": str(daily.fees),
            "trades_today": daily.trades_count,
        },
        "milestone": {
            "target": str(cfg.daily_profit_milestone_thb),
            "reached": daily.milestone_reached,
            "progress_pct": (
                str(q_money(daily.realized_net_pnl / cfg.daily_profit_milestone_thb * Decimal("100")))
                if cfg.daily_profit_milestone_thb > 0
                else None
            ),
            "protected_floor": str(daily.protected_floor) if daily.protected_floor else None,
        },
        "limits": {
            "daily_max_loss": str(cfg.daily_max_loss_thb),
            "daily_loss_hit": daily.daily_loss_limit_hit,
            "max_simultaneous_positions": cfg.max_simultaneous_positions,
            "open_positions": len(positions),
            "max_trades_per_day": cfg.max_trades_per_day,
            "consecutive_losses": daily.consecutive_losses,
            "max_consecutive_losses": cfg.max_consecutive_losses,
        },
        "positions": position_views,
        "engine": engine.status(),
    }


@router.get("/portfolio/equity")
async def portfolio_equity(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Total equity = available THB + open positions at current prices. Read-only.

    Cash and positions always come from the effective mode only; an executor of a
    different mode, or an unreadable balance, reports cash as unknown.
    """
    from app.runtime.engine import engine

    mode = effective_mode()
    executor = engine.executor
    cash = (
        await executor.available_quote_balance("THB")
        if getattr(executor, "mode", None) is mode
        else None
    )

    def _build() -> dict[str, Any]:
        cfg = settings_service.load(db)
        held = portfolio.held_positions(db, mode)
        quotes: dict[str, portfolio.PriceQuote] = {}
        for symbol in {h.symbol for h in held}:
            ticker = engine.market_data.get_cached_ticker(symbol)
            if ticker is not None:
                quotes[symbol] = portfolio.PriceQuote(ticker.last, ticker.fetched_at)
        fallback = {
            p.id: portfolio.PriceQuote(p.last_price, p.last_price_at)
            for p in open_positions(db, mode)
            if p.last_price is not None
        }
        return portfolio.build(
            db, mode, cfg, cash=cash, quotes=quotes, now=datetime.now(UTC), fallback=fallback
        )

    return await run_in_threadpool(_build)


@router.get("/wallet")
async def wallet(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Wallet view. In live mode an unreadable balance reports UNKNOWN, not zero."""
    from app.runtime.engine import engine

    mode = effective_mode()
    cfg = settings_service.load(db)
    balance = await engine.executor.available_quote_balance("THB")
    balances: dict[str, str] = {}
    if hasattr(engine.executor, "balances"):
        raw = await engine.executor.balances()  # type: ignore[attr-defined]
        balances = {k: str(v) for k, v in raw.items()}

    deployed = pnl.deployed_capital(db, mode)
    return {
        "mode": mode.value,
        "quote_available": str(balance) if balance is not None else None,
        "quote_balance_known": balance is not None,
        "balances": balances,
        "bot_allocated_capital": str(cfg.allocated_capital_thb),
        "bot_deployed_capital": str(deployed),
        "bot_remaining_allocation": str(q_money(max(ZERO, cfg.allocated_capital_thb - deployed))),
        "unallocated_wallet_funds": (
            str(q_money(max(ZERO, balance - cfg.allocated_capital_thb)))
            if balance is not None and balance > cfg.allocated_capital_thb
            else None
        ),
        "note": (
            "The bot may never deploy more than its allocated capital, regardless of the "
            "wallet balance. In live mode an unknown balance blocks all trading."
        ),
    }
