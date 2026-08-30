"""Read endpoints for signals, positions, orders, trades and candles."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import CurrentUser, DbSession, require_csrf
from app.core.enums import ExitReason, OrderSide, Timeframe
from app.core.errors import NotFoundError
from app.db.models import Order, Position, Trade
from app.exchanges.bitkub import symbols as sym
from app.services import candle_store, scanner, settings_service
from app.services.execution.factory import effective_mode
from app.services.position_manager import position_summary

router = APIRouter(tags=["trading-data"])


class ClosePositionRequest(BaseModel):
    fraction: Decimal | None = Field(default=None, gt=0, le=1)
    reason: str = Field(default=ExitReason.MANUAL.value)


@router.get("/signals")
def list_signals(
    db: DbSession,
    _user: CurrentUser,
    limit: int = Query(default=100, ge=1, le=500),
    symbol: str | None = None,
) -> dict[str, Any]:
    rows = scanner.latest_signals(db, limit=limit, symbol=symbol)
    return {"signals": [scanner.signal_to_dict(s) for s in rows]}


@router.get("/signals/latest")
def latest_signals(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """One signal per watched market, ranked best-first — the opportunity scanner."""
    rows = scanner.latest_signal_per_symbol(db)
    return {
        "signals": [scanner.signal_to_dict(s) for s in rows],
        "generated_at": datetime.now(UTC).isoformat(),
    }


@router.get("/positions")
def list_positions(
    db: DbSession,
    _user: CurrentUser,
    status: str | None = Query(default=None, description="OPEN | PARTIALLY_CLOSED | CLOSED | STOPPED_OUT"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    mode = effective_mode()
    stmt = select(Position).where(Position.mode == mode.value)
    if status:
        stmt = stmt.where(Position.status == status.upper())
    rows = list(
        db.execute(stmt.order_by(Position.opened_at.desc()).limit(limit)).scalars().all()
    )
    from app.runtime.engine import engine

    out = []
    for position in rows:
        price = engine.market_data.reference_price(db, position.symbol)
        out.append(position_summary(position, price))
    return {"positions": out, "mode": mode.value}


@router.post("/positions/{position_id}/close")
async def close_position(
    position_id: int,
    payload: ClosePositionRequest,
    request: Request,
    db: DbSession,
    _user: CurrentUser,
) -> dict[str, Any]:
    """Manually close (or partially close) a position."""
    require_csrf(request)
    from app.runtime.engine import engine

    position = db.get(Position, position_id)
    if position is None:
        raise NotFoundError(f"Position {position_id} does not exist.")

    cfg = settings_service.load(db)
    price = engine.market_data.reference_price(db, position.symbol)
    manager = engine.order_manager(cfg)
    outcome = await manager.close_position(
        position_id,
        reason=ExitReason.MANUAL,
        settings=cfg,
        fraction=payload.fraction,
        reference_price=price,
    )
    return outcome.to_dict()


@router.get("/orders")
def list_orders(
    db: DbSession,
    _user: CurrentUser,
    status: str | None = None,
    symbol: str | None = None,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    mode = effective_mode()
    stmt = select(Order).where(Order.mode == mode.value)
    if status:
        stmt = stmt.where(Order.status == status)
    if symbol:
        stmt = stmt.where(Order.symbol == sym.normalize(symbol))
    rows = list(db.execute(stmt.order_by(Order.created_at.desc()).limit(limit)).scalars().all())
    return {
        "orders": [
            {
                "id": o.id,
                "client_order_id": o.client_order_id,
                "exchange_order_id": o.exchange_order_id,
                "symbol": o.symbol,
                "side": o.side,
                "type": o.order_type,
                "status": o.status,
                "mode": o.mode,
                "intent": o.intent,
                "reason": o.reason,
                "requested_quote_amount": (
                    str(o.requested_quote_amount) if o.requested_quote_amount is not None else None
                ),
                "requested_base_qty": (
                    str(o.requested_base_qty) if o.requested_base_qty is not None else None
                ),
                "filled_base_qty": str(o.filled_base_qty),
                "filled_quote_amount": str(o.filled_quote_amount),
                "avg_fill_price": str(o.avg_fill_price) if o.avg_fill_price is not None else None,
                "fee_paid": str(o.fee_paid),
                "slippage_cost": str(o.slippage_cost),
                "created_at": o.created_at.isoformat(),
                "closed_at": o.closed_at.isoformat() if o.closed_at else None,
                "error": o.error,
                "fills": [
                    {
                        "price": str(f.price),
                        "base_qty": str(f.base_qty),
                        "quote_amount": str(f.quote_amount),
                        "fee": str(f.fee),
                        "filled_at": f.filled_at.isoformat(),
                    }
                    for f in o.fills
                ],
            }
            for o in rows
        ],
        "mode": mode.value,
    }


@router.get("/trades")
def list_trades(
    db: DbSession,
    _user: CurrentUser,
    symbol: str | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
) -> dict[str, Any]:
    mode = effective_mode()
    stmt = select(Trade).where(Trade.mode == mode.value)
    if symbol:
        stmt = stmt.where(Trade.symbol == sym.normalize(symbol))
    rows = list(db.execute(stmt.order_by(Trade.closed_at.desc()).limit(limit)).scalars().all())
    return {
        "trades": [
            {
                "id": t.id,
                "position_id": t.position_id,
                "symbol": t.symbol,
                "mode": t.mode,
                "strategy": t.strategy,
                "base_qty": str(t.base_qty),
                "entry_price": str(t.entry_price),
                "exit_price": str(t.exit_price),
                "gross_pnl": str(t.gross_pnl),
                "entry_fee": str(t.entry_fee),
                "exit_fee": str(t.exit_fee),
                "slippage_cost": str(t.slippage_cost),
                "net_pnl": str(t.net_pnl),
                "return_pct": str(t.return_pct) if t.return_pct is not None else None,
                "opened_at": t.opened_at.isoformat(),
                "closed_at": t.closed_at.isoformat(),
                "hold_seconds": t.hold_seconds,
                "exit_reason": t.exit_reason,
                "is_win": t.is_win,
            }
            for t in rows
        ],
        "mode": mode.value,
    }


@router.get("/markets/{symbol}/candles")
def market_candles(
    symbol: str,
    db: DbSession,
    _user: CurrentUser,
    timeframe: str = Query(default="1h"),
    limit: int = Query(default=300, ge=10, le=1000),
) -> dict[str, Any]:
    """Stored OHLCV plus the indicator overlays the market detail chart draws."""
    from app.indicators import core
    from app.indicators.engine import indicator_engine

    canonical = sym.normalize(symbol)
    try:
        tf = Timeframe(timeframe)
    except ValueError as exc:
        raise NotFoundError(f"Unsupported timeframe '{timeframe}'.") from exc

    frame = candle_store.load_frame(db, canonical, tf, limit=limit)
    if frame.empty:
        return {"symbol": canonical, "timeframe": tf.value, "candles": [], "indicators": {}}

    close = frame["close"]
    ema20, ema50, ema200 = core.ema(close, 20), core.ema(close, 50), core.ema(close, 200)
    rsi = core.rsi(close, 14)
    macd_line, macd_signal, macd_hist = core.macd(close)
    atr = core.atr(frame["high"], frame["low"], close, 14)

    def series(values) -> list[float | None]:  # noqa: ANN001
        return [None if v != v else round(float(v), 8) for v in values]  # NaN != NaN

    snapshot = indicator_engine.compute(frame, tf)
    return {
        "symbol": canonical,
        "timeframe": tf.value,
        "candles": [
            {
                "time": int(row.open_time.timestamp()),
                "open": float(row.open),
                "high": float(row.high),
                "low": float(row.low),
                "close": float(row.close),
                "volume": float(row.volume),
            }
            for row in frame.itertuples()
        ],
        "indicators": {
            "ema20": series(ema20),
            "ema50": series(ema50),
            "ema200": series(ema200),
            "rsi14": series(rsi),
            "macd": series(macd_line),
            "macd_signal": series(macd_signal),
            "macd_hist": series(macd_hist),
            "atr14": series(atr),
        },
        "snapshot": snapshot.to_dict(),
        "levels": {
            "support": snapshot.support,
            "resistance": snapshot.resistance,
        },
    }


@router.get("/markets/{symbol}/orderbook")
async def market_orderbook(symbol: str, _user: CurrentUser, limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    from app.runtime.engine import engine

    book = await engine.market_data.get_orderbook(symbol, limit=limit)
    return {
        "symbol": book.symbol,
        "bids": [{"price": str(lv.price), "size": str(lv.size)} for lv in book.bids],
        "asks": [{"price": str(lv.price), "size": str(lv.size)} for lv in book.asks],
        "best_bid": str(book.best_bid) if book.best_bid else None,
        "best_ask": str(book.best_ask) if book.best_ask else None,
        "mid_price": str(book.mid_price) if book.mid_price else None,
        "buy_side_liquidity_thb": str(book.quote_liquidity(OrderSide.BUY)),
        "fetched_at": book.fetched_at.isoformat(),
    }
