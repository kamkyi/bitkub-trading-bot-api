"""Read endpoints for signals, positions, orders, trades and candles."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from app.api.deps import CurrentUser, DbSession, require_csrf
from app.core.enums import ExitReason, OrderSide, Timeframe
from app.core.errors import NotFoundError
from app.core.logging import redact_value
from app.db.models import Order, Position, RiskDecision, Trade
from app.exchanges.bitkub import symbols as sym
from app.services import candle_store, order_state, scanner, settings_service, trade_plan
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
    decisions = _decision_ids(db, [s.id for s in rows])
    return {"signals": [scanner.signal_to_dict(s) | {"risk_decision_id": decisions.get(s.id)} for s in rows]}


@router.get("/signals/latest")
def latest_signals(db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """One signal per watched market, ranked best-first — the opportunity scanner."""
    rows = scanner.latest_signal_per_symbol(db)
    decisions = _decision_ids(db, [s.id for s in rows])
    return {
        "signals": [scanner.signal_to_dict(s) | {"risk_decision_id": decisions.get(s.id)} for s in rows],
        "generated_at": datetime.now(UTC).isoformat(),
    }


def _decision_ids(db, signal_ids: list[int]) -> dict[int, int]:  # noqa: ANN001
    """Latest risk decision per signal (only BUY candidates have one)."""
    if not signal_ids:
        return {}
    rows = db.execute(
        select(RiskDecision.signal_id, func.max(RiskDecision.id))
        .where(RiskDecision.signal_id.in_(signal_ids))
        .group_by(RiskDecision.signal_id)
    ).all()
    return {signal_id: decision_id for signal_id, decision_id in rows}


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
        pending = order_state.active_orders(db, mode.value, intent="EXIT", position_id=position.id)
        out.append(position_summary(position, price) | {"pending_exit": bool(pending)})
    active_statuses = {"OPEN", "PARTIALLY_CLOSED"}
    active = [row for row in out if row["status"] in active_statuses]
    historical = [row for row in out if row["status"] not in active_statuses]

    def total(rows: list[dict[str, Any]], field: str) -> str:
        return str(sum((Decimal(row[field]) for row in rows), Decimal("0")))

    status_counts: dict[str, int] = {}
    for row in out:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1

    return {
        "positions": out,
        "mode": mode.value,
        "summary": {
            "returned_count": len(out),
            "active_count": len(active),
            "historical_count": len(historical),
            "status_counts": status_counts,
            "deployed_cost_basis": total(active, "remaining_cost_basis"),
            "market_value": total(active, "market_value"),
            "unrealized_pnl": total(active, "unrealized_pnl"),
            "realized_pnl": total(out, "realized_pnl"),
        },
    }


@router.get("/positions/{position_id}/plan")
def position_plan(position_id: int, db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """The Trade Plan: current protection, levels, and what the trade can still lose."""
    from app.runtime.engine import engine

    position = db.get(Position, position_id)
    if position is None or position.mode != effective_mode().value:
        raise NotFoundError(f"Position {position_id} does not exist.")
    price = engine.market_data.reference_price(db, position.symbol)
    return trade_plan.build(db, position, price, settings_service.load(db))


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
                # Redacted and bounded; the UI shows the safe error_code instead.
                "error": _safe_error(o.error),
                "error_code": o.error_code,
                "risk_decision_id": o.risk_decision_id,
                "settings_version": o.settings_version,
                "expected_price": str(o.reference_price) if o.reference_price is not None else None,
                "slippage_pct": _slippage_pct(o),
                "submitted_at": o.submitted_at.isoformat() if o.submitted_at else None,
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


@router.get("/orders/{order_id}/events")
def order_events(order_id: int, db: DbSession, _user: CurrentUser) -> dict[str, Any]:
    """Every state the order passed through — the lifecycle timeline."""
    order = db.get(Order, order_id)
    if order is None or order.mode != effective_mode().value:
        raise NotFoundError(f"Order {order_id} does not exist.")
    return {
        "order_id": order.id,
        "status": order.status,
        "events": [
            {
                "ts": e.ts.isoformat(),
                "from": e.from_status,
                "to": e.to_status,
                "reason_code": e.reason_code,
                "detail": _safe_error(e.detail),
            }
            for e in order_state.events_for(db, order.id)
        ],
    }


def _safe_error(text: str | None) -> str | None:
    if not text:
        return None
    return str(redact_value(text))[:300]


def _slippage_pct(order: Order) -> str | None:
    ref, avg = order.reference_price, order.avg_fill_price
    if not ref or not avg or ref <= 0:
        return None
    adverse = (avg - ref) if order.side == OrderSide.BUY.value else (ref - avg)
    return str((adverse / ref * Decimal("100")).quantize(Decimal("0.0001")))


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
                "exit_policy": t.exit_policy,
                "initial_risk_thb": str(t.initial_risk_thb) if t.initial_risk_thb is not None else None,
                "r_multiple": str(t.r_multiple) if t.r_multiple is not None else None,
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
