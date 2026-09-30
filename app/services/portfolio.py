"""Portfolio equity: what the bot's money is worth right now. Read-only.

Definitions (also shown on the dashboard):

* **available cash**   — THB in the wallet of the current mode (paper wallet or
  Bitkub). Unknown stays unknown, never zero.
* **invested**         — THB committed to the quantity still held: the stored
  cost basis plus the part of the buy fee not yet charged to a closed trade.
* **holdings value**   — held quantity x current price.
* **unrealized P&L**   — holdings value - invested (net of buy fees; the
  estimated sell fee is reported separately).
* **realized P&L**     — NET P&L of every exit since equity tracking began,
  taken from the persisted risk state (the same number drawdown uses).
* **total equity**     — available cash + holdings value.
* **total P&L**        — realized + unrealized. Partial exits appear exactly
  once: the sold part in realized, the remainder in unrealized.

Each buy (position) is also shown from the operator's side: the part still held
(unrealized, "on paper") and the part already sold (realized, "locked in"),
taken from the stored sell trades. Fully sold positions are listed separately.

Nothing here writes to the database or feeds a trading decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.enums import PositionStatus, TradingMode
from app.db.models import Position, Trade
from app.schemas.trading_settings import TradingSettings
from app.services import equity
from app.services.fees import ZERO, q_money

# A price older than this many protection-loop intervals is shown as stale.
STALE_INTERVALS = 3
MIN_STALE_SECONDS = 30
# Fully sold positions listed at most (totals always cover every sell).
SOLD_LIST_LIMIT = 100


def stale_after_seconds(settings: TradingSettings) -> int:
    return max(MIN_STALE_SECONDS, STALE_INTERVALS * settings.position_check_interval_seconds)


@dataclass(slots=True, frozen=True)
class PriceQuote:
    price: Decimal | None
    as_of: datetime | None


@dataclass(slots=True, frozen=True)
class HeldPosition:
    id: int
    symbol: str
    status: str
    exit_policy: str
    exit_stage: str | None
    trailing_active: bool
    breakeven_moved: bool
    partial_taken: bool
    base_qty: Decimal
    avg_entry_price: Decimal
    cost_basis: Decimal
    unallocated_entry_fee: Decimal
    opened_at: datetime | None


@dataclass(slots=True, frozen=True)
class SoldPart:
    """The already-sold part of one position, from its sell trades."""

    qty: Decimal
    realized: Decimal
    sells: int
    last_sold_at: datetime | None


def price_status(quote: PriceQuote, now: datetime, stale_after: int) -> tuple[str, int | None]:
    if quote.price is None or quote.price <= 0:
        return "MISSING", None
    if quote.as_of is None:
        return "STALE", None
    as_of = quote.as_of if quote.as_of.tzinfo else quote.as_of.replace(tzinfo=UTC)
    age = max(0, int((now - as_of).total_seconds()))
    return ("FRESH" if age <= stale_after else "STALE"), age


def outcome(unrealized: Decimal | None) -> str:
    """PROFIT / LOSS / FLAT, or UNKNOWN when the position cannot be valued."""
    if unrealized is None:
        return "UNKNOWN"
    if unrealized > 0:
        return "PROFIT"
    if unrealized < 0:
        return "LOSS"
    return "FLAT"


def value_position(
    held: HeldPosition,
    quote: PriceQuote,
    *,
    now: datetime,
    stale_after: int,
    fee_rate: Decimal,
    sold: SoldPart | None = None,
) -> dict[str, Any]:
    status, age = price_status(quote, now, stale_after)
    invested = q_money(held.cost_basis + held.unallocated_entry_fee)
    market_value = unrealized = pct = exit_fee = None
    if status != "MISSING":
        assert quote.price is not None
        market_value = q_money(held.base_qty * quote.price)
        unrealized = q_money(market_value - invested)
        pct = q_money(unrealized / invested * Decimal("100")) if invested > 0 else None
        exit_fee = q_money(market_value * fee_rate)
    return {
        "id": held.id,
        "symbol": held.symbol,
        "status": held.status,
        "exit_policy": held.exit_policy,
        "exit_stage": held.exit_stage,
        "trailing_active": held.trailing_active,
        "breakeven_moved": held.breakeven_moved,
        "partial_taken": held.partial_taken,
        "base_qty": str(held.base_qty),
        "avg_entry_price": str(held.avg_entry_price),
        "cost_basis": str(q_money(held.cost_basis)),
        "entry_fee_unrealized": str(q_money(held.unallocated_entry_fee)),
        "invested": str(invested),
        "current_price": str(quote.price) if status != "MISSING" else None,
        "price_status": status,
        "price_age_seconds": age,
        "market_value": _s(market_value),
        "unrealized_pnl": _s(unrealized),
        "unrealized_pct": _s(pct),
        "estimated_exit_fee": _s(exit_fee),
        "outcome": outcome(unrealized),
        "opened_at": held.opened_at.isoformat() if held.opened_at else None,
        # The part of this buy that was already sold (partial exits).
        "sold_qty": str(sold.qty) if sold else "0",
        "sold_realized_pnl": str(q_money(sold.realized)) if sold else "0.00",
        "sells": sold.sells if sold else 0,
        "last_sold_at": sold.last_sold_at.isoformat() if sold and sold.last_sold_at else None,
        "position_pnl": _s(q_money((sold.realized if sold else ZERO) + unrealized) if unrealized is not None else None),
    }


def sold_position(trades: list[Trade]) -> dict[str, Any]:
    """One fully sold buy, from its sell trades (oldest first). Pure.

    ``bought_for`` includes the buy fee and ``sold_for`` is net of the sell fee,
    so ``sold_for - bought_for`` equals the stored net P&L.
    """
    first, last = trades[0], trades[-1]
    qty = sum((t.base_qty for t in trades), ZERO)
    bought = sum((t.base_qty * t.entry_price for t in trades), ZERO)
    sold = sum((t.base_qty * t.exit_price for t in trades), ZERO)
    entry_fees = sum((t.entry_fee for t in trades), ZERO)
    exit_fees = sum((t.exit_fee for t in trades), ZERO)
    realized = q_money(sum((t.net_pnl for t in trades), ZERO))
    bought_for = q_money(bought + entry_fees)
    opened, closed = _utc(first.opened_at), _utc(last.closed_at)
    reasons: list[str] = []
    for t in trades:
        if t.exit_reason and t.exit_reason not in reasons:
            reasons.append(t.exit_reason)
    return {
        "position_id": first.position_id,
        "trade_ids": [t.id for t in trades],
        "symbol": first.symbol,
        "exit_policy": first.exit_policy,
        "base_qty": str(qty),
        "avg_entry_price": str(bought / qty) if qty > 0 else None,
        "avg_exit_price": str(sold / qty) if qty > 0 else None,
        "bought_for": str(bought_for),
        "sold_for": str(q_money(sold - exit_fees)),
        "fees": str(q_money(entry_fees + exit_fees)),
        "realized_pnl": str(realized),
        "realized_pct": _s(q_money(realized / bought_for * Decimal("100")) if bought_for > 0 else None),
        "sells": len(trades),
        "exit_reasons": reasons,
        "opened_at": opened.isoformat() if opened else None,
        "closed_at": closed.isoformat() if closed else None,
        "hold_seconds": int((closed - opened).total_seconds()) if opened and closed else None,
        "outcome": outcome(realized),
    }


def summarize(
    *,
    mode: str,
    cash: Decimal | None,
    realized: Decimal,
    positions: list[dict[str, Any]],
    sold: list[dict[str, Any]] | None = None,
    realized_from_sells: Decimal | None = None,
) -> dict[str, Any]:
    """Portfolio totals from valued positions. Pure: no I/O, deterministic.

    ``realized`` is authoritative (risk state); ``realized_from_sells`` is the
    same figure rebuilt from the sell trades, so the UI can show whether the
    per-position breakdown adds up.
    """
    sold = sold or []
    invested = q_money(sum((Decimal(p["invested"]) for p in positions), ZERO))
    missing = [p["symbol"] for p in positions if p["price_status"] == "MISSING"]
    stale = [p["symbol"] for p in positions if p["price_status"] == "STALE"]

    holdings = unrealized = exit_fees = None
    if not missing:
        holdings = q_money(sum((Decimal(p["market_value"]) for p in positions), ZERO))
        unrealized = q_money(holdings - invested)
        exit_fees = q_money(sum((Decimal(p["estimated_exit_fee"]) for p in positions), ZERO))

    total_equity = q_money(cash + holdings) if cash is not None and holdings is not None else None
    total_pnl = q_money(realized + unrealized) if unrealized is not None else None
    capital_base = (
        q_money(total_equity - total_pnl) if total_equity is not None and total_pnl is not None else None
    )
    total_pct = (
        q_money(total_pnl / capital_base * Decimal("100"))
        if total_pnl is not None and capital_base is not None and capital_base > 0
        else None
    )

    counts = {"PROFIT": 0, "LOSS": 0, "FLAT": 0, "UNKNOWN": 0}
    for p in positions:
        counts[p["outcome"]] += 1
    sold_counts = {"PROFIT": 0, "LOSS": 0, "FLAT": 0, "UNKNOWN": 0}
    for p in sold:
        sold_counts[p["outcome"]] += 1
    realized_held = q_money(sum((Decimal(p["sold_realized_pnl"]) for p in positions), ZERO))

    return {
        "mode": mode,
        "cash_known": cash is not None,
        "available_cash": _s(q_money(cash) if cash is not None else None),
        "invested": str(invested),
        "holdings_value": _s(holdings),
        "unrealized_pnl": _s(unrealized),
        "realized_pnl": str(q_money(realized)),
        "total_pnl": _s(total_pnl),
        "total_pnl_pct": _s(total_pct),
        "total_equity": _s(total_equity),
        "capital_base": _s(capital_base),
        "estimated_exit_fees": _s(exit_fees),
        "equity_after_exit_fees": _s(
            q_money(total_equity - exit_fees) if total_equity is not None and exit_fees is not None else None
        ),
        "prices_complete": not missing,
        "missing_price_symbols": missing,
        "stale_price_symbols": stale,
        "counts": counts,
        "positions": positions,
        # Realized split: from buys still partly held vs buys fully sold.
        "realized_from_held": str(realized_held),
        "realized_from_sold": _s(
            q_money(realized_from_sells - realized_held) if realized_from_sells is not None else None
        ),
        "realized_reconciles": realized_from_sells is not None and q_money(realized_from_sells) == q_money(realized),
        "sold_counts": sold_counts,
        "sold": sold,
    }


# --- loading -------------------------------------------------------------------


def held_positions(session: Session, mode: TradingMode) -> list[HeldPosition]:
    rows = session.execute(
        select(Position)
        .where(
            Position.mode == mode.value,
            Position.status.in_([PositionStatus.OPEN.value, PositionStatus.PARTIALLY_CLOSED.value]),
            Position.base_qty > 0,
        )
        .order_by(Position.opened_at.asc(), Position.id.asc())
    ).scalars().all()
    if not rows:
        return []
    # Buy-fee shares already charged to closed trades (partial exits), per position.
    charged: dict[int, Decimal] = {
        position_id: Decimal(str(total))
        for position_id, total in session.execute(
            select(Trade.position_id, func.coalesce(func.sum(Trade.entry_fee), 0))
            .where(Trade.position_id.in_([p.id for p in rows]))
            .group_by(Trade.position_id)
        ).all()
        if position_id is not None
    }
    return [
        HeldPosition(
            id=p.id,
            symbol=p.symbol,
            status=p.status,
            exit_policy=p.exit_policy,
            exit_stage=p.exit_stage,
            trailing_active=p.trailing_active,
            breakeven_moved=p.breakeven_moved,
            partial_taken=p.partial_tp_taken,
            base_qty=p.base_qty,
            avg_entry_price=p.avg_entry_price,
            cost_basis=p.cost_basis,
            unallocated_entry_fee=max(ZERO, p.entry_fees - charged.get(p.id, ZERO)),
            opened_at=_utc(p.opened_at),
        )
        for p in rows
    ]


def tracking_since(session: Session, mode: TradingMode) -> datetime | None:
    """When realized P&L tracking last restarted (paper reset), if ever."""
    return equity.session_started_at(session, mode)


def sells_since(session: Session, mode: TradingMode, since: datetime | None) -> list[Trade]:
    """Every sell trade of ``mode`` counted in realized P&L, oldest first."""
    stmt = select(Trade).where(Trade.mode == mode.value)
    if since is not None:
        stmt = stmt.where(Trade.closed_at > since)
    return list(session.execute(stmt.order_by(Trade.closed_at.asc(), Trade.id.asc())).scalars().all())


def realized_since_baseline(session: Session, mode: TradingMode, settings: TradingSettings) -> Decimal:
    """NET realized P&L since tracking began, from the persisted risk state (read-only)."""
    view = equity.view(session, mode, settings)
    return q_money(view.realized_equity - view.equity_baseline)


def build(
    session: Session,
    mode: TradingMode,
    settings: TradingSettings,
    *,
    cash: Decimal | None,
    quotes: dict[str, PriceQuote],
    now: datetime,
    fallback: dict[int, PriceQuote] | None = None,
) -> dict[str, Any]:
    """``quotes`` maps symbol -> live ticker; ``fallback`` maps position id ->
    its last persisted mark, used (and flagged stale-aware) when no ticker exists."""
    stale_after = stale_after_seconds(settings)
    fallback = fallback or {}
    held = held_positions(session, mode)
    held_ids = {h.id for h in held}
    since = tracking_since(session, mode)
    sells = sells_since(session, mode, since)

    by_position: dict[str, list[Trade]] = {}
    for t in sells:
        key = f"p{t.position_id}" if t.position_id is not None else f"t{t.id}"
        by_position.setdefault(key, []).append(t)
    sold_parts = {
        trades[0].position_id: SoldPart(
            qty=sum((t.base_qty for t in trades), ZERO),
            realized=sum((t.net_pnl for t in trades), ZERO),
            sells=len(trades),
            last_sold_at=_utc(trades[-1].closed_at),
        )
        for trades in by_position.values()
        if trades[0].position_id in held_ids
    }
    fully_sold = [sold_position(trades) for trades in by_position.values() if trades[0].position_id not in held_ids]
    fully_sold.sort(key=lambda p: p["closed_at"] or "", reverse=True)

    valued = [
        value_position(
            h,
            quotes.get(h.symbol) or fallback.get(h.id) or PriceQuote(None, None),
            now=now,
            stale_after=stale_after,
            fee_rate=settings.trading_fee_rate,
            sold=sold_parts.get(h.id),
        )
        for h in held
    ]
    result = summarize(
        mode=mode.value,
        cash=cash,
        realized=realized_since_baseline(session, mode, settings),
        positions=valued,
        sold=fully_sold,
        realized_from_sells=sum((t.net_pnl for t in sells), ZERO),
    )
    result["sold"] = fully_sold[:SOLD_LIST_LIMIT]
    result["sold_total"] = len(fully_sold)
    result["tracking_since"] = since.isoformat() if since else None
    result["stale_after_seconds"] = stale_after
    result["generated_at"] = now.isoformat()
    return result


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


def _s(value: Decimal | None) -> str | None:
    return str(value) if value is not None else None
