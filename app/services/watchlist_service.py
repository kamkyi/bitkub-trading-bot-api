"""Dynamic watchlist management.

The watchlist is data, not code. Nothing in this system hard-codes a set of
coins: the seven defaults exist only to populate an empty table on first boot,
after which the operator owns the list entirely. Symbols are always validated
against the exchange catalogue on the backend before they are accepted.
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import AuditEvent, Severity
from app.core.errors import NotFoundError, ValidationError
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Market, WatchlistItem
from app.exchanges.bitkub import symbols as sym
from app.services import audit
from app.services.strategy import registry as strategy_registry

logger = get_logger(__name__)

# Practical ceiling. Scanning more than this on a 2 GB droplet will start to
# collide with Bitkub rate limits before it collides with CPU.
MAX_WATCHLIST_SIZE = 60


def seed_defaults(session: Session) -> int:
    """Populate an empty watchlist from DEFAULT_WATCHLIST. Never overwrites."""
    existing = session.execute(select(WatchlistItem).limit(1)).scalars().first()
    if existing is not None:
        return 0
    created = 0
    for index, raw in enumerate(env.watchlist_seed):
        try:
            symbol = sym.normalize(raw)
        except ValueError:
            logger.warning("watchlist.bad_seed_symbol", extra={"raw_symbol": raw})
            continue
        session.add(WatchlistItem(symbol=symbol, enabled=True, priority=(index + 1) * 10))
        created += 1
    if created:
        audit.record(
            session,
            AuditEvent.WATCHLIST_CHANGED,
            f"Seeded {created} default watchlist markets on first start.",
            actor="system:bootstrap",
            data={"symbols": env.watchlist_seed},
        )
    return created


def list_items(session: Session, *, active_only: bool = False) -> list[WatchlistItem]:
    items = list(
        session.execute(select(WatchlistItem).order_by(WatchlistItem.priority.asc())).scalars().all()
    )
    if active_only:
        items = [i for i in items if i.is_active]
    return items


def active_symbols(session: Session) -> list[str]:
    return [i.symbol for i in list_items(session, active_only=True)]


def _validate_symbol(session: Session, raw_symbol: str) -> str:
    """Normalise and check the symbol against the exchange catalogue."""
    try:
        symbol = sym.normalize(raw_symbol)
    except ValueError as exc:
        raise ValidationError(f"'{raw_symbol}' is not a recognisable market symbol.") from exc

    market = session.execute(select(Market).where(Market.symbol == symbol)).scalars().first()
    if market is None:
        known = session.execute(select(Market).limit(1)).scalars().first()
        if known is None:
            # Catalogue not yet synced — accept but flag, rather than block setup.
            logger.warning("watchlist.catalogue_empty", extra={"symbol": symbol})
            return symbol
        raise ValidationError(
            f"{symbol} is not listed on the exchange. Search available markets first.",
            details={"symbol": symbol},
        )
    if not market.is_tradable:
        raise ValidationError(
            f"{symbol} is listed but its status is '{market.status}', so it is not tradable.",
            details={"symbol": symbol, "status": market.status},
        )
    return symbol


def add_item(session: Session, payload: dict[str, Any], *, actor: str) -> WatchlistItem:
    symbol = _validate_symbol(session, str(payload.get("symbol", "")))

    if len(list_items(session)) >= MAX_WATCHLIST_SIZE:
        raise ValidationError(
            f"The watchlist is limited to {MAX_WATCHLIST_SIZE} markets to stay within "
            "exchange rate limits and server capacity."
        )

    existing = session.execute(
        select(WatchlistItem).where(WatchlistItem.symbol == symbol)
    ).scalars().first()
    if existing is not None:
        raise ValidationError(f"{symbol} is already on the watchlist.", details={"symbol": symbol})

    item = WatchlistItem(symbol=symbol)
    _apply_fields(item, payload)
    session.add(item)
    session.flush()
    audit.record(
        session,
        AuditEvent.WATCHLIST_CHANGED,
        f"Added {symbol} to the watchlist.",
        actor=actor,
        symbol=symbol,
        data=_item_dict(item),
    )
    return item


def update_item(session: Session, item_id: int, payload: dict[str, Any], *, actor: str) -> WatchlistItem:
    item = session.get(WatchlistItem, item_id)
    if item is None:
        raise NotFoundError(f"Watchlist item {item_id} does not exist.")
    before = _item_dict(item)
    _apply_fields(item, payload)
    session.flush()
    audit.record(
        session,
        AuditEvent.WATCHLIST_CHANGED,
        f"Updated watchlist entry for {item.symbol}.",
        actor=actor,
        symbol=item.symbol,
        data={"before": before, "after": _item_dict(item)},
    )
    return item


def remove_item(session: Session, item_id: int, *, actor: str) -> str:
    item = session.get(WatchlistItem, item_id)
    if item is None:
        raise NotFoundError(f"Watchlist item {item_id} does not exist.")
    symbol = item.symbol
    session.delete(item)
    audit.record(
        session,
        AuditEvent.WATCHLIST_CHANGED,
        f"Removed {symbol} from the watchlist.",
        actor=actor,
        severity=Severity.WARNING,
        symbol=symbol,
    )
    return symbol


def pause_item(session: Session, item_id: int, minutes: int, *, actor: str) -> WatchlistItem:
    item = session.get(WatchlistItem, item_id)
    if item is None:
        raise NotFoundError(f"Watchlist item {item_id} does not exist.")
    if minutes <= 0:
        item.paused = False
        item.paused_until = None
        message = f"Resumed scanning for {item.symbol}."
    else:
        item.paused = True
        item.paused_until = utcnow() + timedelta(minutes=minutes)
        message = f"Paused {item.symbol} for {minutes} minutes."
    audit.record(
        session, AuditEvent.WATCHLIST_CHANGED, message, actor=actor, symbol=item.symbol
    )
    return item


def _apply_fields(item: WatchlistItem, payload: dict[str, Any]) -> None:
    if "enabled" in payload:
        item.enabled = bool(payload["enabled"])
    if "paused" in payload:
        item.paused = bool(payload["paused"])
        if not item.paused:
            item.paused_until = None
    if "priority" in payload and payload["priority"] is not None:
        priority = int(payload["priority"])
        if not 1 <= priority <= 10000:
            raise ValidationError("priority must be between 1 and 10000.")
        item.priority = priority
    if "strategy_name" in payload:
        name = payload["strategy_name"]
        if name:
            if name not in strategy_registry.names():
                raise ValidationError(
                    f"Unknown strategy '{name}'.",
                    details={"available": strategy_registry.names()},
                )
            item.strategy_name = name
        else:
            item.strategy_name = None
    if "min_score_override" in payload:
        value = payload["min_score_override"]
        if value is None:
            item.min_score_override = None
        else:
            score = int(value)
            if not 0 <= score <= 100:
                raise ValidationError("min_score_override must be between 0 and 100.")
            item.min_score_override = score
    if "max_position_thb_override" in payload:
        value = payload["max_position_thb_override"]
        if value is None:
            item.max_position_thb_override = None
        else:
            amount = Decimal(str(value))
            if amount <= 0:
                raise ValidationError("max_position_thb_override must be greater than zero.")
            item.max_position_thb_override = amount
    if "notes" in payload:
        notes = payload["notes"]
        item.notes = str(notes)[:512] if notes else None


def _item_dict(item: WatchlistItem) -> dict[str, Any]:
    return {
        "id": item.id,
        "symbol": item.symbol,
        "enabled": item.enabled,
        "paused": item.paused,
        "paused_until": item.paused_until.isoformat() if item.paused_until else None,
        "is_active": item.is_active,
        "priority": item.priority,
        "strategy_name": item.strategy_name,
        "min_score_override": item.min_score_override,
        "max_position_thb_override": (
            str(item.max_position_thb_override) if item.max_position_thb_override else None
        ),
        "notes": item.notes,
    }


def to_dict(item: WatchlistItem) -> dict[str, Any]:
    return _item_dict(item)


def search_markets(session: Session, query: str, *, limit: int = 50) -> list[dict[str, Any]]:
    """Search the exchange catalogue so the UI can offer real, tradable symbols."""
    stmt = select(Market)
    term = query.strip().upper()
    if term:
        stmt = stmt.where(Market.symbol.ilike(f"%{term}%"))
    stmt = stmt.order_by(Market.quote_volume_24h.desc().nullslast()).limit(min(limit, 200))
    rows = session.execute(stmt).scalars().all()
    watched = {i.symbol for i in list_items(session)}
    return [
        {
            "symbol": m.symbol,
            "base_asset": m.base_asset,
            "quote_asset": m.quote_asset,
            "status": m.status,
            "last_price": str(m.last_price) if m.last_price is not None else None,
            "percent_change_24h": (
                str(m.percent_change_24h) if m.percent_change_24h is not None else None
            ),
            "quote_volume_24h": (
                str(m.quote_volume_24h) if m.quote_volume_24h is not None else None
            ),
            "on_watchlist": m.symbol in watched,
            "tradable": m.is_tradable,
        }
        for m in rows
    ]
