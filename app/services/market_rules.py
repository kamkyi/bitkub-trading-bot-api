"""Per-market exchange rules, parsed defensively from Bitkub ``market/symbols``.

Verified against the stored payload (2026-09):

* ``min_quote_size``      — minimum order value in THB (10 for majors, 200 for
                            some newer listings). Enforced for every buy.
* ``quote_quantity_scale``— THB decimals (2). Buy amounts round DOWN to it.
* ``base_quantity_scale`` — decimals of the base asset. Sell quantities round
                            DOWN to it (8 for BTC, 1 for PEPE).
* ``freeze_buy`` / ``freeze_sell`` / ``status`` — market availability.

Deliberately NOT enforced: ``quantity_step``. For BTC_THB it reads "1" (whole
coins) while ``base_quantity_scale`` is 8; enforcing it would round a normal
sell down to zero and make an exit impossible. Its meaning is unverified (see
docs/BITKUB_API.md). Uncertain data never makes an order larger or an exit
impossible — it only ever blocks new entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.enums import RiskReasonCode, TradingMode
from app.db.models import Market
from app.schemas.trading_settings import TradingSettings
from app.services.risk_policy.gates import GateResult


@dataclass(frozen=True, slots=True)
class MarketRules:
    symbol: str
    known: bool
    status: str | None = None
    min_quote_thb: Decimal | None = None
    quote_scale: int | None = None
    base_scale: int | None = None
    price_step: Decimal | None = None
    freeze_buy: bool | None = None
    freeze_sell: bool | None = None

    @property
    def base_step(self) -> Decimal | None:
        if self.base_scale is None:
            return None
        return Decimal(1).scaleb(-self.base_scale)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol, "known": self.known, "status": self.status,
            "min_quote_thb": str(self.min_quote_thb) if self.min_quote_thb is not None else None,
            "quote_scale": self.quote_scale, "base_scale": self.base_scale,
            "price_step": str(self.price_step) if self.price_step is not None else None,
            "freeze_buy": self.freeze_buy, "freeze_sell": self.freeze_sell,
        }


def _dec(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return out if out.is_finite() and out >= 0 else None


def _scale(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        out = int(value)
    except (TypeError, ValueError):
        return None
    return out if 0 <= out <= 18 else None


def _flag(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def parse(symbol: str, raw: dict[str, Any] | None, status: str | None = None) -> MarketRules:
    if not isinstance(raw, dict):
        return MarketRules(symbol=symbol, known=False, status=status)
    return MarketRules(
        symbol=symbol,
        known=True,
        status=str(raw.get("status") or status or "") or None,
        min_quote_thb=_dec(raw.get("min_quote_size")),
        quote_scale=_scale(raw.get("quote_quantity_scale", raw.get("quote_asset_scale"))),
        base_scale=_scale(raw.get("base_quantity_scale", raw.get("base_asset_scale"))),
        price_step=_dec(raw.get("price_step")),
        freeze_buy=_flag(raw.get("freeze_buy")),
        freeze_sell=_flag(raw.get("freeze_sell")),
    )


def load(session: Session, symbol: str) -> MarketRules:
    row = session.execute(select(Market).where(Market.symbol == symbol)).scalars().first()
    if row is None:
        return MarketRules(symbol=symbol, known=False)
    return parse(symbol, row.raw, row.status)


def entry_gate(rules: MarketRules, mode: TradingMode, settings: TradingSettings) -> tuple[GateResult, Decimal | None]:
    """Can a new position be opened on this market? Returns (gate, minimum order THB).

    LIVE: any missing rule blocks the entry. PAPER: a missing minimum falls
    back to the configured floor, so paper still behaves like live where the
    data exists.
    """
    inputs = rules.to_dict()
    if rules.known and rules.status and rules.status.lower() not in {"active"}:
        return GateResult(False, RiskReasonCode.MARKET_INACTIVE,
                          f"{rules.symbol} is not an active market (status: {rules.status}).", inputs), None
    if rules.freeze_buy or rules.freeze_sell:
        side = "buying" if rules.freeze_buy else "selling"
        return GateResult(
            False, RiskReasonCode.MARKET_FROZEN,
            f"{side.capitalize()} is frozen on {rules.symbol}; a position there could not be "
            "safely opened or exited.", inputs,
        ), None

    minimum = rules.min_quote_thb
    if mode is TradingMode.LIVE:
        if not rules.known or minimum is None or rules.base_scale is None or rules.freeze_sell is None:
            return GateResult(
                False, RiskReasonCode.PRECISION_UNAVAILABLE,
                f"Exchange order rules for {rules.symbol} are unavailable or incomplete; "
                "a live order cannot be validated, so no trade.", inputs,
            ), None
    elif minimum is None:
        minimum = settings.exchange_min_order_thb_fallback
    # The configured floor may only ever raise the exchange minimum.
    minimum = max(minimum, settings.exchange_min_order_thb_fallback)
    return GateResult(True, None, "", inputs), minimum
