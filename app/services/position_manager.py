"""Open-position management: marks, stop ratchets and exit triggers.

This module decides *when* a position should be reduced or closed. It never
executes: it returns :class:`ExitIntent` objects that the engine hands to the
order manager. Keeping the decision separate from the execution is what makes
the exit rules unit-testable without an exchange.

Stops only ever move in the protective direction. A stop that can widen is not
a stop.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.core.enums import ExitReason
from app.core.logging import get_logger
from app.db.base import utcnow
from app.db.models import Position
from app.schemas.trading_settings import TradingSettings
from app.services.fees import ZERO, q_money

logger = get_logger(__name__)


@dataclass(slots=True)
class ExitIntent:
    position_id: int
    symbol: str
    reason: ExitReason
    fraction: Decimal | None  # None => close the whole position
    explanation: str
    reference_price: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "reason": self.reason.value,
            "fraction": str(self.fraction) if self.fraction is not None else None,
            "explanation": self.explanation,
            "reference_price": str(self.reference_price),
        }


class PositionManager:
    def mark_to_market(self, position: Position, price: Decimal) -> None:
        position.last_price = price
        position.last_price_at = utcnow()
        if position.trailing_high_price is None or price > position.trailing_high_price:
            position.trailing_high_price = price

    def update_stops(
        self, position: Position, price: Decimal, settings: TradingSettings, atr: Decimal | None = None
    ) -> list[str]:
        """Ratchet break-even and trailing stops upward. Returns what changed."""
        changes: list[str] = []
        entry = position.avg_entry_price
        if entry <= 0 or price <= 0:
            return changes

        gain_pct = (price - entry) / entry * Decimal("100")
        trailing = settings.trailing_stop

        # -- break-even ------------------------------------------------------
        if (
            trailing.breakeven_enabled
            and not position.breakeven_moved
            and gain_pct >= trailing.breakeven_trigger_pct
        ):
            # Protect actual net profit, not merely a gross price move. Include
            # both sides' fee/slippage estimates in the floor.
            # Preserve historical LEGACY behavior when no explicit net floor
            # is configured. The recommended preset opts into the fuller
            # fee+slippage estimate with a positive floor.
            round_trip_cost = settings.trading_fee_rate * Decimal("2")
            if trailing.profit_floor_pct > 0:
                round_trip_cost += settings.estimated_slippage_rate * Decimal("2")
            candidate = entry * (
                Decimal("1") + round_trip_cost + trailing.profit_floor_pct / Decimal("100")
            )
            if position.stop_price is None or candidate > position.stop_price:
                position.stop_price = candidate
                position.breakeven_moved = True
                changes.append(
                    f"Stop moved to break-even+fees at {candidate:,.4f} after a {gain_pct:.2f}% gain."
                )

        # -- trailing --------------------------------------------------------
        if trailing.enabled and gain_pct >= trailing.activation_pct:
            high = position.trailing_high_price or price
            if trailing.mode == "ATR" and atr and atr > 0:
                candidate = high - atr * trailing.atr_multiplier
                label = f"ATR x{trailing.atr_multiplier}"
            else:
                candidate = high * (Decimal("1") - trailing.trail_pct / Decimal("100"))
                label = f"{trailing.trail_pct}% trail"
            if candidate < price and (position.stop_price is None or candidate > position.stop_price):
                position.stop_price = candidate
                position.trailing_active = True
                changes.append(
                    f"Trailing stop ({label}) raised to {candidate:,.4f} from a high of {high:,.4f}."
                )

        return changes

    def evaluate_exit(
        self, position: Position, price: Decimal, settings: TradingSettings
    ) -> ExitIntent | None:
        """Decide whether this position should be reduced or closed right now.

        Checked in priority order: stop-loss first, because protecting capital
        outranks capturing profit.
        """
        if not position.is_open or position.base_qty <= 0 or price <= 0:
            return None

        entry = position.avg_entry_price
        gain_pct = ((price - entry) / entry * Decimal("100")) if entry > 0 else ZERO

        # 1. Stop-loss / trailing stop
        if position.stop_price is not None and price <= position.stop_price:
            reason = ExitReason.TRAILING_STOP if position.trailing_active else ExitReason.STOP_LOSS
            return ExitIntent(
                position_id=position.id,
                symbol=position.symbol,
                reason=reason,
                fraction=None,
                explanation=(
                    f"Price {price:,.4f} hit the {'trailing ' if position.trailing_active else ''}"
                    f"stop at {position.stop_price:,.4f} (entry {entry:,.4f}, {gain_pct:+.2f}%)."
                ),
                reference_price=price,
            )

        # 2. Full take-profit
        tp = settings.take_profit
        if tp.enabled and position.take_profit_price and price >= position.take_profit_price:
            return ExitIntent(
                position_id=position.id,
                symbol=position.symbol,
                reason=ExitReason.TAKE_PROFIT,
                fraction=None,
                explanation=(
                    f"Price {price:,.4f} reached the take-profit target of "
                    f"{position.take_profit_price:,.4f} ({gain_pct:+.2f}%)."
                ),
                reference_price=price,
            )

        # 3. Partial take-profit — bank some of the move, let the rest run
        if (
            tp.enabled
            and tp.partial_enabled
            and not position.partial_tp_taken
            and gain_pct >= tp.partial_trigger_pct
        ):
            return ExitIntent(
                position_id=position.id,
                symbol=position.symbol,
                reason=ExitReason.PARTIAL_TAKE_PROFIT,
                fraction=tp.partial_close_fraction,
                explanation=(
                    f"Unrealised gain of {gain_pct:.2f}% reached the {tp.partial_trigger_pct}% "
                    f"partial target; taking {tp.partial_close_fraction * 100:.0f}% off the table."
                ),
                reference_price=price,
            )

        return None

    def refresh(
        self,
        session: Session,
        position: Position,
        price: Decimal,
        settings: TradingSettings,
        atr: Decimal | None = None,
    ) -> tuple[list[str], ExitIntent | None]:
        """Mark, ratchet stops, then evaluate an exit. Caller owns the transaction."""
        self.mark_to_market(position, price)
        changes = self.update_stops(position, price, settings, atr)
        if changes:
            logger.info(
                "position.stops_updated",
                extra={"symbol": position.symbol, "position_id": position.id, "changes": changes},
            )
        return changes, self.evaluate_exit(position, price, settings)


def position_summary(position: Position, price: Decimal | None = None) -> dict[str, Any]:
    """Serialisable view used by the API and the dashboard."""
    mark = price if price is not None else position.last_price
    unrealized = position.unrealized_pnl(mark)
    entry = position.avg_entry_price
    initial_cost_basis = q_money((position.initial_base_qty or ZERO) * entry)
    market_value = q_money((position.base_qty or ZERO) * (mark or ZERO))
    remaining_fraction = (
        (position.base_qty / position.initial_base_qty * Decimal("100"))
        if position.initial_base_qty > 0
        else ZERO
    )
    unrealized_pct = (
        (unrealized / (entry * position.base_qty) * Decimal("100"))
        if entry > 0 and position.base_qty > 0
        else ZERO
    )
    return {
        "id": position.id,
        "symbol": position.symbol,
        "mode": position.mode,
        "status": position.status,
        "strategy": position.strategy,
        "base_qty": str(position.base_qty),
        "initial_base_qty": str(position.initial_base_qty),
        "avg_entry_price": str(entry),
        "current_price": str(mark) if mark is not None else None,
        "cost_basis": str(position.cost_basis),
        # Explicit calculation fields keep the UI from having to infer whether
        # cost means the original entry or the capital still deployed.
        "initial_cost_basis": str(initial_cost_basis),
        "remaining_cost_basis": str(position.cost_basis),
        "market_value": str(market_value),
        "gross_exposure": str(market_value),
        "remaining_fraction_pct": str(q_money(remaining_fraction)),
        "price_source": "REFERENCE" if price is not None else ("STORED" if mark is not None else "UNAVAILABLE"),
        "last_price_at": position.last_price_at.isoformat() if position.last_price_at else None,
        "entry_fees": str(position.entry_fees),
        "exit_fees": str(position.exit_fees),
        "realized_pnl": str(position.realized_pnl),
        "unrealized_pnl": str(q_money(unrealized)),
        "unrealized_pct": str(q_money(unrealized_pct)),
        "stop_price": str(position.stop_price) if position.stop_price else None,
        "initial_stop_price": str(position.initial_stop_price) if position.initial_stop_price else None,
        "take_profit_price": str(position.take_profit_price) if position.take_profit_price else None,
        "trailing_active": position.trailing_active,
        "breakeven_moved": position.breakeven_moved,
        "partial_tp_taken": position.partial_tp_taken,
        "entry_signal_id": position.entry_signal_id,
        "opened_at": position.opened_at.isoformat() if position.opened_at else None,
        "closed_at": position.closed_at.isoformat() if position.closed_at else None,
        "exit_reason": position.exit_reason,
        # adaptive risk (additive)
        "exit_policy": position.exit_policy,
        "exit_stage": position.exit_stage,
        "policy_mode": (position.risk_plan or {}).get("policy_mode", "LEGACY"),
        "risk_decision_id": position.risk_decision_id,
        "settings_version": position.settings_version,
    }


position_manager = PositionManager()
