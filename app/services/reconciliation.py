"""Restart reconciliation.

After any restart the database's view of the world is a *claim*, not a fact. In
live mode the exchange is authoritative for balances and open orders, so before
new orders are permitted the two views must be compared.

Until :func:`reconcile` succeeds, ``bot_runtime_state.reconciliation_required``
stays true and the live guard refuses every order. Market data and the API keep
running throughout — what is withheld is the authority to open new risk.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings as env
from app.core.enums import OrderSide, OrderStatus, TradingMode
from app.core.logging import get_logger
from app.db.session import run_db
from app.exchanges.bitkub import symbols as sym
from app.services import bot_state
from app.services.execution.base import OrderExecutionService
from app.services.execution.bitkub_live import BitkubOrderExecutionService
from app.services.fees import ZERO

logger = get_logger(__name__)


async def reconcile(
    executor: OrderExecutionService, mode: TradingMode, *, actor: str = "system:reconciliation"
) -> dict[str, Any]:
    """Compare persisted state against reality and record the outcome."""
    started = datetime.now(UTC)
    report: dict[str, Any] = {
        "mode": mode.value,
        "started_at": started.isoformat(),
        "checks": {},
        "discrepancies": [],
        "actions": [],
    }

    non_terminal = await run_db(_load_non_terminal_orders)
    report["checks"]["non_terminal_orders"] = len(non_terminal)

    open_positions = await run_db(lambda s: _load_open_positions(s, mode))
    report["checks"]["open_positions"] = len(open_positions)
    report["checks"]["open_position_symbols"] = [p["symbol"] for p in open_positions]

    if mode is TradingMode.PAPER:
        # Paper orders settle synchronously, so anything left non-terminal is a
        # crash artefact rather than a real exchange state.
        for order in non_terminal:
            report["discrepancies"].append(
                {
                    "type": "stale_paper_order",
                    "order_id": order["id"],
                    "symbol": order["symbol"],
                    "status": order["status"],
                }
            )
        if non_terminal:
            await run_db(lambda s: _fail_stale_orders(s, [o["id"] for o in non_terminal]))
            report["actions"].append(
                f"Marked {len(non_terminal)} interrupted paper order(s) as failed."
            )
        report["checks"]["wallet_balance_known"] = True
        balance = await executor.available_quote_balance("THB")
        report["checks"]["quote_balance"] = str(balance) if balance is not None else None
        report["ok"] = True
    else:
        report.update(await _reconcile_live(executor, non_terminal, open_positions, report))

    report["finished_at"] = datetime.now(UTC).isoformat()

    if report.get("ok"):
        await run_db(lambda s: bot_state.mark_reconciled(s, report, actor=actor))
        logger.info(
            "reconciliation.completed",
            extra={"mode": mode.value, "discrepancies": len(report["discrepancies"])},
        )
    else:
        logger.error(
            "reconciliation.incomplete",
            extra={"mode": mode.value, "reason": report.get("blocked_reason")},
        )
    return report


async def _reconcile_live(
    executor: OrderExecutionService,
    non_terminal: list[dict[str, Any]],
    open_positions: list[dict[str, Any]],
    report: dict[str, Any],
) -> dict[str, Any]:
    """Live reconciliation. Any unverifiable fact leaves the bot locked down."""
    out: dict[str, Any] = {}

    balance = await executor.available_quote_balance("THB")
    if balance is None:
        out["ok"] = False
        out["blocked_reason"] = (
            "The exchange wallet balance could not be read. An unknown balance blocks "
            "live trading until it can be verified."
        )
        report["checks"]["wallet_balance_known"] = False
        return out
    report["checks"]["wallet_balance_known"] = True
    report["checks"]["quote_balance"] = str(balance)

    # Re-read every order the database thinks is still live.
    for order in non_terminal:
        if not order["exchange_order_id"]:
            report["discrepancies"].append(
                {
                    "type": "order_without_exchange_id",
                    "order_id": order["id"],
                    "symbol": order["symbol"],
                    "note": "Submitted but no exchange id was recorded; may or may not exist.",
                }
            )
            continue
        try:
            state = await executor.fetch_order(
                order["symbol"], order["exchange_order_id"], OrderSide(order["side"])
            )
        except Exception as exc:  # noqa: BLE001
            out["ok"] = False
            out["blocked_reason"] = (
                f"Order {order['exchange_order_id']} on {order['symbol']} could not be read "
                f"from the exchange ({type(exc).__name__}); refusing to resume blind."
            )
            return out
        if state.status != OrderStatus(order["status"]):
            report["discrepancies"].append(
                {
                    "type": "order_status_mismatch",
                    "order_id": order["id"],
                    "symbol": order["symbol"],
                    "database_status": order["status"],
                    "exchange_status": state.status.value,
                    "exchange_filled_base": str(state.filled_base_qty),
                }
            )
            await run_db(lambda s, o=order, st=state: _sync_order(s, o["id"], st))
            report["actions"].append(
                f"Synced order {order['id']} ({order['symbol']}) to exchange status "
                f"{state.status.value}."
            )

    # Compare held base quantities against the exchange wallet.
    if isinstance(executor, BitkubOrderExecutionService):
        for position in open_positions:
            base_asset, _ = sym.split(position["symbol"])
            held = await executor.available_base_balance(base_asset)
            if held is None:
                out["ok"] = False
                out["blocked_reason"] = (
                    f"The {base_asset} balance could not be read; position quantities cannot "
                    "be verified."
                )
                return out
            recorded = Decimal(position["base_qty"])
            # A tolerance is required: other activity in the same account, dust
            # and rounding all legitimately cause small differences.
            if held + Decimal("0.00000001") < recorded:
                report["discrepancies"].append(
                    {
                        "type": "position_quantity_shortfall",
                        "symbol": position["symbol"],
                        "database_base_qty": str(recorded),
                        "exchange_available": str(held),
                        "note": (
                            "The wallet holds less than the recorded position. Selling the "
                            "recorded quantity would fail. Investigate before resuming."
                        ),
                    }
                )

    shortfalls = [d for d in report["discrepancies"] if d["type"] == "position_quantity_shortfall"]
    if shortfalls:
        out["ok"] = False
        out["blocked_reason"] = (
            f"{len(shortfalls)} position(s) hold less on the exchange than the database records. "
            "Resolve manually before resuming live trading."
        )
        return out

    out["ok"] = True
    return out


# --- database helpers ---------------------------------------------------------


def _load_non_terminal_orders(session: Session) -> list[dict[str, Any]]:
    from app.db.models import Order

    terminal = {s.value for s in OrderStatus if s.is_terminal}
    rows = session.execute(select(Order).where(Order.status.notin_(list(terminal)))).scalars().all()
    return [
        {
            "id": o.id,
            "symbol": o.symbol,
            "side": o.side,
            "status": o.status,
            "exchange_order_id": o.exchange_order_id,
            "mode": o.mode,
        }
        for o in rows
    ]


def _load_open_positions(session: Session, mode: TradingMode) -> list[dict[str, Any]]:
    from app.db.models import Position

    rows = session.execute(
        select(Position).where(
            Position.mode == mode.value,
            Position.status.in_(["OPEN", "PARTIALLY_CLOSED"]),
        )
    ).scalars().all()
    return [
        {"id": p.id, "symbol": p.symbol, "base_qty": str(p.base_qty), "status": p.status}
        for p in rows
    ]


def _fail_stale_orders(session: Session, order_ids: list[int]) -> None:
    from app.db.base import utcnow
    from app.db.models import Order

    for order_id in order_ids:
        order = session.get(Order, order_id)
        if order is None:
            continue
        order.status = OrderStatus.FAILED.value
        order.error = "Interrupted by a restart before completion; marked failed on reconciliation."
        order.closed_at = utcnow()


def _sync_order(session: Session, order_id: int, state: Any) -> None:
    from app.db.base import utcnow
    from app.db.models import Order

    order = session.get(Order, order_id)
    if order is None:
        return
    order.status = state.status.value
    order.filled_base_qty = state.filled_base_qty or ZERO
    order.filled_quote_amount = state.filled_quote_amount or ZERO
    order.avg_fill_price = state.avg_fill_price
    order.fee_paid = state.fee or ZERO
    if state.status.is_terminal:
        order.closed_at = utcnow()


def requires_credentials_for_live() -> bool:
    return env.trading_mode is TradingMode.LIVE and not env.has_exchange_credentials
