"""Re-validation immediately before an entry order is sent.

A risk approval from a few seconds ago is not permission to trade now. Inside
the per-symbol lock, right before the executor is called, every condition that
could have changed is read again from the database and the live quote:

* trading mode (the executor's mode must match the decision's mode)
* emergency stop, bot state, reconciliation, drawdown pause
* daily loss limit, open-position limits
* no other live (non-terminal) order on the symbol
* decision age, quote freshness, price drift, spread
* the stop is still below the current price
* wallet balance covers the rounded amount's maximum debit (fees.max_buy_debit)
* exchange rules (active, not frozen, minimum order) after rounding
* expected loss at the current price still fits the risk budget

Anything missing or unreadable is a failure. Nothing here can approve a trade
the risk manager rejected; it can only withhold one it approved.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol

from sqlalchemy.orm import Session

from app.core.enums import OrderErrorCode, PolicyMode, TradingMode
from app.exchanges.base import Ticker
from app.schemas.trading_settings import TradingSettings
from app.services import bot_state, equity, market_rules, order_state, pnl
from app.services.fees import max_buy_debit
from app.services.risk_policy.precision import round_buy_quote
from app.services.risk_policy.sizing import loss_model

HUNDRED = Decimal("100")


class QuoteSource(Protocol):
    def get_cached_ticker(self, symbol: str) -> Ticker | None: ...


@dataclass(slots=True)
class PreTradeResult:
    ok: bool
    code: OrderErrorCode | None = None
    message: str = ""
    quote_amount: Decimal | None = None  # the exact (rounded) THB amount to send
    checks: dict[str, Any] = field(default_factory=dict)


def check_entry(
    session: Session,
    *,
    mode: TradingMode,
    executor_mode: TradingMode,
    symbol: str,
    approved_quote: Decimal,
    reference_price: Decimal,
    stop_price: Decimal | None,
    risk_budget: Decimal | None,
    policy_mode: PolicyMode,
    decided_at: datetime,
    ticker: Ticker | None,
    wallet_available: Decimal | None,
    settings: TradingSettings,
    exclude_order_id: int | None = None,
    now: datetime | None = None,
) -> PreTradeResult:
    now = now or datetime.now(UTC)
    gates = settings.entry_gates
    checks: dict[str, Any] = {}

    def fail(code: OrderErrorCode, message: str) -> PreTradeResult:
        return PreTradeResult(ok=False, code=code, message=message, checks=checks)

    # -- environment & state ----------------------------------------------------
    checks["mode_matches"] = executor_mode is mode
    if executor_mode is not mode:
        return fail(OrderErrorCode.STATE_CHANGED,
                    f"Executor mode {executor_mode.value} does not match decision mode {mode.value}.")

    state = bot_state.get_state(session)
    checks["emergency_stop_clear"] = not state.emergency_stop
    if state.emergency_stop:
        return fail(OrderErrorCode.STATE_CHANGED, "Emergency stop was engaged after risk approval.")
    checks["bot_running"] = state.accepts_new_orders
    if not state.accepts_new_orders:
        return fail(OrderErrorCode.STATE_CHANGED, f"Bot is {state.state}; new orders are not accepted.")
    checks["reconciled"] = not state.reconciliation_required
    if state.reconciliation_required:
        return fail(OrderErrorCode.STATE_CHANGED,
                    "Exchange reconciliation is required; no new order until state is verified.")

    view = equity.refresh(session, mode, settings)
    checks["drawdown_ok"] = not view.drawdown.paused
    if view.drawdown.paused:
        return fail(OrderErrorCode.STATE_CHANGED, view.drawdown.reason)

    daily = pnl.daily_state(session, mode)
    loss_hit = daily.daily_loss_limit_hit or daily.realized_net_pnl <= -settings.daily_max_loss_thb
    checks["daily_loss_ok"] = not loss_hit
    if loss_hit:
        return fail(OrderErrorCode.STATE_CHANGED, "The daily loss limit was reached after risk approval.")

    from app.services.order_manager import count_open_positions

    open_count = count_open_positions(session, mode)
    checks["position_slots"] = open_count < settings.max_simultaneous_positions
    if open_count >= settings.max_simultaneous_positions:
        return fail(OrderErrorCode.STATE_CHANGED, "Maximum open positions reached after risk approval.")
    symbol_count = count_open_positions(session, mode, symbol)
    checks["symbol_slots"] = symbol_count < settings.max_positions_per_symbol
    if symbol_count >= settings.max_positions_per_symbol:
        return fail(OrderErrorCode.DUPLICATE, f"{symbol} already has an open position.")

    live = [o for o in order_state.active_orders(session, mode.value, symbol=symbol) if o.id != exclude_order_id]
    checks["no_live_order_on_symbol"] = not live
    if live:
        return fail(
            OrderErrorCode.DUPLICATE,
            f"{symbol} already has a live order ({live[0].status}); no second order until it resolves.",
        )

    # -- freshness & price ---------------------------------------------------------
    decided = decided_at if decided_at.tzinfo else decided_at.replace(tzinfo=UTC)
    age = (now - decided).total_seconds()
    checks["decision_age_seconds"] = round(age, 3)
    if age > gates.max_decision_age_seconds:
        return fail(OrderErrorCode.DECISION_EXPIRED,
                    f"Risk approval is {age:.0f}s old (limit {gates.max_decision_age_seconds}s).")

    if ticker is None:
        return fail(OrderErrorCode.QUOTE_STALE, "No current quote is available; refusing to send blind.")
    fetched = ticker.fetched_at if ticker.fetched_at.tzinfo else ticker.fetched_at.replace(tzinfo=UTC)
    quote_age = (now - fetched).total_seconds()
    checks["quote_age_seconds"] = round(quote_age, 3)
    if quote_age > gates.max_quote_age_seconds:
        return fail(OrderErrorCode.QUOTE_STALE,
                    f"The latest quote is {quote_age:.0f}s old (limit {gates.max_quote_age_seconds}s).")

    checks["market_frozen"] = ticker.is_frozen
    if ticker.is_frozen:
        return fail(OrderErrorCode.STATE_CHANGED, f"{symbol} is frozen on the exchange (live ticker).")

    price = ticker.last
    if price is None or price <= 0 or reference_price <= 0:
        return fail(OrderErrorCode.QUOTE_STALE, "Current price is unavailable.")
    drift = abs(price - reference_price) / reference_price * HUNDRED
    checks["price_drift_pct"] = str(drift.quantize(Decimal("0.0001")))
    if drift > gates.max_price_drift_pct:
        return fail(OrderErrorCode.PRICE_DRIFT,
                    f"Price moved {drift:.2f}% since approval (limit {gates.max_price_drift_pct}%).")

    spread = ticker.spread_pct
    checks["spread_pct"] = str(spread) if spread is not None else None
    if spread is None or spread > settings.max_spread_pct:
        return fail(OrderErrorCode.STATE_CHANGED, "Spread is unknown or now wider than allowed.")

    if stop_price is None or stop_price <= 0 or stop_price >= price:
        return fail(OrderErrorCode.STATE_CHANGED,
                    "The stop is no longer below the current price; the setup is invalid.")

    # -- exchange rules & rounding ---------------------------------------------------
    rules = market_rules.load(session, symbol)
    gate, minimum = market_rules.entry_gate(rules, mode, settings)
    checks["market_rules_ok"] = gate.ok
    if not gate.ok or minimum is None:
        return fail(OrderErrorCode.PRECISION_INVALID, gate.message or "Market rules unavailable.")
    quote = round_buy_quote(approved_quote, rules.quote_scale)
    checks["rounded_quote"] = str(quote)
    if quote <= 0 or quote < minimum:
        return fail(OrderErrorCode.PRECISION_INVALID,
                    f"Rounded amount {quote} THB is below the {minimum} THB minimum order.")

    # -- balance ---------------------------------------------------------------------
    needed = max_buy_debit(quote, settings.trading_fee_rate, mode)
    checks["wallet_needed"] = str(needed)
    checks["wallet_available"] = str(wallet_available) if wallet_available is not None else None
    if wallet_available is None:
        return fail(OrderErrorCode.INSUFFICIENT_BALANCE, "Wallet balance is unknown; refusing to trade.")
    if wallet_available < needed:
        return fail(OrderErrorCode.INSUFFICIENT_BALANCE,
                    f"Wallet has {wallet_available} THB; {needed:.2f} THB is needed including fee.")

    # -- loss at the current price ---------------------------------------------------------
    if risk_budget is not None:
        if policy_mode is not PolicyMode.LEGACY or settings.legacy_fee_inclusive_risk:
            model = loss_model(
                reference=price, stop=stop_price, fee_rate=settings.trading_fee_rate,
                slippage_rate=settings.estimated_slippage_rate,
                stop_slippage_multiplier=settings.stop_slippage_multiplier, spread_pct=spread,
            )
            expected = quote / model.entry_fill * model.loss_per_unit
        else:
            expected = quote * (price - stop_price) / price
        checks["expected_loss_now"] = str(expected.quantize(Decimal("0.01")))
        if expected > risk_budget:
            return fail(OrderErrorCode.PRICE_DRIFT,
                        f"At the current price the trade would risk {expected:.2f} THB, above the "
                        f"{risk_budget} THB budget.")

    return PreTradeResult(ok=True, quote_amount=quote, checks=checks)
