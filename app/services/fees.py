"""Fee, slippage and NET profit-and-loss arithmetic.

Every performance figure this system reports is NET. Gross P&L on a small,
frequently traded account is close to meaningless: at a 0.25% taker fee, a round
trip costs 0.5% before any slippage, so a "+0.4% winner" is a loss.

All arithmetic is ``Decimal``. Floats are used for indicators, never for money.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

from app.core.enums import OrderSide, TradingMode

THB = Decimal("0.01")
ZERO = Decimal("0")


def q_money(value: Decimal) -> Decimal:
    """Round to satang for display and storage of quote amounts."""
    return value.quantize(THB, rounding=ROUND_HALF_UP)


def q_down(value: Decimal, places: str = "0.00000001") -> Decimal:
    """Round base quantities DOWN — never claim to hold more crypto than we do."""
    return value.quantize(Decimal(places), rounding=ROUND_DOWN)


@dataclass(frozen=True, slots=True)
class FeeModel:
    """Fee and slippage assumptions in force for a decision.

    Both rates come from runtime settings, not from a hard-coded constant: the
    Bitkub fee tier can change and the operator may measure different slippage.
    """

    fee_rate: Decimal = Decimal("0.0025")
    slippage_rate: Decimal = Decimal("0.001")

    def __post_init__(self) -> None:
        if self.fee_rate < 0 or self.fee_rate > Decimal("0.05"):
            raise ValueError("fee_rate must be between 0 and 0.05")
        if self.slippage_rate < 0 or self.slippage_rate > Decimal("0.05"):
            raise ValueError("slippage_rate must be between 0 and 0.05")

    # -- fees ----------------------------------------------------------------

    def fee_on(self, quote_amount: Decimal) -> Decimal:
        """Fee charged on a quote-currency notional."""
        return q_money(quote_amount * self.fee_rate)

    def entry_fee(self, quote_amount: Decimal) -> Decimal:
        return self.fee_on(quote_amount)

    def exit_fee(self, proceeds: Decimal) -> Decimal:
        return self.fee_on(proceeds)

    # -- slippage ------------------------------------------------------------

    def expected_fill_price(self, reference_price: Decimal, side: OrderSide) -> Decimal:
        """Reference price adjusted for expected adverse slippage.

        Buys fill above the reference, sells fill below it. Assuming otherwise
        is how a backtest reports profits a live account never sees.
        """
        factor = (
            Decimal("1") + self.slippage_rate if side is OrderSide.BUY else Decimal("1") - self.slippage_rate
        )
        return reference_price * factor

    def slippage_cost(self, reference_price: Decimal, fill_price: Decimal, base_qty: Decimal) -> Decimal:
        """Absolute cost of the difference between reference and actual fill."""
        return q_money(abs(fill_price - reference_price) * base_qty)

    # -- round-trip economics ------------------------------------------------

    @property
    def round_trip_cost_rate(self) -> Decimal:
        """Total drag on a full round trip: two fees plus two slippage legs."""
        return self.fee_rate * 2 + self.slippage_rate * 2

    def breakeven_move_pct(self) -> Decimal:
        """Percentage price move required just to break even."""
        return self.round_trip_cost_rate * Decimal("100")

    def net_proceeds(self, base_qty: Decimal, exit_price: Decimal) -> tuple[Decimal, Decimal]:
        """Return ``(gross_proceeds, exit_fee)`` for selling ``base_qty``."""
        gross = base_qty * exit_price
        return q_money(gross), self.exit_fee(gross)

    def base_qty_for_quote(self, quote_amount: Decimal, fill_price: Decimal) -> Decimal:
        """Crypto received for a quote spend, after the entry fee is deducted.

        Bitkub charges the fee on the quote side of a bid, so the crypto actually
        received is bought with (amount - fee).
        """
        if fill_price <= 0:
            raise ValueError("fill_price must be positive")
        net_spend = quote_amount - self.entry_fee(quote_amount)
        return q_down(net_spend / fill_price)

    def split_buy_budget(self, quote_amount: Decimal) -> tuple[Decimal, Decimal]:
        """Return ``(entry_fee, spendable)`` for a fee-inside buy budget.

        ``entry_fee + spendable == quote_amount`` exactly, so a buy sized this
        way can never debit more than ``quote_amount``.
        """
        fee = self.entry_fee(quote_amount)
        return fee, quote_amount - fee


# -- buy commitment -----------------------------------------------------------
#
# The single authority for "how much quote cash can a buy of ``quote_amount``
# take from the wallet". PAPER execution, the pre-trade wallet check and entry
# sizing all use it, so they cannot disagree.
#
# PAPER takes the fee from inside the budget (see ``split_buy_budget``): a
# 5,000 THB commitment debits at most 5,000 THB. LIVE keeps the conservative
# fee-on-top assumption until it is verified against real Bitkub fills.


def buy_fee_inside_budget(mode: TradingMode) -> bool:
    return mode is TradingMode.PAPER


def max_buy_debit(quote_amount: Decimal, fee_rate: Decimal, mode: TradingMode) -> Decimal:
    """The most quote cash a buy of ``quote_amount`` may debit in ``mode``."""
    if buy_fee_inside_budget(mode):
        return quote_amount
    return quote_amount * (Decimal("1") + fee_rate)


def max_buy_commitment(wallet_available: Decimal, fee_rate: Decimal, mode: TradingMode) -> Decimal:
    """The largest buy commitment ``wallet_available`` can cover in ``mode``
    (the inverse of :func:`max_buy_debit`)."""
    if buy_fee_inside_budget(mode):
        return wallet_available
    return wallet_available / (Decimal("1") + fee_rate)


@dataclass(frozen=True, slots=True)
class TradePnL:
    gross_pnl: Decimal
    entry_fee: Decimal
    exit_fee: Decimal
    slippage_cost: Decimal
    net_pnl: Decimal
    return_pct: Decimal | None

    def as_dict(self) -> dict[str, str]:
        return {
            "gross_pnl": str(self.gross_pnl),
            "entry_fee": str(self.entry_fee),
            "exit_fee": str(self.exit_fee),
            "slippage_cost": str(self.slippage_cost),
            "net_pnl": str(self.net_pnl),
            "return_pct": str(self.return_pct) if self.return_pct is not None else None,
        }


def compute_trade_pnl(
    *,
    base_qty: Decimal,
    entry_price: Decimal,
    exit_price: Decimal,
    entry_fee: Decimal,
    exit_fee: Decimal,
    slippage_cost: Decimal = ZERO,
) -> TradePnL:
    """NET P&L for one closed round trip.

    ``slippage_cost`` is reported separately for analytics but is NOT subtracted
    again: it is already embedded in the actual entry and exit prices.
    """
    gross = q_money((exit_price - entry_price) * base_qty)
    net = q_money(gross - entry_fee - exit_fee)
    cost_basis = entry_price * base_qty
    return_pct = (
        q_money(net / cost_basis * Decimal("100")) if cost_basis > 0 else None
    )
    return TradePnL(
        gross_pnl=gross,
        entry_fee=entry_fee,
        exit_fee=exit_fee,
        slippage_cost=slippage_cost,
        net_pnl=net,
        return_pct=return_pct,
    )


def infrastructure_cost_for_period(monthly_cost: Decimal, days: int) -> Decimal:
    """Pro-rate a monthly server cost across a reporting window.

    A whole month's cost must not be charged against a single trading day — that
    would make every low-activity day look catastrophic and distort the operator's
    view of whether the strategy is actually working.
    """
    if days <= 0:
        return ZERO
    daily = monthly_cost / Decimal("30.44")  # mean days per Gregorian month
    return q_money(daily * Decimal(days))
