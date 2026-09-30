"""Exchange precision helpers. Every rounding is toward the safe side.

* Buy amounts (THB) and sell quantities round DOWN — an order can never grow
  (or risk more) because of rounding.
* A buy limit price rounds DOWN to the tick, a sell limit price rounds UP:
  both mean "no worse than the price we evaluated".
"""

from __future__ import annotations

from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

# Bitkub quotes THB to two decimals.
THB_STEP = Decimal("0.01")


def floor_to_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        raise ValueError("step must be positive")
    units = (value / step).to_integral_value(rounding=ROUND_FLOOR)
    return (units * step).quantize(step)


def ceil_to_step(value: Decimal, step: Decimal) -> Decimal:
    if step <= 0:
        raise ValueError("step must be positive")
    units = (value / step).to_integral_value(rounding=ROUND_CEILING)
    return (units * step).quantize(step)


def floor_thb(value: Decimal) -> Decimal:
    return floor_to_step(value, THB_STEP)


def is_multiple(value: Decimal, step: Decimal) -> bool:
    return step > 0 and (value / step) == (value / step).to_integral_value()


def scale_step(scale: int) -> Decimal:
    return Decimal(1).scaleb(-scale)


def round_buy_quote(quote_amount: Decimal, quote_scale: int | None) -> Decimal:
    """THB to spend, floored to the market's quote decimals (default 2)."""
    return floor_to_step(quote_amount, scale_step(quote_scale if quote_scale is not None else 2))


def round_sell_qty(base_qty: Decimal, base_scale: int | None, default_scale: int = 8) -> Decimal:
    """Base quantity to sell, floored to the market's base decimals.

    Flooring can only leave a dust remainder; it can never try to sell more
    than is held.
    """
    return floor_to_step(base_qty, scale_step(base_scale if base_scale is not None else default_scale))
