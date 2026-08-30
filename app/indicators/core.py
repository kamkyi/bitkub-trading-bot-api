"""Deterministic technical indicators.

Every function is pure: same input series in, same values out, no I/O and no
hidden state. That property is what allows the backtester and the live scanner
to share one implementation — a strategy cannot behave differently in a
backtest than it does with real money if there is only one code path.

Conventions:

* Input is a ``pandas.Series`` of floats indexed by candle open time.
* Output is a Series of the same length and index; warm-up positions are ``NaN``
  rather than silently forward-filled, so callers must check for readiness.
* Wilder's smoothing (RSI, ATR) uses ``ewm(alpha=1/period, adjust=False)``,
  which matches the classic definition used by charting platforms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "atr",
    "breakout_state",
    "ema",
    "macd",
    "momentum_pct",
    "recent_high",
    "recent_low",
    "rsi",
    "sma",
    "support_resistance",
    "true_range",
    "volatility_pct",
    "volume_ma",
    "volume_ratio",
]


def _as_float_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("float64")


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average."""
    if period <= 0:
        raise ValueError("period must be positive")
    return _as_float_series(series).rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average, seeded so the first value appears at index
    ``period - 1`` (matching the common charting behaviour rather than emitting
    a value from the very first bar)."""
    if period <= 0:
        raise ValueError("period must be positive")
    values = _as_float_series(series)
    result = values.ewm(span=period, adjust=False, min_periods=period).mean()
    return result


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing.

    Returns 100 for an unbroken up-run (zero average loss), which is the
    conventional limit rather than a division-by-zero NaN.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    values = _as_float_series(series)
    delta = values.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out = 100.0 - (100.0 / (1.0 + rs))
    # Zero average loss => RSI 100; zero average gain and zero loss => 50 (flat).
    out = out.where(avg_loss != 0.0, 100.0)
    out = out.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    out[avg_gain.isna() | avg_loss.isna()] = np.nan
    return out


def macd(
    series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return ``(macd_line, signal_line, histogram)``."""
    if not (0 < fast < slow):
        raise ValueError("fast period must be positive and smaller than slow period")
    values = _as_float_series(series)
    fast_ema = values.ewm(span=fast, adjust=False, min_periods=fast).mean()
    slow_ema = values.ewm(span=slow, adjust=False, min_periods=slow).mean()
    line = fast_ema - slow_ema
    signal_line = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return line, signal_line, line - signal_line


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """max(H-L, |H-Cprev|, |L-Cprev|). First bar falls back to H-L."""
    h, low_s, c = _as_float_series(high), _as_float_series(low), _as_float_series(close)
    prev_close = c.shift(1)
    ranges = pd.concat(
        [(h - low_s), (h - prev_close).abs(), (low_s - prev_close).abs()], axis=1
    )
    tr = ranges.max(axis=1)
    tr.iloc[0] = (h.iloc[0] - low_s.iloc[0]) if len(h) else np.nan
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range with Wilder's smoothing. The volatility unit used for
    ATR stops and ATR-scaled position sizing."""
    if period <= 0:
        raise ValueError("period must be positive")
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def volume_ma(volume: pd.Series, period: int = 20) -> pd.Series:
    return sma(volume, period)


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Current volume divided by its moving average. >1 means expansion."""
    avg = volume_ma(volume, period)
    values = _as_float_series(volume)
    return values / avg.replace(0.0, np.nan)


def momentum_pct(series: pd.Series, period: int = 10) -> pd.Series:
    """Percentage change over ``period`` bars."""
    values = _as_float_series(series)
    past = values.shift(period)
    return (values - past) / past.replace(0.0, np.nan) * 100.0


def recent_high(high: pd.Series, period: int = 20) -> pd.Series:
    return _as_float_series(high).rolling(window=period, min_periods=1).max()


def recent_low(low: pd.Series, period: int = 20) -> pd.Series:
    return _as_float_series(low).rolling(window=period, min_periods=1).min()


def volatility_pct(close: pd.Series, period: int = 20) -> pd.Series:
    """Annualisation-free volatility: rolling stdev of returns, in percent."""
    values = _as_float_series(close)
    returns = values.pct_change()
    return returns.rolling(window=period, min_periods=period).std() * 100.0


def support_resistance(
    high: pd.Series, low: pd.Series, lookback: int = 50
) -> tuple[float | None, float | None]:
    """Nearest swing support and resistance from the last ``lookback`` bars.

    Deliberately simple (rolling extremes of the window, excluding the current
    bar) — a readable approximation beats an opaque pivot algorithm nobody can
    verify when it is deciding where a stop goes.
    """
    h, low_s = _as_float_series(high), _as_float_series(low)
    if len(h) < 3:
        return None, None
    window_high = h.iloc[-lookback:-1]
    window_low = low_s.iloc[-lookback:-1]
    if window_high.empty or window_low.empty:
        return None, None
    resistance = float(window_high.max())
    support = float(window_low.min())
    if np.isnan(resistance) or np.isnan(support):
        return None, None
    return support, resistance


def breakout_state(
    close: pd.Series, high: pd.Series, low: pd.Series, period: int = 20
) -> dict[str, bool | float | None]:
    """Classify the latest bar against the prior ``period``-bar range.

    Returns a small dict rather than a bare bool so the strategy can put a
    human-readable reason on the signal instead of an unexplained verdict.
    """
    c, h, low_s = _as_float_series(close), _as_float_series(high), _as_float_series(low)
    if len(c) < period + 1:
        return {"breakout_up": False, "breakout_down": False, "range_high": None, "range_low": None, "position_in_range": None}

    prior_high = float(h.iloc[-(period + 1) : -1].max())
    prior_low = float(low_s.iloc[-(period + 1) : -1].min())
    last = float(c.iloc[-1])
    span = prior_high - prior_low
    position = ((last - prior_low) / span) if span > 0 else None
    return {
        "breakout_up": bool(last > prior_high),
        "breakout_down": bool(last < prior_low),
        "range_high": prior_high,
        "range_low": prior_low,
        "position_in_range": position,
    }
