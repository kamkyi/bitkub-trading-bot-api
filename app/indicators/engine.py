"""Indicator engine: turns a candle DataFrame into a single feature snapshot.

Shared verbatim by the live scanner and the backtester. The snapshot is a flat,
JSON-serialisable structure so it can be persisted alongside a signal — which
means a decision made months ago can still be explained from the database.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pandas as pd

from app.core.enums import Timeframe
from app.exchanges.base import OHLCV
from app.indicators import core

CANDLE_COLUMNS = ["open_time", "open", "high", "low", "close", "volume"]

# Longest warm-up requirement across the indicators below (EMA200).
MIN_CANDLES_FOR_FULL_SNAPSHOT = 200
MIN_CANDLES_FOR_ANY_SNAPSHOT = 30


def _f(value: Any) -> float | None:
    """Convert to a plain float, mapping NaN/inf to None so JSON stays valid."""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def candles_to_frame(candles: list[OHLCV]) -> pd.DataFrame:
    """Build a clean, time-sorted, duplicate-free frame from exchange candles."""
    if not candles:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    rows = [
        {
            "open_time": c.open_time,
            "open": float(c.open),
            "high": float(c.high),
            "low": float(c.low),
            "close": float(c.close),
            "volume": float(c.volume),
        }
        for c in candles
    ]
    frame = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
    frame = frame.drop_duplicates(subset="open_time", keep="last").sort_values("open_time")
    return frame.reset_index(drop=True)


@dataclass(slots=True)
class IndicatorSnapshot:
    """Latest indicator values for one symbol on one timeframe."""

    timeframe: str
    candle_count: int
    last_close: float | None = None
    last_open_time: str | None = None
    age_seconds: int | None = None
    complete: bool = False

    ema20: float | None = None
    ema50: float | None = None
    ema200: float | None = None
    rsi14: float | None = None
    macd_line: float | None = None
    macd_signal: float | None = None
    macd_hist: float | None = None
    macd_hist_prev: float | None = None
    atr14: float | None = None
    atr_pct: float | None = None
    volume: float | None = None
    volume_ma20: float | None = None
    volume_ratio: float | None = None
    momentum_pct_10: float | None = None
    momentum_pct_3: float | None = None
    recent_high_20: float | None = None
    recent_low_20: float | None = None
    support: float | None = None
    resistance: float | None = None
    volatility_pct_20: float | None = None
    breakout: dict[str, Any] = field(default_factory=dict)
    # Adaptive-policy inputs (additive): current ATR relative to its own
    # trailing 100-bar median (spike/contraction), and the mean share of each
    # bar's range that is wick rather than body over 20 bars (noise).
    atr_ratio_100: float | None = None
    wick_ratio_20: float | None = None

    # -- derived, expressed as explicit booleans the strategy can cite --------
    @property
    def ema_stack_bullish(self) -> bool:
        return self.ema20 is not None and self.ema50 is not None and self.ema20 > self.ema50

    @property
    def price_above_ema20(self) -> bool:
        return self.last_close is not None and self.ema20 is not None and self.last_close > self.ema20

    @property
    def price_above_ema200(self) -> bool:
        return self.last_close is not None and self.ema200 is not None and self.last_close > self.ema200

    @property
    def macd_bullish(self) -> bool:
        return (
            self.macd_line is not None
            and self.macd_signal is not None
            and self.macd_line > self.macd_signal
        )

    @property
    def macd_hist_rising(self) -> bool:
        return (
            self.macd_hist is not None
            and self.macd_hist_prev is not None
            and self.macd_hist > self.macd_hist_prev
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(
            {
                "ema_stack_bullish": self.ema_stack_bullish,
                "price_above_ema20": self.price_above_ema20,
                "price_above_ema200": self.price_above_ema200,
                "macd_bullish": self.macd_bullish,
                "macd_hist_rising": self.macd_hist_rising,
            }
        )
        return data


class IndicatorEngine:
    """Stateless. Instantiated once and reused; holds no per-symbol memory."""

    def compute(
        self,
        frame: pd.DataFrame,
        timeframe: Timeframe,
        *,
        now: datetime | None = None,
    ) -> IndicatorSnapshot:
        count = len(frame)
        snapshot = IndicatorSnapshot(timeframe=timeframe.value, candle_count=count)
        if count == 0:
            return snapshot

        close, high, low, volume = frame["close"], frame["high"], frame["low"], frame["volume"]
        last_time = frame["open_time"].iloc[-1]
        if isinstance(last_time, pd.Timestamp):
            last_dt = last_time.to_pydatetime()
        elif isinstance(last_time, datetime):
            last_dt = last_time
        else:
            last_dt = None
        if last_dt is not None:
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=UTC)
            snapshot.last_open_time = last_dt.isoformat()
            reference = now or datetime.now(UTC)
            # Age is measured from when the bar *closes*, not when it opened.
            snapshot.age_seconds = max(
                0, int((reference - last_dt).total_seconds()) - timeframe.seconds
            )

        snapshot.last_close = _f(close.iloc[-1])
        snapshot.volume = _f(volume.iloc[-1])

        if count < MIN_CANDLES_FOR_ANY_SNAPSHOT:
            return snapshot

        snapshot.ema20 = _f(core.ema(close, 20).iloc[-1])
        snapshot.ema50 = _f(core.ema(close, 50).iloc[-1])
        snapshot.ema200 = _f(core.ema(close, 200).iloc[-1])
        snapshot.rsi14 = _f(core.rsi(close, 14).iloc[-1])

        macd_line, macd_signal, macd_hist = core.macd(close)
        snapshot.macd_line = _f(macd_line.iloc[-1])
        snapshot.macd_signal = _f(macd_signal.iloc[-1])
        snapshot.macd_hist = _f(macd_hist.iloc[-1])
        snapshot.macd_hist_prev = _f(macd_hist.iloc[-2]) if len(macd_hist) > 1 else None

        atr_series = core.atr(high, low, close, 14)
        snapshot.atr14 = _f(atr_series.iloc[-1])
        if snapshot.atr14 is not None and snapshot.last_close:
            snapshot.atr_pct = snapshot.atr14 / snapshot.last_close * 100.0
        atr_median = atr_series.rolling(100, min_periods=50).median().iloc[-1]
        if snapshot.atr14 is not None and _f(atr_median):
            snapshot.atr_ratio_100 = snapshot.atr14 / float(atr_median)
        bar_range = (high - low).astype(float)
        body = (close - frame["open"]).abs().astype(float)
        wick = ((bar_range - body) / bar_range.where(bar_range > 0)).rolling(20, min_periods=20).mean()
        snapshot.wick_ratio_20 = _f(wick.iloc[-1])

        snapshot.volume_ma20 = _f(core.volume_ma(volume, 20).iloc[-1])
        snapshot.volume_ratio = _f(core.volume_ratio(volume, 20).iloc[-1])
        snapshot.momentum_pct_10 = _f(core.momentum_pct(close, 10).iloc[-1])
        snapshot.momentum_pct_3 = _f(core.momentum_pct(close, 3).iloc[-1])
        snapshot.recent_high_20 = _f(core.recent_high(high, 20).iloc[-1])
        snapshot.recent_low_20 = _f(core.recent_low(low, 20).iloc[-1])
        snapshot.volatility_pct_20 = _f(core.volatility_pct(close, 20).iloc[-1])

        support, resistance = core.support_resistance(high, low, lookback=50)
        snapshot.support, snapshot.resistance = support, resistance
        snapshot.breakout = {k: (_f(v) if isinstance(v, float) else v) for k, v in core.breakout_state(close, high, low, 20).items()}

        snapshot.complete = count >= MIN_CANDLES_FOR_FULL_SNAPSHOT and snapshot.ema200 is not None
        return snapshot

    def compute_from_candles(
        self, candles: list[OHLCV], timeframe: Timeframe, *, now: datetime | None = None
    ) -> IndicatorSnapshot:
        return self.compute(candles_to_frame(candles), timeframe, now=now)


def decimal_or_none(value: float | None) -> Decimal | None:
    if value is None:
        return None
    return Decimal(str(round(value, 12)))


indicator_engine = IndicatorEngine()
