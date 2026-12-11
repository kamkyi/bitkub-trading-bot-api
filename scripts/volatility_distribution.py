"""Read-only calibration: distribution of 15m volatility measures per symbol.

Used to set (and periodically re-check) the AUTO volatility-regime thresholds
from real market data rather than guesses. Reads a CSV export; never touches
the database or the exchange.

    psql ... -c "\\copy (SELECT symbol, open_time, open, high, low, close, volume
                 FROM candles WHERE timeframe='15m' ORDER BY symbol, open_time)
                 TO STDOUT WITH CSV HEADER" > candles_15m.csv
    python scripts/volatility_distribution.py candles_15m.csv
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from app.indicators import core

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90, 0.97)


def measures(frame: pd.DataFrame) -> pd.DataFrame:
    atr = core.atr(frame["high"], frame["low"], frame["close"], 14)
    atr_pct = atr / frame["close"] * 100
    # Rank of the current ATR inside its trailing 100 bars (0-100).
    pctile = atr.rolling(100, min_periods=50).apply(
        lambda w: (w[:-1] < w[-1]).mean() * 100 if len(w) > 1 else np.nan, raw=True
    )
    # Current ATR relative to its own trailing 100-bar median (spike measure).
    atr_ratio = atr / atr.rolling(100, min_periods=50).median()
    rng = (frame["high"] - frame["low"]).replace(0, np.nan)
    body = (frame["close"] - frame["open"]).abs()
    wick_ratio = ((rng - body) / rng).rolling(20, min_periods=20).mean()
    return pd.DataFrame(
        {"atr_pct": atr_pct, "atr_pctile": pctile, "atr_ratio": atr_ratio, "wick_ratio": wick_ratio}
    ).dropna()


def main(path: str) -> None:
    data = pd.read_csv(path, parse_dates=["open_time"])
    pooled = []
    print(f"{'symbol':<11}{'bars':>6}  atr% p10/p25/p50/p75/p90/p97")
    for symbol, frame in data.groupby("symbol"):
        frame = frame.sort_values("open_time").reset_index(drop=True)
        if len(frame) < 120:
            continue
        m = measures(frame)
        pooled.append(m.assign(symbol=symbol))
        qs = " / ".join(f"{m['atr_pct'].quantile(q):.3f}" for q in QUANTILES)
        print(f"{symbol:<11}{len(frame):>6}  {qs}")

    allm = pd.concat(pooled)
    print("\nPOOLED (all symbols)")
    for column in ("atr_pct", "atr_pctile", "atr_ratio", "wick_ratio"):
        qs = " / ".join(f"{allm[column].quantile(q):.3f}" for q in QUANTILES)
        print(f"  {column:<11} p10/p25/p50/p75/p90/p97: {qs}")


if __name__ == "__main__":
    main(sys.argv[1])
