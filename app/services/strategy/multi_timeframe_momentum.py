"""The initial deterministic strategy.

Three timeframes must agree before anything scores as a candidate:

* **1h**  — is the trend up at all?          (35 points)
* **15m** — is momentum confirming?          (30 points)
* **5m**  — is *now* a sensible entry?       (25 points)
* context — spread, liquidity, BTC regime    (10 points)

No single indicator can produce a trade. Every point awarded carries a
human-readable reason, and every concern carries a named risk, so the dashboard
can explain a decision instead of asserting one.

A score of 80+ is a *candidate*. It is not permission to buy: the risk manager
independently authorises or rejects, and may reduce the size.
"""

from __future__ import annotations

from decimal import Decimal

from app.core.enums import SignalDecision, StopLossMode, Timeframe
from app.indicators.engine import IndicatorSnapshot
from app.services.strategy.base import MarketContext, Strategy, StrategySignal

# Points available per block. They sum to 100.
TREND_MAX = 35
CONFIRM_MAX = 30
TIMING_MAX = 25
CONTEXT_MAX = 10

# RSI bands for the 15m confirmation block.
RSI_HEALTHY = (50.0, 68.0)
RSI_ACCEPTABLE = (45.0, 72.0)
RSI_OVERBOUGHT = 75.0

VOLUME_STRONG = 1.3
VOLUME_OK = 1.0
ATR_ELEVATED_PCT = 3.0


class MultiTimeframeMomentumStrategy(Strategy):
    name = "multi_timeframe_momentum"
    display_name = "Multi-Timeframe Momentum"
    description = (
        "Requires an established 1h uptrend, 15m momentum confirmation and a 5m "
        "entry trigger on expanding volume. Scores 0-100 with an explicit reason "
        "for every point awarded."
    )
    required_timeframes = (Timeframe.H1, Timeframe.M15, Timeframe.M5)

    def evaluate(self, context: MarketContext) -> StrategySignal:
        reasons: list[str] = []
        risks: list[str] = []
        components: dict[str, object] = {}

        h1 = context.snapshot(Timeframe.H1)
        m15 = context.snapshot(Timeframe.M15)
        m5 = context.snapshot(Timeframe.M5)

        signal = StrategySignal(
            symbol=context.symbol,
            strategy=self.name,
            score=0,
            decision=SignalDecision.WAIT,
            price=context.last_price,
            spread_pct=context.spread_pct,
            data_age_seconds=context.data_age_seconds,
        )

        # ---- preconditions: missing data is a WAIT, never a guess -----------
        missing = [tf.value for tf in self.required_timeframes if context.snapshot(tf) is None]
        if missing:
            risks.append(f"Insufficient candle history for timeframes: {', '.join(missing)}.")
            signal.risks = risks
            signal.components = {"blocked": "missing_timeframes", "missing": missing}
            return signal

        assert h1 is not None and m15 is not None and m5 is not None

        if not context.data_fresh:
            risks.append(
                f"Market data is stale ({context.data_age_seconds}s old); scoring suppressed."
            )
            signal.risks = risks
            signal.components = {"blocked": "stale_data"}
            return signal

        # ---- 1h trend (35) ---------------------------------------------------
        trend = 0
        if h1.ema_stack_bullish:
            trend += 12
            reasons.append("1h EMA20 is above EMA50 (established uptrend structure).")
        else:
            risks.append("1h EMA20 is not above EMA50; the higher-timeframe trend is not up.")

        if h1.price_above_ema20:
            trend += 8
            reasons.append("1h price is trading above its EMA20.")
        else:
            risks.append("1h price is below its EMA20.")

        if h1.ema200 is None:
            risks.append("1h EMA200 unavailable (insufficient history) — long-term trend unknown.")
        elif h1.price_above_ema200:
            trend += 7
            reasons.append("1h price is above the EMA200 (long-term trend intact).")
        else:
            risks.append("1h price is below the EMA200; this would be a counter-trend entry.")

        if (h1.momentum_pct_10 or 0.0) > 0:
            trend += 8
            reasons.append(f"1h momentum is positive ({h1.momentum_pct_10:.2f}% over 10 bars).")
        else:
            risks.append("1h momentum over the last 10 bars is flat or negative.")
        components["trend_1h"] = {"score": trend, "max": TREND_MAX}

        # ---- 15m confirmation (30) ------------------------------------------
        confirm = 0
        rsi = m15.rsi14
        if rsi is None:
            risks.append("15m RSI unavailable.")
        elif RSI_HEALTHY[0] <= rsi <= RSI_HEALTHY[1]:
            confirm += 12
            reasons.append(f"15m RSI is healthy at {rsi:.1f} (momentum without exhaustion).")
        elif RSI_ACCEPTABLE[0] <= rsi <= RSI_ACCEPTABLE[1]:
            confirm += 6
            reasons.append(f"15m RSI at {rsi:.1f} is acceptable but not ideal.")
        elif rsi > RSI_OVERBOUGHT:
            risks.append(f"15m RSI is overbought at {rsi:.1f}; chasing risk is elevated.")
        else:
            risks.append(f"15m RSI at {rsi:.1f} is outside the preferred momentum band.")

        if m15.macd_bullish:
            confirm += 10
            reasons.append("15m MACD line is above its signal line.")
        else:
            risks.append("15m MACD has not confirmed (line below signal).")

        if m15.macd_hist_rising:
            confirm += 8
            reasons.append("15m MACD histogram is expanding (momentum is accelerating).")
        else:
            risks.append("15m MACD histogram is flat or contracting.")
        components["confirmation_15m"] = {"score": confirm, "max": CONFIRM_MAX}

        # ---- 5m timing (25) --------------------------------------------------
        timing = 0
        breakout = m5.breakout or {}
        position_in_range = breakout.get("position_in_range")
        if breakout.get("breakout_up"):
            timing += 12
            reasons.append("5m price has broken above the prior 20-bar range high.")
        elif isinstance(position_in_range, float) and position_in_range >= 0.7:
            timing += 6
            reasons.append(
                f"5m price is in the upper {position_in_range * 100:.0f}% of its recent range "
                "(continuation setup)."
            )
        else:
            risks.append("No 5m breakout or upper-range continuation is present.")

        vr = m5.volume_ratio
        if vr is None:
            risks.append("5m volume ratio unavailable.")
        elif vr >= VOLUME_STRONG:
            timing += 8
            reasons.append(f"5m volume is {vr:.2f}x its 20-bar average (clear participation).")
        elif vr >= VOLUME_OK:
            timing += 4
            reasons.append(f"5m volume is {vr:.2f}x average (adequate).")
        else:
            risks.append(f"5m volume is only {vr:.2f}x average; the move lacks participation.")

        if (m5.momentum_pct_3 or 0.0) > 0:
            timing += 5
            reasons.append("5m short-term momentum is positive.")
        else:
            risks.append("5m short-term momentum is flat or negative.")
        components["timing_5m"] = {"score": timing, "max": TIMING_MAX}

        # ---- market context / quality (10) ----------------------------------
        quality = 0
        max_spread = context.settings.max_spread_pct
        if context.spread_pct is None:
            risks.append("Spread is unknown; liquidity quality cannot be assessed.")
        elif context.spread_pct <= max_spread / Decimal("2"):
            quality += 5
            reasons.append(f"Spread is tight at {context.spread_pct:.3f}%.")
        elif context.spread_pct <= max_spread:
            quality += 3
            reasons.append(f"Spread of {context.spread_pct:.3f}% is within the configured limit.")
        else:
            risks.append(
                f"Spread of {context.spread_pct:.3f}% exceeds the {max_spread}% limit; "
                "entry and exit costs would be high."
            )

        regime = context.regime
        if regime.label == "BULLISH":
            quality += 5
            reasons.append("BTC market regime is bullish.")
        elif regime.label == "NEUTRAL":
            quality += 2
            reasons.append("BTC market regime is neutral.")
        elif regime.label == "BEARISH":
            risks.append("BTC market regime is bearish; altcoin longs are correlated to it.")
        else:
            risks.append("BTC market regime could not be determined.")
        components["context"] = {"score": quality, "max": CONTEXT_MAX}

        # ---- volatility / liquidity risks (no points, but they matter) ------
        if m15.atr_pct is not None and m15.atr_pct > ATR_ELEVATED_PCT:
            risks.append(f"ATR is elevated at {m15.atr_pct:.2f}% of price; stops must be wider.")
        if (
            context.quote_volume_24h is not None
            and context.quote_volume_24h < context.settings.min_quote_volume_24h_thb
        ):
            risks.append(
                f"24h quote volume of {context.quote_volume_24h:,.0f} THB is below the "
                f"{context.settings.min_quote_volume_24h_thb:,.0f} THB minimum."
            )
        if h1.resistance is not None and h1.last_close is not None:
            headroom = (h1.resistance - h1.last_close) / h1.last_close * 100 if h1.last_close else None
            if headroom is not None and 0 < headroom < 0.5:
                risks.append(
                    f"Price is within {headroom:.2f}% of 1h resistance at {h1.resistance:,.2f}."
                )

        score = trend + confirm + timing + quality
        signal.score = max(0, min(100, score))
        signal.decision = self.decide(signal.score, context.settings)
        signal.reasons = reasons
        signal.risks = risks
        signal.components = components
        signal.indicators = {
            "1h": h1.to_dict(),
            "15m": m15.to_dict(),
            "5m": m5.to_dict(),
            "regime": {"label": regime.label, "detail": regime.detail},
        }

        # ---- suggested levels ------------------------------------------------
        self._attach_levels(signal, context, m15)
        return signal

    # -- levels ---------------------------------------------------------------

    @staticmethod
    def _attach_levels(
        signal: StrategySignal, context: MarketContext, m15: IndicatorSnapshot
    ) -> None:
        """Derive a stop and a target. A proposal without a stop is unusable."""
        price = context.last_price
        if price is None or price <= 0:
            return

        cfg = context.settings.stop_loss
        atr = Decimal(str(m15.atr14)) if m15.atr14 else None
        signal.atr = atr
        signal.volatility_pct = (
            Decimal(str(m15.volatility_pct_20)) if m15.volatility_pct_20 is not None else None
        )

        stop: Decimal | None = None
        if cfg.mode is StopLossMode.ATR and atr and atr > 0:
            stop = price - atr * cfg.atr_multiplier
        elif cfg.mode is StopLossMode.TECHNICAL:
            support = m15.support
            if support is not None and Decimal(str(support)) < price:
                # Sit just under structure rather than exactly on it.
                stop = Decimal(str(support)) * Decimal("0.998")
        if stop is None:
            stop = price * (Decimal("1") - cfg.percent / Decimal("100"))

        # Refuse a stop so wide the trade cannot be sized sensibly.
        max_distance = price * cfg.max_stop_distance_pct / Decimal("100")
        if price - stop > max_distance:
            stop = price - max_distance
            signal.risks.append(
                f"Volatility-derived stop exceeded the {cfg.max_stop_distance_pct}% cap and was tightened."
            )
        if stop <= 0 or stop >= price:
            signal.risks.append("A valid stop-loss could not be derived; this trade cannot be sized.")
            return

        signal.suggested_stop = stop
        risk_per_unit = price - stop

        tp_cfg = context.settings.take_profit
        if tp_cfg.use_reward_risk_target:
            target = price + risk_per_unit * tp_cfg.reward_risk_target
        else:
            target = price * (Decimal("1") + tp_cfg.target_pct / Decimal("100"))
        signal.suggested_take_profit = target
        signal.reward_risk = (
            (target - price) / risk_per_unit if risk_per_unit > 0 else None
        )
