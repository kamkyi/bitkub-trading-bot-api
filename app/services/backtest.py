"""Backtesting.

Uses the SAME indicator engine, the SAME strategy objects (resolved through the
same registry), the SAME fee/slippage model and the SAME exit rules
(:class:`PositionManager`) as live trading. There is no second implementation of
any trading rule in this file — a divergence between backtest and live results
would otherwise be undetectable and would make every backtest a lie.

The simulated position is a lightweight dataclass exposing the attribute names
:class:`PositionManager` operates on, so the live stop/trailing/take-profit code
runs verbatim over historical bars.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.enums import ExitReason, OrderSide, SignalDecision, Timeframe
from app.core.logging import get_logger
from app.schemas.trading_settings import TradingSettings
from app.services import candle_store
from app.services.fees import ZERO, FeeModel, compute_trade_pnl, q_down, q_money
from app.services.position_manager import position_manager
from app.services.position_sizing import size_position
from app.services.strategy import registry as strategy_registry
from app.services.strategy.base import MarketContext, MarketRegime

logger = get_logger(__name__)

WARMUP_BARS = 210  # EMA200 needs 200 closed bars before it produces a value
WINDOW = 400
MAX_ENTRY_BARS = 20000


@dataclass(slots=True)
class SimPosition:
    """Mirrors the attribute surface of ``db.models.Position`` that the live
    :class:`PositionManager` reads and writes, so the exit rules are shared."""

    id: int
    symbol: str
    base_qty: Decimal
    initial_base_qty: Decimal
    avg_entry_price: Decimal
    cost_basis: Decimal
    entry_fees: Decimal
    stop_price: Decimal | None
    take_profit_price: Decimal | None
    opened_at: datetime
    trailing_high_price: Decimal | None = None
    trailing_active: bool = False
    breakeven_moved: bool = False
    partial_tp_taken: bool = False
    last_price: Decimal | None = None
    last_price_at: datetime | None = None
    closed: bool = False
    entry_score: int = 0

    @property
    def is_open(self) -> bool:
        return not self.closed and self.base_qty > 0


@dataclass(slots=True)
class BacktestConfig:
    symbols: list[str]
    timeframe: Timeframe = Timeframe.M5
    start: datetime | None = None
    end: datetime | None = None
    initial_capital: Decimal = Decimal("50000")
    strategy_name: str = "multi_timeframe_momentum"
    max_bars: int = 5000


@dataclass(slots=True)
class BacktestOutput:
    metrics: dict[str, Any]
    trades: list[dict[str, Any]] = field(default_factory=list)
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class Backtester:
    def __init__(self, settings: TradingSettings) -> None:
        self._settings = settings
        self._fee_model = FeeModel(
            fee_rate=settings.trading_fee_rate, slippage_rate=settings.estimated_slippage_rate
        )

    # -- entry point ---------------------------------------------------------

    def run(self, session: Session, config: BacktestConfig) -> BacktestOutput:
        strategy = strategy_registry.get(config.strategy_name)
        settings = self._settings
        warnings: list[str] = []

        frames: dict[str, dict[Timeframe, pd.DataFrame]] = {}
        for symbol in config.symbols:
            per_tf: dict[Timeframe, pd.DataFrame] = {}
            for timeframe in strategy.required_timeframes or (config.timeframe,):
                frame = candle_store.load_frame(
                    session, symbol, timeframe, limit=MAX_ENTRY_BARS, closed_only=True
                )
                if config.start is not None:
                    frame = frame[frame["open_time"] >= config.start]
                if config.end is not None:
                    frame = frame[frame["open_time"] <= config.end]
                per_tf[timeframe] = frame.reset_index(drop=True)
            frames[symbol] = per_tf

        entry_tf = config.timeframe
        cash = config.initial_capital
        positions: dict[str, SimPosition] = {}
        trades: list[dict[str, Any]] = []
        equity_curve: list[dict[str, Any]] = []
        next_position_id = 1
        daily_net: dict[str, Decimal] = {}

        # Union of entry-timeframe bar times across all symbols, so multiple
        # symbols advance on a single shared clock.
        timeline: list[pd.Timestamp] = sorted(
            {
                t
                for symbol in config.symbols
                for t in frames[symbol].get(entry_tf, pd.DataFrame(columns=["open_time"]))["open_time"]
            }
        )
        if not timeline:
            warnings.append(
                "No candles are stored for the requested symbols, timeframe and date range. "
                "Backfill market data before backtesting."
            )
            return BacktestOutput(metrics=self._metrics([], config.initial_capital, []), warnings=warnings)

        timeline = timeline[-config.max_bars :]
        regime = MarketRegime(label="NEUTRAL", detail="Regime is held neutral during backtests.")

        for bar_time in timeline:
            for symbol in config.symbols:
                per_tf = frames[symbol]
                entry_frame = per_tf.get(entry_tf)
                if entry_frame is None or entry_frame.empty:
                    continue
                row = entry_frame[entry_frame["open_time"] == bar_time]
                if row.empty:
                    continue
                bar = row.iloc[-1]
                high, low, close = (
                    Decimal(str(bar["high"])),
                    Decimal(str(bar["low"])),
                    Decimal(str(bar["close"])),
                )

                # ---- manage an existing position first --------------------
                position = positions.get(symbol)
                if position is not None and position.is_open:
                    exit_intent = self._check_exit(position, high, low, close, bar_time)
                    if exit_intent is not None:
                        reason, exit_price, fraction = exit_intent
                        cash, trade = self._close(
                            position, exit_price, fraction, reason, bar_time, cash
                        )
                        trades.append(trade)
                        day = bar_time.strftime("%Y-%m-%d")
                        daily_net[day] = daily_net.get(day, ZERO) + Decimal(trade["net_pnl"])
                        if not position.is_open:
                            positions.pop(symbol, None)

                # ---- consider a new entry ---------------------------------
                if symbol in positions:
                    continue
                if len(positions) >= settings.max_simultaneous_positions:
                    continue
                day = bar_time.strftime("%Y-%m-%d")
                if daily_net.get(day, ZERO) <= -settings.daily_max_loss_thb:
                    continue  # daily loss limit reached; same rule as live

                context = self._build_context(symbol, per_tf, bar_time, strategy, regime)
                if context is None:
                    continue
                signal = strategy.evaluate(context)
                if signal.decision is not SignalDecision.BUY_CANDIDATE:
                    continue
                if signal.suggested_stop is None or signal.suggested_take_profit is None:
                    continue

                sizing = size_position(
                    settings,
                    score=signal.score,
                    entry_price=close,
                    stop_price=signal.suggested_stop,
                    available_capital=cash,
                )
                if sizing.quote_amount <= 0:
                    continue

                # Cap risk exactly as the live risk manager does.
                stop_fraction = (close - signal.suggested_stop) / close
                risk = sizing.quote_amount * stop_fraction
                if risk > settings.max_risk_per_trade_thb and stop_fraction > 0:
                    sizing.quote_amount = q_money(settings.max_risk_per_trade_thb / stop_fraction)
                amount = min(sizing.quote_amount, cash, settings.max_position_thb)
                if amount < settings.min_position_thb:
                    continue

                fill_price = self._fee_model.expected_fill_price(close, OrderSide.BUY)
                fee = self._fee_model.entry_fee(amount)
                qty = q_down((amount - fee) / fill_price)
                if qty <= 0:
                    continue

                cash -= amount
                positions[symbol] = SimPosition(
                    id=next_position_id,
                    symbol=symbol,
                    base_qty=qty,
                    initial_base_qty=qty,
                    avg_entry_price=fill_price,
                    cost_basis=amount - fee,
                    entry_fees=fee,
                    stop_price=signal.suggested_stop,
                    take_profit_price=signal.suggested_take_profit,
                    opened_at=bar_time.to_pydatetime(),
                    trailing_high_price=fill_price,
                    last_price=fill_price,
                    entry_score=signal.score,
                )
                next_position_id += 1

            # ---- equity snapshot -------------------------------------------
            open_value = sum(
                (p.base_qty * (p.last_price or p.avg_entry_price) for p in positions.values()), ZERO
            )
            equity_curve.append(
                {
                    "timestamp": bar_time.isoformat(),
                    "equity": str(q_money(cash + open_value)),
                    "cash": str(q_money(cash)),
                    "open_positions": len(positions),
                }
            )

        # Close anything still open at the final bar, marked to its last price.
        for symbol, position in list(positions.items()):
            price = position.last_price or position.avg_entry_price
            cash, trade = self._close(
                position, price, None, ExitReason.STRATEGY_EXIT, timeline[-1], cash
            )
            trade["exit_reason"] = "END_OF_BACKTEST"
            trades.append(trade)
            positions.pop(symbol, None)

        metrics = self._metrics(trades, config.initial_capital, equity_curve)
        metrics["symbols"] = config.symbols
        metrics["strategy"] = config.strategy_name
        metrics["bars_evaluated"] = len(timeline)
        return BacktestOutput(
            metrics=metrics, trades=trades, equity_curve=equity_curve, warnings=warnings
        )

    # -- helpers -------------------------------------------------------------

    def _build_context(
        self,
        symbol: str,
        per_tf: dict[Timeframe, pd.DataFrame],
        bar_time: pd.Timestamp,
        strategy: Any,
        regime: MarketRegime,
    ) -> MarketContext | None:
        from app.indicators.engine import indicator_engine

        snapshots = {}
        for timeframe in strategy.required_timeframes:
            frame = per_tf.get(timeframe)
            if frame is None or frame.empty:
                return None
            # Only bars that had closed by this point in time are visible.
            window = frame[frame["open_time"] <= bar_time].tail(WINDOW)
            if len(window) < WARMUP_BARS:
                return None
            reference = bar_time.to_pydatetime()
            if reference.tzinfo is None:
                reference = reference.replace(tzinfo=UTC)
            snapshots[timeframe] = indicator_engine.compute(
                window.reset_index(drop=True), timeframe, now=reference + pd.Timedelta(seconds=1)
            )

        entry_frame = per_tf[strategy.required_timeframes[-1]]
        current = entry_frame[entry_frame["open_time"] == bar_time]
        price = Decimal(str(current.iloc[-1]["close"])) if not current.empty else None
        if price is None:
            return None

        return MarketContext(
            symbol=symbol,
            evaluated_at=bar_time.to_pydatetime(),
            snapshots=snapshots,
            settings=self._settings,
            last_price=price,
            # Historical bars carry no live book, so the spread is assumed at the
            # configured limit — the pessimistic end of what live would accept.
            spread_pct=self._settings.max_spread_pct / Decimal("2"),
            quote_volume_24h=self._settings.min_quote_volume_24h_thb,
            data_age_seconds=0,
            data_fresh=True,
            regime=regime,
        )

    def _check_exit(
        self,
        position: SimPosition,
        high: Decimal,
        low: Decimal,
        close: Decimal,
        bar_time: pd.Timestamp,
    ) -> tuple[ExitReason, Decimal, Decimal | None] | None:
        """Evaluate exits intrabar, pessimistically: the stop is checked against
        the bar's LOW before the target is checked against its HIGH."""
        settings = self._settings

        # Stop first — assume the worst ordering within the bar.
        if position.stop_price is not None and low <= position.stop_price:
            reason = ExitReason.TRAILING_STOP if position.trailing_active else ExitReason.STOP_LOSS
            return reason, position.stop_price, None

        if (
            settings.take_profit.enabled
            and position.take_profit_price is not None
            and high >= position.take_profit_price
        ):
            return ExitReason.TAKE_PROFIT, position.take_profit_price, None

        # Then run the shared live rules against the bar close.
        position_manager.mark_to_market(position, close)  # type: ignore[arg-type]
        position_manager.update_stops(position, close, settings)  # type: ignore[arg-type]
        intent = position_manager.evaluate_exit(position, close, settings)  # type: ignore[arg-type]
        if intent is not None:
            return intent.reason, close, intent.fraction
        return None

    def _close(
        self,
        position: SimPosition,
        exit_price: Decimal,
        fraction: Decimal | None,
        reason: ExitReason,
        bar_time: pd.Timestamp,
        cash: Decimal,
    ) -> tuple[Decimal, dict[str, Any]]:
        qty = q_down(position.base_qty if fraction is None else position.base_qty * fraction)
        fill_price = self._fee_model.expected_fill_price(exit_price, OrderSide.SELL)
        proceeds = qty * fill_price
        exit_fee = self._fee_model.exit_fee(proceeds)
        share = (qty / position.initial_base_qty) if position.initial_base_qty > 0 else Decimal("1")
        entry_fee_share = q_money(position.entry_fees * share)

        pnl = compute_trade_pnl(
            base_qty=qty,
            entry_price=position.avg_entry_price,
            exit_price=fill_price,
            entry_fee=entry_fee_share,
            exit_fee=exit_fee,
        )
        cash += q_money(proceeds - exit_fee)
        position.base_qty = q_down(position.base_qty - qty)
        if position.base_qty <= Decimal("0.00000001"):
            position.base_qty = ZERO
            position.closed = True
        elif reason is ExitReason.PARTIAL_TAKE_PROFIT:
            position.partial_tp_taken = True

        opened = position.opened_at
        closed = bar_time.to_pydatetime()
        trade = {
            "symbol": position.symbol,
            "entry_score": position.entry_score,
            "base_qty": str(qty),
            "entry_price": str(position.avg_entry_price),
            "exit_price": str(fill_price),
            "gross_pnl": str(pnl.gross_pnl),
            "entry_fee": str(pnl.entry_fee),
            "exit_fee": str(pnl.exit_fee),
            "net_pnl": str(pnl.net_pnl),
            "return_pct": str(pnl.return_pct) if pnl.return_pct is not None else None,
            "opened_at": opened.isoformat(),
            "closed_at": closed.isoformat(),
            "hold_seconds": int((closed - opened).total_seconds()),
            "exit_reason": reason.value,
        }
        return cash, trade

    # -- metrics -------------------------------------------------------------

    def _metrics(
        self,
        trades: list[dict[str, Any]],
        initial_capital: Decimal,
        equity_curve: list[dict[str, Any]],
    ) -> dict[str, Any]:
        nets = [Decimal(t["net_pnl"]) for t in trades]
        wins = [n for n in nets if n > 0]
        losses = [n for n in nets if n < 0]
        gross_profit = sum(wins, ZERO)
        gross_loss = abs(sum(losses, ZERO))
        net_total = sum(nets, ZERO)
        fees = sum((Decimal(t["entry_fee"]) + Decimal(t["exit_fee"]) for t in trades), ZERO)
        gross_total = sum((Decimal(t["gross_pnl"]) for t in trades), ZERO)

        equity = ZERO
        peak = ZERO
        max_dd = ZERO
        for n in nets:
            equity += n
            peak = max(peak, equity)
            max_dd = max(max_dd, peak - equity)

        best_win_streak = worst_loss_streak = current_w = current_l = 0
        for n in nets:
            if n > 0:
                current_w += 1
                current_l = 0
            elif n < 0:
                current_l += 1
                current_w = 0
            best_win_streak = max(best_win_streak, current_w)
            worst_loss_streak = max(worst_loss_streak, current_l)

        # Sharpe-like ratio over per-trade returns. Not annualised: with a
        # handful of trades an annualised figure would be meaningless.
        sharpe: Decimal | None = None
        if len(nets) > 1:
            mean = net_total / Decimal(len(nets))
            variance = sum(((n - mean) ** 2 for n in nets), ZERO) / Decimal(len(nets) - 1)
            if variance > 0:
                sharpe = q_money(mean / variance.sqrt())

        return {
            "starting_capital": str(q_money(initial_capital)),
            "ending_capital": str(q_money(initial_capital + net_total)),
            "gross_profit": str(q_money(gross_total)),
            "net_profit": str(q_money(net_total)),
            "return_pct": str(q_money(net_total / initial_capital * 100)) if initial_capital > 0 else "0",
            "fees": str(q_money(fees)),
            "slippage_model_rate": str(self._fee_model.slippage_rate),
            "trades": len(trades),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate_pct": str(q_money(Decimal(len(wins)) / Decimal(len(nets)) * 100)) if nets else "0",
            "average_win": str(q_money(gross_profit / Decimal(len(wins)))) if wins else "0",
            "average_loss": str(q_money(gross_loss / Decimal(len(losses)))) if losses else "0",
            "profit_factor": str(q_money(gross_profit / gross_loss)) if gross_loss > 0 else None,
            "expectancy": str(q_money(net_total / Decimal(len(nets)))) if nets else "0",
            "max_drawdown": str(q_money(max_dd)),
            "max_drawdown_pct": (
                str(q_money(max_dd / initial_capital * 100)) if initial_capital > 0 else "0"
            ),
            "sharpe_like": str(sharpe) if sharpe is not None else None,
            "largest_win": str(q_money(max(nets))) if nets else "0",
            "largest_loss": str(q_money(min(nets))) if nets else "0",
            "consecutive_wins": best_win_streak,
            "consecutive_losses": worst_loss_streak,
            "equity_points": len(equity_curve),
        }


# --- export -------------------------------------------------------------------


def to_json(metrics: dict[str, Any], trades: list[dict[str, Any]], equity: list[dict[str, Any]]) -> str:
    return json.dumps(
        {"metrics": metrics, "trades": trades, "equity_curve": equity}, indent=2, default=str
    )


def trades_to_csv(trades: list[dict[str, Any]]) -> str:
    if not trades:
        return "symbol,entry_price,exit_price,base_qty,net_pnl,exit_reason,opened_at,closed_at\n"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(trades[0].keys()))
    writer.writeheader()
    writer.writerows(trades)
    return buffer.getvalue()
