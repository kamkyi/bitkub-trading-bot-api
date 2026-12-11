"""The runtime trading configuration.

This model is the contract for everything a dashboard user may change without a
rebuild or a restart. It is validated on the backend on every write — the
frontend is a convenience, never a source of truth.

Deliberately NOT in here: trading mode, the live-trading enable flag, API
credentials, database location. Those are environment-level safety switches that
require shell access to change (see ``app.core.config``). A compromised
dashboard session must not be able to turn on live trading.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.enums import PolicyMode, PositionSizingMode, RiskBasis, StopLossMode

MAX_REASONABLE_CAPITAL = Decimal("1000000000")


class TradingHours(BaseModel):
    """Optional restriction window, evaluated in ``timezone``.

    Crypto trades 24/7; this exists so an operator can confine the bot to hours
    they are awake to supervise it.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    start_hour: int = Field(default=0, ge=0, le=23)
    end_hour: int = Field(default=23, ge=0, le=23)
    timezone: str = "Asia/Bangkok"
    trade_on_weekends: bool = True


class ProfitProtection(BaseModel):
    """Ratchets a floor under the day's realised profit once a milestone is hit.

    The floor never falls. It does not force liquidation on its own; it is a
    risk-manager input that stops *new* risk being taken once the day's gains
    would be given back.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # Protection engages once daily net P&L reaches this fraction of the milestone.
    activation_ratio: Decimal = Field(default=Decimal("1.0"), ge=Decimal("0.1"), le=Decimal("10"))
    # Fraction of the day's peak net P&L that is locked in.
    lock_in_ratio: Decimal = Field(default=Decimal("0.6"), ge=Decimal("0"), le=Decimal("0.99"))
    # Stop opening new positions once the floor is protecting real profit.
    halt_new_entries_below_floor: bool = True


class TrailingStopConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    # PERCENT or ATR
    mode: str = Field(default="PERCENT", pattern="^(PERCENT|ATR)$")
    # Unrealised gain (%) required before the trail activates.
    activation_pct: Decimal = Field(default=Decimal("1.0"), ge=Decimal("0"), le=Decimal("100"))
    trail_pct: Decimal = Field(default=Decimal("1.0"), ge=Decimal("0.05"), le=Decimal("50"))
    atr_multiplier: Decimal = Field(default=Decimal("2.0"), ge=Decimal("0.2"), le=Decimal("10"))
    # Move the stop to entry once this unrealised gain (%) is reached.
    breakeven_enabled: bool = True
    breakeven_trigger_pct: Decimal = Field(default=Decimal("0.8"), ge=Decimal("0.05"), le=Decimal("100"))
    # Extra NET profit protected above estimated round-trip fees. Used by the
    # recommended LEGACY fallback; adaptive AUTO freezes the equivalent rule
    # into each position's policy profile.
    profit_floor_pct: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), le=Decimal("100"))


class TakeProfitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    target_pct: Decimal = Field(default=Decimal("2.0"), ge=Decimal("0.05"), le=Decimal("500"))
    use_reward_risk_target: bool = True
    reward_risk_target: Decimal = Field(default=Decimal("2.0"), ge=Decimal("0.5"), le=Decimal("20"))
    partial_enabled: bool = True
    partial_trigger_pct: Decimal = Field(default=Decimal("1.5"), ge=Decimal("0.05"), le=Decimal("500"))
    partial_close_fraction: Decimal = Field(default=Decimal("0.5"), ge=Decimal("0.05"), le=Decimal("0.95"))


class StopLossConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: StopLossMode = StopLossMode.ATR
    percent: Decimal = Field(default=Decimal("1.5"), ge=Decimal("0.05"), le=Decimal("50"))
    atr_multiplier: Decimal = Field(default=Decimal("1.8"), ge=Decimal("0.2"), le=Decimal("10"))
    # A stop wider than this fraction of the entry price is refused outright.
    max_stop_distance_pct: Decimal = Field(default=Decimal("6.0"), ge=Decimal("0.1"), le=Decimal("50"))


class SignalWeightedTier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_score: int = Field(ge=0, le=100)
    fraction_of_max_position: Decimal = Field(ge=Decimal("0.05"), le=Decimal("1"))


class DrawdownTier(BaseModel):
    """From ``min_drawdown_pct`` below the high-water mark, scale risk by the multiplier."""

    model_config = ConfigDict(extra="forbid")

    min_drawdown_pct: Decimal = Field(ge=Decimal("0"), le=Decimal("100"))
    risk_multiplier: Decimal = Field(gt=Decimal("0"), le=Decimal("1"))


def _default_drawdown_tiers() -> list[DrawdownTier]:
    return [
        DrawdownTier(min_drawdown_pct=Decimal("0"), risk_multiplier=Decimal("1.0")),
        DrawdownTier(min_drawdown_pct=Decimal("3"), risk_multiplier=Decimal("0.7")),
        DrawdownTier(min_drawdown_pct=Decimal("5"), risk_multiplier=Decimal("0.4")),
    ]


class DrawdownProtection(BaseModel):
    """High-water-mark drawdown control. Risk may only stay flat or fall as
    drawdown deepens — never rise. This is the anti-martingale rule."""

    model_config = ConfigDict(extra="forbid")

    # Switches the tier multipliers only. The max-drawdown pause below is a
    # hard control and is enforced whether or not tiers are enabled.
    enabled: bool = True
    tiers: list[DrawdownTier] = Field(default_factory=_default_drawdown_tiers, min_length=1, max_length=10)
    # At or beyond this drawdown no new entries are opened.
    max_drawdown_pct: Decimal = Field(default=Decimal("8"), ge=Decimal("0.5"), le=Decimal("50"))
    # Keep entries paused after a max-drawdown breach until an operator clears it.
    latch_pause: bool = True

    @model_validator(mode="after")
    def _monotonic(self) -> DrawdownProtection:
        tiers = self.tiers
        if tiers[0].min_drawdown_pct != 0:
            raise ValueError("the first drawdown tier must start at 0%")
        for previous, current in zip(tiers, tiers[1:], strict=False):
            if current.min_drawdown_pct <= previous.min_drawdown_pct:
                raise ValueError("drawdown tier thresholds must be strictly ascending")
            if current.risk_multiplier > previous.risk_multiplier:
                raise ValueError("drawdown tier multipliers must not increase as drawdown deepens")
        if tiers[-1].min_drawdown_pct >= self.max_drawdown_pct:
            raise ValueError("every drawdown tier must start below max_drawdown_pct")
        return self


class ManualPolicy(BaseModel):
    """Operator-tuned adaptive parameters (MANUAL mode). Bounded; cannot switch
    off any hard safety control."""

    model_config = ConfigDict(extra="forbid")

    atr_stop_multiplier: Decimal = Field(default=Decimal("1.8"), ge=Decimal("1.0"), le=Decimal("4.0"))
    atr_trail_multiplier: Decimal = Field(default=Decimal("2.5"), ge=Decimal("1.0"), le=Decimal("5.0"))
    # Gain (in R) at which the stop is lifted to break-even + fees.
    profit_lock_trigger_r: Decimal = Field(default=Decimal("1.0"), ge=Decimal("0.5"), le=Decimal("3"))
    # Additional profit (in R) locked above break-even at that point.
    profit_lock_r: Decimal = Field(default=Decimal("0"), ge=Decimal("0"), le=Decimal("1"))
    partial_enabled: bool = True
    partial_trigger_r: Decimal = Field(default=Decimal("1.5"), ge=Decimal("1"), le=Decimal("5"))
    partial_fraction: Decimal = Field(default=Decimal("0.33"), ge=Decimal("0.05"), le=Decimal("0.5"))
    trail_trigger_r: Decimal = Field(default=Decimal("2.0"), ge=Decimal("1"), le=Decimal("6"))
    max_trail_distance_pct: Decimal = Field(default=Decimal("8"), ge=Decimal("0.5"), le=Decimal("20"))
    min_reward_risk: Decimal = Field(default=Decimal("1.5"), ge=Decimal("1.0"), le=Decimal("10"))
    trend_exit_enabled: bool = True

    @model_validator(mode="after")
    def _ordering(self) -> ManualPolicy:
        if self.profit_lock_r >= self.profit_lock_trigger_r:
            raise ValueError("profit_lock_r must be below profit_lock_trigger_r")
        if self.trail_trigger_r < self.profit_lock_trigger_r:
            raise ValueError("trail_trigger_r must not be below profit_lock_trigger_r")
        if self.partial_enabled and self.partial_trigger_r < self.profit_lock_trigger_r:
            raise ValueError("partial_trigger_r must not be below profit_lock_trigger_r")
        return self


class EntryGates(BaseModel):
    """Hard vetoes and freshness bounds applied to every entry, in every policy."""

    model_config = ConfigDict(extra="forbid")

    # BTC 1h momentum over 10 bars at or below this is a crash: no new longs.
    btc_crash_momentum_pct: Decimal = Field(default=Decimal("-3.0"), ge=Decimal("-20"), le=Decimal("-0.5"))
    # Adaptive sizing multipliers for the BTC backdrop (never above 1).
    bearish_size_multiplier: Decimal = Field(default=Decimal("0.5"), gt=Decimal("0"), le=Decimal("1"))
    unknown_regime_size_multiplier: Decimal = Field(default=Decimal("0.7"), gt=Decimal("0"), le=Decimal("1"))
    pump_filter_enabled: bool = True
    # A move larger than this many ATRs over the last three 5m bars is a pump.
    pump_max_atr_move_5m: Decimal = Field(default=Decimal("3.0"), ge=Decimal("1"), le=Decimal("20"))
    max_change_24h_pct: Decimal = Field(default=Decimal("25"), ge=Decimal("5"), le=Decimal("500"))
    # Pre-trade re-validation bounds, checked immediately before sending.
    max_price_drift_pct: Decimal = Field(default=Decimal("0.5"), ge=Decimal("0.05"), le=Decimal("5"))
    max_decision_age_seconds: int = Field(default=30, ge=5, le=300)
    max_quote_age_seconds: int = Field(default=15, ge=2, le=120)


class TradingSettings(BaseModel):
    """Full runtime configuration. Persisted as JSON in ``bot_settings.data``."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # -- capital -------------------------------------------------------------
    allocated_capital_thb: Decimal = Field(default=Decimal("50000"), gt=0)
    # Hard ceiling: the bot may never deploy more than this, whatever the
    # exchange wallet actually holds.
    max_bot_capital_thb: Decimal = Field(default=Decimal("50000"), gt=0)
    paper_initial_balance_thb: Decimal = Field(default=Decimal("50000"), gt=0)

    # -- position sizing -----------------------------------------------------
    position_sizing_mode: PositionSizingMode = PositionSizingMode.RISK_BASED
    default_position_thb: Decimal = Field(default=Decimal("10000"), gt=0)
    min_position_thb: Decimal = Field(default=Decimal("500"), gt=0)
    max_position_thb: Decimal = Field(default=Decimal("15000"), gt=0)
    position_pct_of_capital: Decimal = Field(default=Decimal("20"), gt=0, le=Decimal("100"))
    signal_weighted_tiers: list[SignalWeightedTier] = Field(
        default_factory=lambda: [
            SignalWeightedTier(min_score=92, fraction_of_max_position=Decimal("1.0")),
            SignalWeightedTier(min_score=86, fraction_of_max_position=Decimal("0.75")),
            SignalWeightedTier(min_score=80, fraction_of_max_position=Decimal("0.5")),
        ]
    )

    # -- exposure / concurrency ---------------------------------------------
    max_portfolio_exposure_pct: Decimal = Field(default=Decimal("60"), gt=0, le=Decimal("100"))
    max_simultaneous_positions: int = Field(default=2, ge=1, le=50)
    max_positions_per_symbol: int = Field(default=1, ge=1, le=10)

    # -- risk ----------------------------------------------------------------
    max_risk_per_trade_pct: Decimal = Field(default=Decimal("1.0"), gt=0, le=Decimal("20"))
    min_reward_risk: Decimal = Field(default=Decimal("1.5"), ge=Decimal("0.5"), le=Decimal("20"))
    stop_loss: StopLossConfig = Field(default_factory=StopLossConfig)
    take_profit: TakeProfitConfig = Field(default_factory=TakeProfitConfig)
    trailing_stop: TrailingStopConfig = Field(default_factory=TrailingStopConfig)
    profit_protection: ProfitProtection = Field(default_factory=ProfitProtection)

    # -- daily controls ------------------------------------------------------
    daily_profit_milestone_thb: Decimal = Field(default=Decimal("500"), ge=0)
    daily_max_loss_thb: Decimal = Field(default=Decimal("500"), gt=0)
    max_trades_per_day: int = Field(default=10, ge=1, le=500)
    max_consecutive_losses: int = Field(default=3, ge=1, le=50)
    cooldown_minutes_after_loss: int = Field(default=30, ge=0, le=1440)
    # A milestone is a milestone, not an obligation: reaching it does not force
    # liquidation and missing it never justifies a lower-quality trade.
    stop_trading_after_milestone: bool = False

    # -- signal gating -------------------------------------------------------
    min_signal_score: int = Field(default=80, ge=0, le=100)
    watch_score_threshold: int = Field(default=60, ge=0, le=100)
    selected_strategy: str = Field(default="multi_timeframe_momentum", min_length=1, max_length=64)

    # -- liquidity / market quality -----------------------------------------
    max_spread_pct: Decimal = Field(default=Decimal("0.6"), gt=0, le=Decimal("20"))
    min_quote_volume_24h_thb: Decimal = Field(default=Decimal("2000000"), ge=0)
    # Order size must not exceed this fraction of visible top-of-book liquidity.
    max_orderbook_participation_pct: Decimal = Field(default=Decimal("20"), gt=0, le=Decimal("100"))
    market_data_max_age_seconds: int = Field(default=180, ge=10, le=3600)

    # -- costs ---------------------------------------------------------------
    trading_fee_rate: Decimal = Field(default=Decimal("0.0025"), ge=0, le=Decimal("0.05"))
    estimated_slippage_rate: Decimal = Field(default=Decimal("0.001"), ge=0, le=Decimal("0.05"))
    server_monthly_cost_thb: Decimal = Field(default=Decimal("600"), ge=0)

    # -- operations ----------------------------------------------------------
    trading_enabled: bool = False
    scan_interval_seconds: int = Field(default=60, ge=10, le=3600)
    trading_hours: TradingHours = Field(default_factory=TradingHours)

    # -- adaptive risk & exit policy -----------------------------------------
    # Which capital figure max_risk_per_trade_pct is applied to. The default
    # is exactly the pre-existing behaviour.
    risk_basis: RiskBasis = RiskBasis.ALLOCATED_CAPITAL
    # Paper-first rollout. LIVE stays LEGACY unless the environment switch
    # ADAPTIVE_POLICY_LIVE_ALLOWED is also true (enforced outside this model).
    paper_policy: PolicyMode = PolicyMode.AUTO
    live_policy: PolicyMode = PolicyMode.LEGACY
    drawdown_protection: DrawdownProtection = Field(default_factory=DrawdownProtection)
    manual_policy: ManualPolicy = Field(default_factory=ManualPolicy)
    entry_gates: EntryGates = Field(default_factory=EntryGates)
    # Stops fill worse than normal orders; expected max loss assumes
    # slippage x this multiplier at the stop.
    stop_slippage_multiplier: Decimal = Field(default=Decimal("2.0"), ge=Decimal("1"), le=Decimal("10"))
    # LEGACY sizing risks entry-to-stop distance only (pre-existing behaviour).
    # When true, legacy trades are also sized on the fee/slippage-inclusive
    # expected loss. AUTO/MANUAL always are. Off by default: turning it on
    # makes legacy positions smaller whenever the risk budget is the limit.
    legacy_fee_inclusive_risk: bool = False
    # LEGACY entries: hard vetoes (BTC crash, unreadable BTC regime, pump) are
    # evaluated and recorded as advisory warnings only, unless this is true.
    # AUTO/MANUAL always enforce them.
    legacy_enforce_entry_gates: bool = False
    # Used only when the exchange does not report a minimum order value. It can
    # only make an order larger-or-rejected, never permit a smaller one.
    exchange_min_order_thb_fallback: Decimal = Field(default=Decimal("10"), ge=Decimal("1"), le=Decimal("100000"))
    # How often open positions are checked against their stops, independent of
    # the (slower) strategy scan.
    position_check_interval_seconds: int = Field(default=10, ge=5, le=120)

    # -- validation ----------------------------------------------------------

    @field_validator("allocated_capital_thb", "max_bot_capital_thb", "paper_initial_balance_thb")
    @classmethod
    def _sane_capital(cls, v: Decimal) -> Decimal:
        if v > MAX_REASONABLE_CAPITAL:
            raise ValueError("capital value is implausibly large")
        return v

    @model_validator(mode="after")
    def _cross_field_rules(self) -> TradingSettings:
        if self.min_position_thb > self.max_position_thb:
            raise ValueError("min_position_thb must not exceed max_position_thb")
        if self.default_position_thb > self.max_position_thb:
            raise ValueError("default_position_thb must not exceed max_position_thb")
        if self.default_position_thb < self.min_position_thb:
            raise ValueError("default_position_thb must not be below min_position_thb")
        if self.allocated_capital_thb > self.max_bot_capital_thb:
            raise ValueError("allocated_capital_thb must not exceed max_bot_capital_thb")
        if self.max_position_thb > self.allocated_capital_thb:
            raise ValueError("max_position_thb must not exceed allocated_capital_thb")
        if self.watch_score_threshold > self.min_signal_score:
            raise ValueError("watch_score_threshold must not exceed min_signal_score")
        if self.take_profit.partial_trigger_pct >= self.take_profit.target_pct and self.take_profit.partial_enabled:
            raise ValueError("partial_trigger_pct must be below take_profit target_pct")
        # A single trade must not be able to breach the whole daily loss budget.
        max_risk_thb = self.allocated_capital_thb * self.max_risk_per_trade_pct / Decimal("100")
        if max_risk_thb > self.daily_max_loss_thb:
            raise ValueError(
                "max_risk_per_trade_pct implies a single-trade risk "
                f"({max_risk_thb:.2f} THB) larger than daily_max_loss_thb "
                f"({self.daily_max_loss_thb:.2f} THB)"
            )
        tiers = sorted(self.signal_weighted_tiers, key=lambda t: t.min_score, reverse=True)
        object.__setattr__(self, "signal_weighted_tiers", tiers)
        return self

    # -- helpers -------------------------------------------------------------

    @property
    def max_risk_per_trade_thb(self) -> Decimal:
        return self.allocated_capital_thb * self.max_risk_per_trade_pct / Decimal("100")

    @property
    def max_portfolio_exposure_thb(self) -> Decimal:
        return self.allocated_capital_thb * self.max_portfolio_exposure_pct / Decimal("100")

    def to_storage(self) -> dict[str, Any]:
        """JSON-safe dict for the ``bot_settings.data`` column."""
        return self.model_dump(mode="json")

    @classmethod
    def from_storage(cls, data: dict[str, Any]) -> TradingSettings:
        return cls.model_validate(data)
