"""The Risk Manager — the only component that can authorise a trade.

Independent of strategy by construction: it takes a proposal and a portfolio
snapshot, and it never asks a strategy anything. Strategy code cannot call an
executor, and an executor is never invoked without a
:class:`RiskDecision` carrying ``approved=True``.

The controlling rule of this module:

    Anything unknown, unreadable, unparseable or unexpected is a REJECTION.

Every check is wrapped so that an exception inside risk evaluation produces a
rejection rather than propagating as "no objection raised".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from app.core.enums import AuditEvent, OrderSide, PolicyMode, RiskReasonCode, Severity, TradingMode
from app.core.logging import get_logger
from app.schemas.trading_settings import TradingSettings
from app.services.fees import ZERO, FeeModel, q_money
from app.services.pnl import DailyRiskState
from app.services.risk_policy.drawdown import DrawdownAssessment
from app.services.risk_policy.gates import GateResult
from app.services.risk_policy.precision import floor_thb
from app.services.risk_policy.sizing import loss_model
from app.services.strategy.base import StrategySignal

logger = get_logger(__name__)


@dataclass(slots=True)
class TradeProposal:
    """A trade the system is considering. Produced by the scanner, never by a user."""

    symbol: str
    side: OrderSide
    mode: TradingMode
    strategy: str
    reference_price: Decimal
    proposed_quote_amount: Decimal
    stop_price: Decimal | None = None
    take_profit_price: Decimal | None = None
    signal: StrategySignal | None = None
    signal_id: int | None = None
    intent: str = "ENTRY"
    max_position_override: Decimal | None = None
    min_score_override: int | None = None
    # Set once the risk decision is persisted, so the order can point back at it.
    risk_decision_id: int | None = None
    # Adaptive policy inputs. LEGACY leaves these unset and is evaluated
    # exactly as before.
    policy_mode: PolicyMode = PolicyMode.LEGACY
    # Budget already reduced by drawdown/volatility/BTC multipliers.
    risk_budget_thb: Decimal | None = None
    # Fee/slippage/spread-inclusive loss per 1 THB of notional at the stop.
    loss_fraction: Decimal | None = None
    # When the proposal was evaluated; an approval expires (pre-trade check).
    decided_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    settings_version: int | None = None
    # Frozen exit/risk plan copied onto the position at entry.
    risk_plan: dict[str, Any] | None = None


@dataclass(slots=True)
class PortfolioSnapshot:
    """Everything the risk manager needs to know about current state.

    ``wallet_balance_known`` is deliberately explicit. In live mode an unknown
    balance is not the same as a zero balance, and must never be treated as one.
    """

    allocated_capital: Decimal
    deployed_capital: Decimal
    gross_exposure: Decimal
    open_position_count: int
    positions_for_symbol: int
    daily: DailyRiskState
    wallet_balance_known: bool = True
    wallet_quote_available: Decimal | None = None
    symbol_allowed: bool = True
    trading_state_ok: bool = True
    emergency_stop: bool = False
    # High-water-mark drawdown posture. ``None`` means "not supplied" and keeps
    # the pre-existing behaviour exactly; when supplied it can only reduce risk
    # or block entries.
    drawdown: DrawdownAssessment | None = None

    @property
    def remaining_allocation(self) -> Decimal:
        return max(ZERO, self.allocated_capital - self.deployed_capital)


@dataclass(slots=True)
class MarketQuality:
    """Liquidity and data-quality inputs the risk manager gates on."""

    data_fresh: bool
    data_age_seconds: int | None
    spread_pct: Decimal | None
    quote_volume_24h: Decimal | None
    orderbook_liquidity_thb: Decimal | None = None
    stale_reasons: list[str] = field(default_factory=list)
    # Hard vetoes evaluated upstream (BTC crash, pump, resistance). A failed
    # gate is a rejection; a passing gate authorises nothing on its own.
    gates: list[GateResult] = field(default_factory=list)
    # Evaluated but not enforced (LEGACY by default): recorded as warnings only.
    advisory_gates: list[GateResult] = field(default_factory=list)


@dataclass(slots=True)
class RiskDecision:
    approved: bool
    approved_quote_amount: Decimal
    rejections: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    stop_price: Decimal | None = None
    take_profit_price: Decimal | None = None
    reward_risk: Decimal | None = None
    risk_amount_thb: Decimal | None = None
    reductions: list[str] = field(default_factory=list)
    # Structured twin of rejections/reductions/warnings:
    # [{"code": RiskReasonCode, "kind": "rejection|reduction|warning", "message": str}]
    reasons: list[dict[str, str]] = field(default_factory=list)
    drawdown: DrawdownAssessment | None = None
    risk_budget_thb: Decimal | None = None
    # Fee/slippage/spread-inclusive loss if the stop is hit, recorded for every
    # policy (enforced for adaptive policies, or legacy when opted in).
    expected_max_loss_thb: Decimal | None = None
    estimated_fees_thb: Decimal | None = None
    estimated_slippage_thb: Decimal | None = None
    fee_inclusive_enforced: bool = False

    @property
    def primary_reason_code(self) -> str | None:
        for kind in ("rejection", "reduction"):
            for reason in self.reasons:
                if reason["kind"] == kind:
                    return reason["code"]
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "approved_quote_amount": str(self.approved_quote_amount),
            "rejections": self.rejections,
            "warnings": self.warnings,
            "reductions": self.reductions,
            "reasons": self.reasons,
            "primary_reason_code": self.primary_reason_code,
            "drawdown": self.drawdown.to_dict() if self.drawdown is not None else None,
            "risk_budget_thb": str(self.risk_budget_thb) if self.risk_budget_thb is not None else None,
            "expected_max_loss_thb": (
                str(self.expected_max_loss_thb) if self.expected_max_loss_thb is not None else None
            ),
            "fee_inclusive_enforced": self.fee_inclusive_enforced,
            "checks": self.checks,
            "stop_price": str(self.stop_price) if self.stop_price is not None else None,
            "take_profit_price": (
                str(self.take_profit_price) if self.take_profit_price is not None else None
            ),
            "reward_risk": str(self.reward_risk) if self.reward_risk is not None else None,
            "risk_amount_thb": str(self.risk_amount_thb) if self.risk_amount_thb is not None else None,
        }


def _rejected(
    reason: str,
    checks: dict[str, bool] | None = None,
    code: RiskReasonCode = RiskReasonCode.RISK_EVALUATION_ERROR,
) -> RiskDecision:
    return RiskDecision(
        approved=False,
        approved_quote_amount=ZERO,
        rejections=[reason],
        checks=checks or {},
        reasons=[{"code": code.value, "kind": "rejection", "message": reason}],
    )


# Reason code for each named check. Every check name used below must be here;
# a missing entry raises inside evaluation, which fails closed (rejection).
_CHECK_CODES: dict[str, RiskReasonCode] = {
    "emergency_stop_clear": RiskReasonCode.EMERGENCY_STOP,
    "trading_state_ok": RiskReasonCode.BOT_NOT_RUNNING,
    "trading_enabled": RiskReasonCode.TRADING_DISABLED,
    "symbol_allowed": RiskReasonCode.SYMBOL_NOT_ALLOWED,
    "market_data_fresh": RiskReasonCode.STALE_DATA,
    "wallet_balance_known": RiskReasonCode.BALANCE_UNKNOWN,
    "signal_score": RiskReasonCode.SCORE_BELOW_MIN,
    "reward_risk": RiskReasonCode.RR_BELOW_MIN,
    "spread": RiskReasonCode.SPREAD_TOO_WIDE,
    "volume_24h": RiskReasonCode.INSUFFICIENT_LIQUIDITY,
    "daily_loss_limit": RiskReasonCode.DAILY_LOSS_LIMIT,
    "daily_trade_count": RiskReasonCode.DAILY_TRADE_LIMIT,
    "consecutive_losses": RiskReasonCode.CONSECUTIVE_LOSSES,
    "loss_cooldown": RiskReasonCode.LOSS_COOLDOWN,
    "position_slots": RiskReasonCode.MAX_POSITIONS,
    "per_symbol_limit": RiskReasonCode.SYMBOL_POSITION_LIMIT,
    "trading_hours": RiskReasonCode.OUTSIDE_TRADING_HOURS,
    "drawdown_pause": RiskReasonCode.DRAWDOWN_PAUSE,
}


class RiskManager:
    """Stateless authoriser. All state arrives as arguments."""

    def evaluate_entry(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioSnapshot,
        quality: MarketQuality,
        settings: TradingSettings,
        *,
        now: datetime | None = None,
    ) -> RiskDecision:
        """Authorise, reduce or reject an entry. Never raises."""
        try:
            return self._evaluate_entry(proposal, portfolio, quality, settings, now=now)
        except Exception as exc:  # noqa: BLE001 - an error in risk means NO
            logger.exception(
                "risk.evaluation_failed",
                extra={"symbol": proposal.symbol, "error_type": type(exc).__name__},
            )
            return _rejected(
                f"Risk evaluation raised {type(exc).__name__}; failing closed and rejecting the trade.",
                {"risk_evaluation_completed": False},
            )

    # -- implementation ------------------------------------------------------

    def _evaluate_entry(
        self,
        proposal: TradeProposal,
        portfolio: PortfolioSnapshot,
        quality: MarketQuality,
        settings: TradingSettings,
        *,
        now: datetime | None = None,
    ) -> RiskDecision:
        now = now or datetime.now(UTC)
        rejections: list[str] = []
        warnings: list[str] = []
        reductions: list[str] = []
        checks: dict[str, bool] = {}
        reasons: list[dict[str, str]] = []
        amount = proposal.proposed_quote_amount

        def reject(code: RiskReasonCode, message: str) -> None:
            rejections.append(message)
            reasons.append({"code": code.value, "kind": "rejection", "message": message})

        def reduce(code: RiskReasonCode, message: str) -> None:
            reductions.append(message)
            reasons.append({"code": code.value, "kind": "reduction", "message": message})

        def warn(code: RiskReasonCode, message: str) -> None:
            warnings.append(message)
            reasons.append({"code": code.value, "kind": "warning", "message": message})

        def check(name: str, ok: bool, failure: str) -> None:
            checks[name] = ok
            if not ok:
                reject(_CHECK_CODES[name], failure)

        # ---- 1. hard system state -----------------------------------------
        check("emergency_stop_clear", not portfolio.emergency_stop, "Emergency stop is ACTIVE.")
        check("trading_state_ok", portfolio.trading_state_ok, "The bot is not in a state that accepts new orders.")
        check("trading_enabled", settings.trading_enabled, "Trading is disabled in runtime settings.")
        check("symbol_allowed", portfolio.symbol_allowed, f"{proposal.symbol} is not an enabled watchlist market.")

        # ---- 2. market data freshness --------------------------------------
        check(
            "market_data_fresh",
            quality.data_fresh,
            "Market data is stale: " + (" ".join(quality.stale_reasons) or "freshness could not be established."),
        )

        # ---- 3. balance knowledge ------------------------------------------
        check(
            "wallet_balance_known",
            portfolio.wallet_balance_known,
            "The wallet balance is unknown. An unknown balance is not a zero balance; refusing to trade.",
        )
        if (
            portfolio.wallet_balance_known
            and portfolio.wallet_quote_available is not None
            and amount > portfolio.wallet_quote_available
        ):
            reject(
                RiskReasonCode.INSUFFICIENT_BALANCE,
                f"Proposed {amount:,.2f} THB exceeds the {portfolio.wallet_quote_available:,.2f} THB "
                "available in the wallet."
            )
            checks["wallet_sufficient"] = False
        else:
            checks["wallet_sufficient"] = True

        # ---- 4. signal quality ---------------------------------------------
        min_score = proposal.min_score_override or settings.min_signal_score
        if proposal.signal is not None:
            ok = proposal.signal.score >= min_score
            check(
                "signal_score",
                ok,
                f"Signal score {proposal.signal.score} is below the required minimum of {min_score}.",
            )
        else:
            checks["signal_score"] = True

        # ---- 5. stop-loss validity -----------------------------------------
        stop = proposal.stop_price
        if stop is None or stop <= 0 or stop >= proposal.reference_price:
            reject(
                RiskReasonCode.STOP_INVALID,
                "No valid stop-loss below the entry price could be determined. A position "
                "without a defined exit is not permitted."
            )
            checks["stop_valid"] = False
            risk_per_unit = None
        else:
            checks["stop_valid"] = True
            risk_per_unit = proposal.reference_price - stop
            stop_distance_pct = risk_per_unit / proposal.reference_price * Decimal("100")
            if stop_distance_pct > settings.stop_loss.max_stop_distance_pct:
                reject(
                    RiskReasonCode.STOP_TOO_WIDE,
                    f"Stop distance of {stop_distance_pct:.2f}% exceeds the configured maximum of "
                    f"{settings.stop_loss.max_stop_distance_pct}%."
                )
                checks["stop_distance"] = False
            else:
                checks["stop_distance"] = True

        # ---- 6. reward / risk ----------------------------------------------
        reward_risk: Decimal | None = None
        if risk_per_unit and risk_per_unit > 0 and proposal.take_profit_price:
            reward_risk = (proposal.take_profit_price - proposal.reference_price) / risk_per_unit
            ok = reward_risk >= settings.min_reward_risk
            check(
                "reward_risk",
                ok,
                f"Reward/risk of {reward_risk:.2f} is below the required minimum of "
                f"{settings.min_reward_risk}.",
            )
        elif checks.get("stop_valid"):
            reject(
                RiskReasonCode.NO_TARGET,
                "No take-profit level was supplied, so reward/risk cannot be verified.",
            )
            checks["reward_risk"] = False

        # ---- 7. fee viability ----------------------------------------------
        fee_model = FeeModel(
            fee_rate=settings.trading_fee_rate, slippage_rate=settings.estimated_slippage_rate
        )
        if proposal.take_profit_price and proposal.reference_price > 0:
            target_move_pct = (
                (proposal.take_profit_price - proposal.reference_price)
                / proposal.reference_price
                * Decimal("100")
            )
            breakeven = fee_model.breakeven_move_pct()
            if target_move_pct <= breakeven:
                reject(
                    RiskReasonCode.TARGET_BELOW_COSTS,
                    f"The take-profit target is a {target_move_pct:.2f}% move, which does not clear "
                    f"the {breakeven:.2f}% round-trip cost of fees and slippage."
                )
                checks["target_clears_costs"] = False
            else:
                checks["target_clears_costs"] = True
                if target_move_pct < breakeven * 2:
                    warn(
                        RiskReasonCode.TARGET_BELOW_COSTS,
                        f"The target move of {target_move_pct:.2f}% is less than twice the "
                        f"{breakeven:.2f}% round-trip cost; the edge is thin."
                    )

        # ---- 8. liquidity / spread -----------------------------------------
        if quality.spread_pct is None:
            reject(
                RiskReasonCode.SPREAD_UNKNOWN,
                "The bid/ask spread is unknown; liquidity cannot be verified.",
            )
            checks["spread"] = False
        else:
            ok = quality.spread_pct <= settings.max_spread_pct
            check(
                "spread",
                ok,
                f"Spread of {quality.spread_pct:.3f}% exceeds the configured maximum of "
                f"{settings.max_spread_pct}%.",
            )

        if quality.quote_volume_24h is not None:
            ok = quality.quote_volume_24h >= settings.min_quote_volume_24h_thb
            check(
                "volume_24h",
                ok,
                f"24h volume of {quality.quote_volume_24h:,.0f} THB is below the "
                f"{settings.min_quote_volume_24h_thb:,.0f} THB minimum.",
            )

        if quality.orderbook_liquidity_thb is not None and quality.orderbook_liquidity_thb > 0:
            max_participation = (
                quality.orderbook_liquidity_thb * settings.max_orderbook_participation_pct / Decimal("100")
            )
            if amount > max_participation:
                reduce(
                    RiskReasonCode.REDUCED_ORDERBOOK,
                    f"Reduced from {amount:,.2f} to {max_participation:,.2f} THB to stay within "
                    f"{settings.max_orderbook_participation_pct}% of visible book liquidity."
                )
                amount = q_money(max_participation)

        # ---- 9. daily controls ---------------------------------------------
        daily = portfolio.daily
        check(
            "daily_loss_limit",
            not daily.daily_loss_limit_hit
            and daily.realized_net_pnl > -settings.daily_max_loss_thb,
            f"The daily loss limit of {settings.daily_max_loss_thb:,.2f} THB has been reached "
            f"(today: {daily.realized_net_pnl:,.2f} THB).",
        )
        check(
            "daily_trade_count",
            daily.trades_count < settings.max_trades_per_day,
            f"The daily trade limit of {settings.max_trades_per_day} has been reached.",
        )
        check(
            "consecutive_losses",
            daily.consecutive_losses < settings.max_consecutive_losses,
            f"{daily.consecutive_losses} consecutive losses reached the configured limit of "
            f"{settings.max_consecutive_losses}.",
        )

        if daily.last_loss_at is not None and settings.cooldown_minutes_after_loss > 0:
            last_loss = daily.last_loss_at
            if last_loss.tzinfo is None:
                last_loss = last_loss.replace(tzinfo=UTC)
            cooldown_until = last_loss + timedelta(minutes=settings.cooldown_minutes_after_loss)
            ok = now >= cooldown_until
            check(
                "loss_cooldown",
                ok,
                f"Still in the post-loss cooldown until {cooldown_until.isoformat()} "
                f"({settings.cooldown_minutes_after_loss} minutes).",
            )

        # Profit protection: stop adding risk once a real floor is being held.
        pp = settings.profit_protection
        if (
            pp.enabled
            and pp.halt_new_entries_below_floor
            and daily.protected_floor is not None
            and daily.realized_net_pnl <= daily.protected_floor
        ):
            reject(
                RiskReasonCode.PROFIT_PROTECTION,
                f"Profit protection is holding a floor of {daily.protected_floor:,.2f} THB and "
                f"today's realised P&L is {daily.realized_net_pnl:,.2f} THB; no new risk is taken."
            )
            checks["profit_protection"] = False
        else:
            checks["profit_protection"] = True

        if daily.milestone_reached:
            if settings.stop_trading_after_milestone:
                reject(
                    RiskReasonCode.MILESTONE_POLICY,
                    "The daily milestone has been reached and 'stop trading after milestone' is enabled.",
                )
                checks["milestone_policy"] = False
            else:
                warn(
                    RiskReasonCode.MILESTONE_POLICY,
                    "The daily milestone has already been reached. This trade must stand on its own "
                    "merit; the milestone is not a reason to trade or to stop."
                )

        # ---- 9b. account drawdown (high-water mark) -------------------------
        if portfolio.drawdown is not None:
            check("drawdown_pause", not portfolio.drawdown.paused, portfolio.drawdown.reason)

        # ---- 9c. hard vetoes (BTC crash, pump, resistance) ------------------
        for gate in quality.gates:
            name = f"gate_{(gate.code.value if gate.code else 'unknown').lower()}"
            checks[name] = gate.ok
            if not gate.ok:
                reject(gate.code or RiskReasonCode.RISK_EVALUATION_ERROR, gate.message)
        for gate in quality.advisory_gates:
            if not gate.ok:
                warn(
                    gate.code or RiskReasonCode.RISK_EVALUATION_ERROR,
                    f"Advisory (not enforced for this policy): would have been vetoed — {gate.message}",
                )

        # ---- 10. exposure and concurrency ----------------------------------
        check(
            "position_slots",
            portfolio.open_position_count < settings.max_simultaneous_positions,
            f"{portfolio.open_position_count} positions are already open "
            f"(limit {settings.max_simultaneous_positions}).",
        )
        check(
            "per_symbol_limit",
            portfolio.positions_for_symbol < settings.max_positions_per_symbol,
            f"{proposal.symbol} already has {portfolio.positions_for_symbol} open position(s) "
            f"(limit {settings.max_positions_per_symbol}).",
        )

        exposure_cap = settings.max_portfolio_exposure_thb
        if portfolio.gross_exposure + amount > exposure_cap:
            headroom = max(ZERO, exposure_cap - portfolio.gross_exposure)
            if headroom < settings.min_position_thb:
                reject(
                    RiskReasonCode.EXPOSURE_CAP,
                    f"Portfolio exposure of {portfolio.gross_exposure:,.2f} THB leaves only "
                    f"{headroom:,.2f} THB of headroom under the {exposure_cap:,.2f} THB cap, "
                    f"which is below the {settings.min_position_thb:,.2f} THB minimum position."
                )
                checks["portfolio_exposure"] = False
            else:
                reduce(
                    RiskReasonCode.REDUCED_EXPOSURE,
                    f"Reduced from {amount:,.2f} to {headroom:,.2f} THB to respect the "
                    f"{exposure_cap:,.2f} THB portfolio exposure cap."
                )
                amount = q_money(headroom)
                checks["portfolio_exposure"] = True
        else:
            checks["portfolio_exposure"] = True

        # ---- 11. bot allocation ceiling ------------------------------------
        remaining = portfolio.remaining_allocation
        if amount > remaining:
            if remaining < settings.min_position_thb:
                reject(
                    RiskReasonCode.ALLOCATION_EXHAUSTED,
                    f"Only {remaining:,.2f} THB of the {portfolio.allocated_capital:,.2f} THB bot "
                    f"allocation remains, below the {settings.min_position_thb:,.2f} THB minimum."
                )
                checks["bot_allocation"] = False
            else:
                reduce(
                    RiskReasonCode.REDUCED_ALLOCATION,
                    f"Reduced from {amount:,.2f} to {remaining:,.2f} THB of remaining bot allocation.",
                )
                amount = q_money(remaining)
                checks["bot_allocation"] = True
        else:
            checks["bot_allocation"] = True

        # ---- 12. per-trade risk budget -------------------------------------
        # Drawdown protection scales the budget down (never up). When no
        # drawdown assessment is supplied the budget is exactly as before.
        dd = portfolio.drawdown
        dd_multiplier = Decimal("1")
        if dd is not None and not dd.paused:
            dd_multiplier = min(Decimal("1"), dd.multiplier)
        if proposal.risk_budget_thb is not None:
            # Adaptive sizing already applied every (<= 1) multiplier; it can
            # never exceed the configured per-trade maximum.
            risk_budget = min(proposal.risk_budget_thb, settings.max_risk_per_trade_thb)
        else:
            risk_budget = q_money(settings.max_risk_per_trade_thb * dd_multiplier)

        # Fee/slippage/spread-inclusive loss per THB of notional at the stop.
        loss_fraction: Decimal | None = proposal.loss_fraction
        cost_model = None
        if stop is not None and 0 < stop < proposal.reference_price and quality.spread_pct is not None:
            cost_model = loss_model(
                reference=proposal.reference_price,
                stop=stop,
                fee_rate=settings.trading_fee_rate,
                slippage_rate=settings.estimated_slippage_rate,
                stop_slippage_multiplier=settings.stop_slippage_multiplier,
                spread_pct=quality.spread_pct,
            )
            if loss_fraction is None:
                loss_fraction = cost_model.loss_fraction
        enforce_costs = (
            proposal.policy_mode is not PolicyMode.LEGACY or settings.legacy_fee_inclusive_risk
        )
        if enforce_costs and loss_fraction is None and checks.get("stop_valid"):
            reject(
                RiskReasonCode.RISK_EVALUATION_ERROR,
                "The fee-inclusive expected loss could not be computed; refusing to size blind.",
            )

        risk_amount: Decimal | None = None
        if risk_per_unit and risk_per_unit > 0 and proposal.reference_price > 0:
            stop_fraction = risk_per_unit / proposal.reference_price
            if enforce_costs and loss_fraction is not None:
                stop_fraction = loss_fraction
            risk_amount = q_money(amount * stop_fraction)
            budget = risk_budget
            if risk_amount > budget:
                allowed_amount = (
                    floor_thb(budget / stop_fraction) if enforce_costs else q_money(budget / stop_fraction)
                )
                if allowed_amount < settings.min_position_thb:
                    reject(
                        RiskReasonCode.RISK_BUDGET,
                        f"Respecting the {budget:,.2f} THB per-trade risk budget would require a "
                        f"{allowed_amount:,.2f} THB position, below the "
                        f"{settings.min_position_thb:,.2f} THB minimum."
                    )
                    checks["risk_per_trade"] = False
                else:
                    if dd_multiplier < 1:
                        reduce(
                            RiskReasonCode.REDUCED_DRAWDOWN,
                            f"Reduced from {amount:,.2f} to {allowed_amount:,.2f} THB to keep risk "
                            f"within the {budget:,.2f} THB per-trade budget "
                            f"(drawdown tier {dd.tier_index}: risk x{dd_multiplier}).",
                        )
                    else:
                        reduce(
                            RiskReasonCode.REDUCED_RISK_BUDGET,
                            f"Reduced from {amount:,.2f} to {allowed_amount:,.2f} THB to keep risk "
                            f"within the {budget:,.2f} THB per-trade budget.",
                        )
                    amount = allowed_amount
                    risk_amount = q_money(amount * stop_fraction)
                    checks["risk_per_trade"] = True
            else:
                checks["risk_per_trade"] = True

        # The remaining daily loss budget also caps a single trade's risk.
        remaining_daily_budget = settings.daily_max_loss_thb + min(ZERO, daily.realized_net_pnl)
        if risk_amount is not None and risk_amount > remaining_daily_budget:
            reject(
                RiskReasonCode.DAILY_RISK_BUDGET,
                f"This trade risks {risk_amount:,.2f} THB but only {remaining_daily_budget:,.2f} THB "
                "of the daily loss budget remains."
            )
            checks["daily_risk_budget"] = False
        else:
            checks["daily_risk_budget"] = True

        # ---- 13. size sanity -----------------------------------------------
        if amount < settings.min_position_thb:
            reject(
                RiskReasonCode.BELOW_MIN_POSITION,
                f"The final size of {amount:,.2f} THB is below the "
                f"{settings.min_position_thb:,.2f} THB minimum position."
            )
            checks["min_position"] = False
        else:
            checks["min_position"] = True

        ceiling = proposal.max_position_override or settings.max_position_thb
        if amount > ceiling:
            reduce(
                RiskReasonCode.REDUCED_MAX_POSITION,
                f"Reduced from {amount:,.2f} to {ceiling:,.2f} THB (maximum position size).",
            )
            amount = ceiling

        # ---- 14. trading hours ---------------------------------------------
        hours = settings.trading_hours
        if hours.enabled:
            ok, why = self._within_trading_hours(now, settings)
            check("trading_hours", ok, why)

        approved = not rejections
        final_amount = q_money(amount) if approved else ZERO
        expected_loss = fees_est = slip_est = None
        if cost_model is not None:
            qty_est = amount / cost_model.entry_fill
            expected_loss = q_money(qty_est * cost_model.loss_per_unit)
            fees_est = q_money(qty_est * cost_model.fee_per_unit)
            slip_est = q_money(qty_est * cost_model.slippage_per_unit)
        decision = RiskDecision(
            approved=approved,
            approved_quote_amount=final_amount,
            rejections=rejections,
            warnings=warnings,
            reductions=reductions,
            checks=checks,
            stop_price=stop,
            take_profit_price=proposal.take_profit_price,
            reward_risk=reward_risk,
            risk_amount_thb=risk_amount,
            reasons=reasons,
            drawdown=portfolio.drawdown,
            risk_budget_thb=risk_budget,
            expected_max_loss_thb=expected_loss,
            estimated_fees_thb=fees_est,
            estimated_slippage_thb=slip_est,
            fee_inclusive_enforced=enforce_costs,
        )
        logger.info(
            "risk.decision",
            extra={
                "symbol": proposal.symbol,
                "approved": approved,
                "amount": str(decision.approved_quote_amount),
                "rejection_count": len(rejections),
            },
        )
        return decision

    @staticmethod
    def _within_trading_hours(now: datetime, settings: TradingSettings) -> tuple[bool, str]:
        hours = settings.trading_hours
        try:
            from zoneinfo import ZoneInfo

            local = now.astimezone(ZoneInfo(hours.timezone))
        except Exception:  # noqa: BLE001 - a bad timezone must not authorise trading
            return False, f"Trading-hours timezone '{hours.timezone}' is invalid; failing closed."

        if not hours.trade_on_weekends and local.weekday() >= 5:
            return False, f"Weekend trading is disabled (local day: {local.strftime('%A')})."

        hour = local.hour
        if hours.start_hour <= hours.end_hour:
            ok = hours.start_hour <= hour <= hours.end_hour
        else:  # window wraps past midnight
            ok = hour >= hours.start_hour or hour <= hours.end_hour
        return ok, (
            f"Local time {local.strftime('%H:%M %Z')} is outside the configured trading window "
            f"{hours.start_hour:02d}:00-{hours.end_hour:02d}:59."
        )

    # -- exits ---------------------------------------------------------------

    def evaluate_exit(
        self, *, position_base_qty: Decimal, requested_base_qty: Decimal, symbol: str
    ) -> RiskDecision:
        """Authorise a sell.

        Exits reduce risk, so the policy is permissive — with one absolute rule:
        never sell more than the position actually holds. That rule is what
        prevents a double-sell from turning into an unintended short or a
        rejected order that leaves the position untracked.
        """
        rejections: list[str] = []
        checks: dict[str, bool] = {}

        checks["position_has_quantity"] = position_base_qty > 0
        if position_base_qty <= 0:
            rejections.append(f"{symbol} has no open quantity to sell.")

        checks["not_overselling"] = requested_base_qty <= position_base_qty
        if requested_base_qty > position_base_qty:
            rejections.append(
                f"Requested sale of {requested_base_qty} exceeds the {position_base_qty} held "
                f"in the {symbol} position. Refusing to sell more than is owned."
            )

        checks["positive_quantity"] = requested_base_qty > 0
        if requested_base_qty <= 0:
            rejections.append("Sell quantity must be greater than zero.")

        return RiskDecision(
            approved=not rejections,
            approved_quote_amount=ZERO,
            rejections=rejections,
            checks=checks,
        )


risk_manager = RiskManager()


def audit_decision(session: Any, proposal: TradeProposal, decision: RiskDecision) -> None:
    """Persist a risk outcome. Every approval and rejection is auditable."""
    from app.services import audit

    audit.record(
        session,
        AuditEvent.RISK_APPROVED if decision.approved else AuditEvent.RISK_REJECTED,
        (
            f"Risk APPROVED {proposal.symbol} for {decision.approved_quote_amount:,.2f} THB."
            if decision.approved
            else f"Risk REJECTED {proposal.symbol}: " + " | ".join(decision.rejections)
        ),
        actor="system:risk_manager",
        severity=Severity.INFO if decision.approved else Severity.WARNING,
        mode=proposal.mode.value,
        symbol=proposal.symbol,
        data=decision.to_dict(),
    )
