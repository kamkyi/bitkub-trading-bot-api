"""Adaptive exits: profit protection, trailing, jumps, reversals, gaps — exact values.

Profile AUTO_NORMAL: lock at 1R (stop -> entry + 0.7% costs), 33% partial once at
1.5R, trailing from 2R at 2.5 x ATR (capped 8% below the high).
Entry 100, initial stop 98 => R = 2.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import pytest

from app.core.enums import ExitReason, ExitStage, PolicyMode, VolatilityRegime
from app.schemas.trading_settings import TradingSettings
from app.services.risk_policy.exits import ExitInputs, evaluate, ratchet
from app.services.risk_policy.policy import profile_for

D = Decimal
AUTO_PROFILE = profile_for(PolicyMode.AUTO, VolatilityRegime.NORMAL, TradingSettings())
# A frozen v1 position must keep its original R/ATR behavior after deployment.
PROFILE = replace(
    AUTO_PROFILE,
    partial_enabled=True,
    net_profit_trigger_pct=None,
    net_profit_floor_pct=None,
    trail_drawdown_pct=None,
)
COST = D("0.007")
LOCK = D("100.700")  # 100 x 1.007


def step(price, *, stop=D("98"), high=None, stage=ExitStage.INITIAL_RISK, partial=False,
         atr=D("1"), trend=True):
    return evaluate(
        ExitInputs(entry=D("100"), initial_stop=D("98"), current_stop=stop, highest_price=high,
                   stage=stage, partial_done=partial, price=D(str(price)), atr=atr, trend_ok=trend,
                   round_trip_cost_rate=COST),
        PROFILE,
    )


def walk(prices, **kw):
    """Feed a price path through the state machine like consecutive ticks."""
    stop, high, stage, partial = D("98"), None, ExitStage.INITIAL_RISK, False
    decisions = []
    for p in prices:
        d = step(p, stop=stop, high=high, stage=stage, partial=partial, **kw)
        decisions.append(d)
        stop, high, stage = d.stop, d.highest_price, d.stage
        if d.action == "PARTIAL":
            partial = True
        if d.action == "FULL":
            break
    return decisions


def test_gradual_rise():
    d = walk([101, 102, 103, 104])
    assert (d[0].stage, d[0].stop, d[0].action) == (ExitStage.INITIAL_RISK, D("98"), None)
    assert (d[1].stage, d[1].stop) == (ExitStage.PROFIT_PROTECTION, LOCK)           # 1R
    assert (d[2].action, d[2].fraction) == ("PARTIAL", D("0.33"))                    # 1.5R, once
    assert (d[3].stage, d[3].stop) == (ExitStage.TRAILING, D("101.5"))              # 104 - 2.5 x 1


def test_jump_from_2pct_to_10pct_is_one_transition_and_one_action():
    d = step(110, stop=D("98"), high=D("102"), stage=ExitStage.INITIAL_RISK)
    assert d.stage is ExitStage.TRAILING
    assert d.stage_changes == [("INITIAL_RISK", "PROFIT_PROTECTION"), ("PROFIT_PROTECTION", "TRAILING")]
    assert d.stop == D("107.5")                     # 110 - 2.5 x ATR, above the lock
    assert d.action == "PARTIAL"                    # a single action, not a ladder of exits
    again = step(110, stop=d.stop, high=d.highest_price, stage=d.stage, partial=True)
    assert again.action is None and again.stage_changes == []   # no duplicate partial


def test_strong_trend_keeps_running_and_ratchets():
    d = walk([104, 106, 108, 112, 118, 125])
    assert all(x.action != "FULL" for x in d)
    stops = [x.stop for x in d]
    assert stops == sorted(stops)
    assert d[-1].stop == D("122.5")                 # 125 - 2.5


def test_rise_then_sharp_reversal_exits_on_trailing_stop():
    d = walk([104, 110, 106])
    assert d[-1].action == "FULL" and d[-1].reason is ExitReason.TRAILING_STOP
    assert d[-1].stop == D("107.5")


def test_stop_never_loosens_when_atr_expands():
    first = step(110, stop=D("98"), high=D("110"), stage=ExitStage.TRAILING, partial=True, atr=D("1"))
    assert first.stop == D("107.5")
    wider = step(109, stop=first.stop, high=first.highest_price, stage=first.stage, partial=True, atr=D("4"))
    assert wider.stop == D("107.5")                 # 110 - 10 = 100 would loosen; refused
    assert wider.stop_changed is False


def test_ratchet_helper():
    assert ratchet(D("5"), D("4"), None, D("3")) == D("5")
    assert ratchet(D("5"), D("6")) == D("6")
    assert ratchet(None, D("2")) == D("2")


def test_gap_through_stop_exits_at_market():
    d = step(90, stop=D("98"))
    assert d.action == "FULL" and d.reason is ExitReason.STOP_LOSS
    assert any("gapped" in e for e in d.explanation)


def test_stop_hit_after_protection_is_labelled_trailing():
    d = step(100.5, stop=LOCK, high=D("102.5"), stage=ExitStage.PROFIT_PROTECTION)
    assert d.action == "FULL" and d.reason is ExitReason.TRAILING_STOP


def test_trend_invalidation_exits_only_while_trailing():
    trailing = step(108, stop=D("107"), high=D("110"), stage=ExitStage.TRAILING, partial=True, trend=False)
    assert trailing.action == "FULL" and trailing.reason is ExitReason.STRATEGY_EXIT
    early = step(101, stop=D("98"), stage=ExitStage.INITIAL_RISK, trend=False)
    assert early.action is None


def test_unknown_trend_never_forces_an_exit():
    d = step(108, stop=D("107"), high=D("110"), stage=ExitStage.TRAILING, partial=True, trend=None)
    assert d.action is None


def test_missing_atr_uses_the_percent_cap_without_loosening():
    d = step(110, stop=D("98"), high=D("110"), stage=ExitStage.INITIAL_RISK, partial=True, atr=None)
    assert d.stage is ExitStage.TRAILING
    assert d.stop == D("101.2")                     # 110 x (1 - 8%), above the 100.7 lock
    assert any("ATR unavailable" in e for e in d.explanation)


def test_partial_happens_at_most_once():
    d = walk([103, 103.5, 103.2])
    assert [x.action for x in d].count("PARTIAL") == 1


def test_stage_never_goes_backwards():
    d = step(101, stop=D("107.5"), high=D("110"), stage=ExitStage.TRAILING, partial=True)
    assert d.stage is ExitStage.TRAILING


def test_invalid_initial_risk_freezes_stages_but_stop_still_works():
    frozen = evaluate(
        ExitInputs(entry=D("100"), initial_stop=D("100"), current_stop=D("99"), highest_price=None,
                   stage=ExitStage.INITIAL_RISK, partial_done=False, price=D("98.5"), atr=D("1"),
                   trend_ok=True, round_trip_cost_rate=COST),
        PROFILE,
    )
    assert frozen.action == "FULL"
    assert frozen.stage_changes == []


@pytest.mark.parametrize("price", ["100.2", "101.9"])
def test_below_one_r_nothing_changes(price):
    d = step(price)
    assert d.stop == D("98") and d.stage is ExitStage.INITIAL_RISK and d.action is None


def auto_step(price, *, stop=D("98"), high=None, stage=ExitStage.INITIAL_RISK, trend=True):
    return evaluate(
        ExitInputs(
            entry=D("100"), initial_stop=D("98"), current_stop=stop,
            highest_price=high, stage=stage, partial_done=False,
            price=D(str(price)), atr=D("1"), trend_ok=trend,
            round_trip_cost_rate=COST,
        ),
        AUTO_PROFILE,
    )


def test_auto_v2_uses_net_threshold_and_floor_after_costs():
    below = auto_step("101.399")
    assert below.stage is ExitStage.INITIAL_RISK and below.stop == D("98")

    triggered = auto_step("101.4")
    assert triggered.stage is ExitStage.TRAILING
    assert triggered.stop == D("101.300")  # 0.7% costs + 0.6% protected net
    assert triggered.action is None
    assert triggered.stage_changes == [("INITIAL_RISK", "TRAILING")]

    reversal = auto_step(
        "101.29", stop=triggered.stop, high=triggered.highest_price,
        stage=triggered.stage,
    )
    assert reversal.action == "FULL"
    assert reversal.reason is ExitReason.TRAILING_STOP


def test_auto_v2_peak_at_nine_percent_exits_near_eight_percent():
    peak = auto_step("109")
    assert peak.stop == D("108.0")
    assert peak.action is None

    pullback = auto_step("108", stop=peak.stop, high=peak.highest_price, stage=peak.stage)
    assert pullback.action == "FULL"
    assert pullback.reason is ExitReason.TRAILING_STOP


def test_auto_v2_has_no_fixed_take_profit_or_partial_exit():
    winner = auto_step("125")
    assert winner.stop == D("124.0")
    assert winner.action is None
    assert AUTO_PROFILE.partial_enabled is False
