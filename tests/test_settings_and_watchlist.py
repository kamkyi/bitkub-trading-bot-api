"""Dynamic configuration: validation, versioning and watchlist management."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.core.errors import NotFoundError, ValidationError
from app.db.models import BotSettings, Market, WatchlistItem
from app.schemas.trading_settings import TradingSettings
from app.services import settings_service, watchlist_service

# --- settings model validation ------------------------------------------------


def test_defaults_are_valid():
    TradingSettings()


@pytest.mark.parametrize(
    "payload",
    [
        {"min_position_thb": Decimal("20000")},                 # min > max
        {"default_position_thb": Decimal("20000")},             # default > max
        {"max_position_thb": Decimal("60000")},                 # position > capital
        {"allocated_capital_thb": Decimal("0")},                # non-positive
        {"max_risk_per_trade_pct": Decimal("50")},              # single trade > daily loss
        {"max_portfolio_exposure_pct": Decimal("150")},         # >100%
        {"min_signal_score": 150},                              # out of range
        {"watch_score_threshold": 99, "min_signal_score": 80},  # watch above entry
        {"trading_fee_rate": Decimal("0.5")},                   # absurd fee
        {"max_simultaneous_positions": 0},                      # must be >= 1
    ],
)
def test_invalid_settings_are_rejected(payload):
    with pytest.raises(PydanticValidationError):
        TradingSettings(**payload)


def test_single_trade_risk_must_fit_inside_the_daily_loss_budget():
    with pytest.raises(PydanticValidationError, match="daily_max_loss"):
        TradingSettings(
            allocated_capital_thb=Decimal("50000"),
            max_risk_per_trade_pct=Decimal("5"),   # 2,500 THB
            daily_max_loss_thb=Decimal("500"),
        )


def test_signal_weighted_tiers_are_sorted_descending():
    settings = TradingSettings()
    scores = [t.min_score for t in settings.signal_weighted_tiers]
    assert scores == sorted(scores, reverse=True)


def test_derived_values():
    settings = TradingSettings(
        allocated_capital_thb=Decimal("50000"),
        max_risk_per_trade_pct=Decimal("1"),
        max_portfolio_exposure_pct=Decimal("60"),
    )
    assert settings.max_risk_per_trade_thb == Decimal("500.00")
    assert settings.max_portfolio_exposure_thb == Decimal("30000.00")


def test_settings_round_trip_through_storage():
    original = TradingSettings(min_signal_score=88)
    restored = TradingSettings.from_storage(original.to_storage())
    assert restored.min_signal_score == 88
    assert restored.max_position_thb == original.max_position_thb


# --- settings service ---------------------------------------------------------


def test_initialisation_creates_version_one(db, session_factory):
    row = settings_service.ensure_initialised(db)
    db.commit()
    assert row.version == 1
    assert row.is_active is True
    # Trading always starts switched off.
    assert settings_service.load(db).trading_enabled is False


def test_initialisation_is_idempotent(db, session_factory):
    settings_service.ensure_initialised(db)
    settings_service.ensure_initialised(db)
    db.commit()
    assert db.query(BotSettings).count() == 1


def test_save_creates_a_new_version_and_deactivates_the_old(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    row, validated = settings_service.save(db, {"min_signal_score": 88}, actor="tester")
    db.commit()

    assert row.version == 2
    assert validated.min_signal_score == 88
    versions = {r.version: r.is_active for r in db.query(BotSettings).all()}
    assert versions == {1: False, 2: True}


def test_save_merges_partial_updates(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    before = settings_service.load(db)
    settings_service.save(db, {"min_signal_score": 91}, actor="tester")
    db.commit()
    after = settings_service.load(db)
    assert after.min_signal_score == 91
    assert after.max_position_thb == before.max_position_thb  # untouched


def test_save_merges_nested_objects(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    settings_service.save(db, {"stop_loss": {"percent": "2.5"}}, actor="tester")
    db.commit()
    loaded = settings_service.load(db)
    assert loaded.stop_loss.percent == Decimal("2.5")
    assert loaded.stop_loss.atr_multiplier == Decimal("1.8")  # sibling preserved


def test_recommended_patch_preserves_capital_and_enforces_net_profit_rules():
    current = TradingSettings(
        allocated_capital_thb=Decimal("50000"),
        max_bot_capital_thb=Decimal("50000"),
        paper_initial_balance_thb=Decimal("50000"),
        trading_enabled=True,
    )
    patch = settings_service.recommended_patch(current, live_allowed=False)
    merged = current.to_storage()
    settings_service._deep_merge(merged, patch)
    recommended = TradingSettings.model_validate(merged)

    assert "allocated_capital_thb" not in patch
    assert "trading_enabled" not in patch
    assert recommended.trading_enabled is True
    assert recommended.paper_policy.value == "AUTO"
    assert recommended.live_policy.value == "LEGACY"
    assert recommended.max_risk_per_trade_pct == Decimal("0.5")
    assert recommended.take_profit.enabled is False
    assert recommended.trailing_stop.activation_pct == Decimal("1.4000")
    assert recommended.trailing_stop.profit_floor_pct == Decimal("0.6")


def test_invalid_save_is_rejected_and_does_not_persist(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    with pytest.raises(ValidationError):
        settings_service.save(db, {"max_position_thb": "999999"}, actor="tester")
    db.rollback()
    assert db.query(BotSettings).count() == 1


def test_no_op_save_does_not_create_a_version(db, session_factory):
    settings_service.ensure_initialised(db)
    db.commit()
    current = settings_service.load(db)
    settings_service.save(db, {"min_signal_score": current.min_signal_score}, actor="tester")
    db.commit()
    assert db.query(BotSettings).count() == 1


def test_settings_changes_are_audited(db, session_factory):
    from app.db.models import AuditLog

    settings_service.ensure_initialised(db)
    db.commit()
    settings_service.save(db, {"min_signal_score": 84}, actor="alice")
    db.commit()
    entries = db.query(AuditLog).filter(AuditLog.event_type == "CONFIG_CHANGED").all()
    assert any(e.actor == "alice" for e in entries)


def test_corrupt_stored_settings_fail_closed(db, session_factory):
    """Unparseable stored settings must disable trading, not crash or guess."""
    settings_service.ensure_initialised(db)
    db.commit()
    row = settings_service.get_active_row(db)
    row.data = {"nonsense": True}
    row.version = 999
    db.commit()
    settings_service.invalidate_cache()

    loaded = settings_service.load(db)
    assert loaded.trading_enabled is False


# --- watchlist ----------------------------------------------------------------


@pytest.fixture
def catalogue(db, session_factory):
    for symbol in ("BTC_THB", "ETH_THB", "SOL_THB", "DELISTED_THB"):
        base, quote = symbol.split("_")
        db.add(
            Market(
                symbol=symbol, base_asset=base, quote_asset=quote,
                status="inactive" if symbol == "DELISTED_THB" else "active",
            )
        )
    db.commit()


def test_seed_creates_defaults_once(db, session_factory):
    created = watchlist_service.seed_defaults(db)
    db.commit()
    assert created == 7
    assert watchlist_service.seed_defaults(db) == 0


def test_add_normalises_the_symbol(db, session_factory, catalogue):
    item = watchlist_service.add_item(db, {"symbol": "thb_btc"}, actor="tester")
    db.commit()
    assert item.symbol == "BTC_THB"


def test_add_rejects_an_unlisted_symbol(db, session_factory, catalogue):
    with pytest.raises(ValidationError, match="not listed on the exchange"):
        watchlist_service.add_item(db, {"symbol": "NOTREAL_THB"}, actor="tester")


def test_add_rejects_an_inactive_market(db, session_factory, catalogue):
    with pytest.raises(ValidationError, match="not tradable"):
        watchlist_service.add_item(db, {"symbol": "DELISTED_THB"}, actor="tester")


def test_add_rejects_a_duplicate(db, session_factory, catalogue):
    watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")
    db.commit()
    with pytest.raises(ValidationError, match="already on the watchlist"):
        watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")


def test_add_rejects_garbage(db, session_factory, catalogue):
    with pytest.raises(ValidationError):
        watchlist_service.add_item(db, {"symbol": "!!!"}, actor="tester")


def test_watchlist_size_is_bounded(db, session_factory, monkeypatch, catalogue):
    monkeypatch.setattr(watchlist_service, "MAX_WATCHLIST_SIZE", 1)
    watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")
    db.commit()
    with pytest.raises(ValidationError, match="limited to"):
        watchlist_service.add_item(db, {"symbol": "ETH_THB"}, actor="tester")


def test_overrides_are_validated(db, session_factory, catalogue):
    with pytest.raises(ValidationError):
        watchlist_service.add_item(
            db, {"symbol": "BTC_THB", "min_score_override": 500}, actor="tester"
        )
    db.rollback()
    with pytest.raises(ValidationError):
        watchlist_service.add_item(
            db, {"symbol": "BTC_THB", "max_position_thb_override": Decimal("-5")}, actor="tester"
        )
    db.rollback()
    with pytest.raises(ValidationError, match="Unknown strategy"):
        watchlist_service.add_item(
            db, {"symbol": "BTC_THB", "strategy_name": "not_a_strategy"}, actor="tester"
        )


def test_disable_and_pause_remove_a_market_from_scanning(db, session_factory, catalogue):
    item = watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")
    db.commit()
    assert item.is_active is True

    watchlist_service.update_item(db, item.id, {"enabled": False}, actor="tester")
    db.commit()
    assert item.is_active is False

    watchlist_service.update_item(db, item.id, {"enabled": True}, actor="tester")
    watchlist_service.pause_item(db, item.id, 60, actor="tester")
    db.commit()
    assert item.paused is True
    assert item.is_active is False
    assert "BTC_THB" not in watchlist_service.active_symbols(db)


def test_unpause_restores_scanning(db, session_factory, catalogue):
    item = watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")
    watchlist_service.pause_item(db, item.id, 60, actor="tester")
    watchlist_service.pause_item(db, item.id, 0, actor="tester")
    db.commit()
    assert item.is_active is True


def test_remove_deletes_the_item(db, session_factory, catalogue):
    item = watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="tester")
    db.commit()
    watchlist_service.remove_item(db, item.id, actor="tester")
    db.commit()
    assert db.query(WatchlistItem).count() == 0


def test_remove_unknown_item_raises(db, session_factory):
    with pytest.raises(NotFoundError):
        watchlist_service.remove_item(db, 999, actor="tester")


def test_priority_orders_the_list(db, session_factory, catalogue):
    watchlist_service.add_item(db, {"symbol": "BTC_THB", "priority": 50}, actor="t")
    watchlist_service.add_item(db, {"symbol": "ETH_THB", "priority": 10}, actor="t")
    db.commit()
    assert [i.symbol for i in watchlist_service.list_items(db)] == ["ETH_THB", "BTC_THB"]


def test_watchlist_supports_a_single_market_and_many(db, session_factory, catalogue):
    watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="t")
    db.commit()
    assert len(watchlist_service.active_symbols(db)) == 1
    for symbol in ("ETH_THB", "SOL_THB"):
        watchlist_service.add_item(db, {"symbol": symbol}, actor="t")
    db.commit()
    assert len(watchlist_service.active_symbols(db)) == 3


def test_market_search_flags_watched_symbols(db, session_factory, catalogue):
    watchlist_service.add_item(db, {"symbol": "BTC_THB"}, actor="t")
    db.commit()
    results = watchlist_service.search_markets(db, "BTC")
    assert results and results[0]["symbol"] == "BTC_THB"
    assert results[0]["on_watchlist"] is True
