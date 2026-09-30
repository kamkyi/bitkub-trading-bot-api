"""Portfolio equity: cash + holdings, cost basis, fees, partial exits, freshness.

Deterministic Decimal values throughout. Exits go through the real
``book_exit_fill`` so realized P&L comes from the same arithmetic as trading.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings as env
from app.core.enums import ExitReason, TradingMode
from app.db.models import PaperBalance, Position, User
from app.services import equity, portfolio, settings_service
from app.services.order_manager import book_exit_fill

D = Decimal
NOW = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)
PAPER = TradingMode.PAPER


def fresh(price: str) -> portfolio.PriceQuote:
    return portfolio.PriceQuote(D(price), NOW - timedelta(seconds=2))


@pytest.fixture(autouse=True)
def tracked_equity(db, settings):
    # Production seeds risk state on the engine's first tick, before any trade.
    equity.ensure_state(db, TradingMode.PAPER, settings)
    equity.ensure_state(db, TradingMode.LIVE, settings)
    db.flush()


def open_position(db, symbol, *, qty, price, fee="0", mode=PAPER) -> Position:
    qty, price = D(qty), D(price)
    position = Position(
        symbol=symbol, mode=mode.value, status="OPEN",
        base_qty=qty, initial_base_qty=qty, avg_entry_price=price,
        cost_basis=qty * price, entry_fees=D(fee),
        initial_stop_price=price * D("0.95"), opened_at=NOW - timedelta(hours=1),
    )
    db.add(position)
    db.flush()
    return position


def build(db, settings, *, cash, quotes, mode=PAPER, fallback=None):
    return portfolio.build(
        db, mode, settings, cash=D(cash) if cash is not None else None,
        quotes=quotes, now=NOW, fallback=fallback,
    )


def by_symbol(result):
    return {p["symbol"]: p for p in result["positions"]}


# --- totals ---------------------------------------------------------------------


def test_no_open_positions(db, settings):
    r = build(db, settings, cash="50000", quotes={})
    assert r["total_equity"] == "50000.00"
    assert r["holdings_value"] == "0.00" and r["invested"] == "0.00"
    assert (r["unrealized_pnl"], r["realized_pnl"], r["total_pnl"]) == ("0.00", "0.00", "0.00")
    assert r["total_pnl_pct"] == "0.00"
    assert r["positions"] == []


def test_one_profitable_position(db, settings):
    open_position(db, "LINK_THB", qty="100", price="100")
    r = build(db, settings, cash="40000", quotes={"LINK_THB": fresh("108")})
    p = by_symbol(r)["LINK_THB"]
    assert (p["invested"], p["market_value"], p["unrealized_pnl"], p["unrealized_pct"]) == (
        "10000.00", "10800.00", "800.00", "8.00"
    )
    assert p["outcome"] == "PROFIT"
    assert r["total_equity"] == "50800.00"
    assert r["total_pnl"] == "800.00" and r["total_pnl_pct"] == "1.60"


def test_one_losing_position(db, settings):
    open_position(db, "ETH_THB", qty="100", price="90")
    r = build(db, settings, cash="41000", quotes={"ETH_THB": fresh("86")})
    p = by_symbol(r)["ETH_THB"]
    assert (p["unrealized_pnl"], p["unrealized_pct"], p["outcome"]) == ("-400.00", "-4.44", "LOSS")
    assert r["total_equity"] == "49600.00"
    assert r["total_pnl"] == "-400.00" and r["total_pnl_pct"] == "-0.80"


def test_multiple_mixed_positions_match_the_worked_example(db, settings):
    # Cash 16,000; LINK +800, PENDLE +300, ETH -400, SOL -200.
    for symbol, cost in (("LINK_THB", "100"), ("PENDLE_THB", "80"), ("ETH_THB", "90"), ("SOL_THB", "70")):
        open_position(db, symbol, qty="100", price=cost)
    quotes = {
        "LINK_THB": fresh("108"), "PENDLE_THB": fresh("83"),
        "ETH_THB": fresh("86"), "SOL_THB": fresh("68"),
    }
    r = build(db, settings, cash="16000", quotes=quotes)
    assert r["invested"] == "34000.00"
    assert r["holdings_value"] == "34500.00"
    assert r["total_equity"] == "50500.00"
    assert r["unrealized_pnl"] == "500.00"
    assert r["total_pnl"] == "500.00" and r["total_pnl_pct"] == "1.00"
    assert r["capital_base"] == "50000.00"
    assert r["counts"] == {"PROFIT": 2, "LOSS": 2, "FLAT": 0, "UNKNOWN": 0}


def test_profit_and_loss_filters_use_unrealized_sign(db, settings):
    open_position(db, "LINK_THB", qty="10", price="100")
    open_position(db, "ETH_THB", qty="10", price="100")
    r = build(db, settings, cash="0", quotes={"LINK_THB": fresh("101"), "ETH_THB": fresh("99")})
    profit = [p["symbol"] for p in r["positions"] if p["outcome"] == "PROFIT"]
    loss = [p["symbol"] for p in r["positions"] if p["outcome"] == "LOSS"]
    assert profit == ["LINK_THB"]
    assert loss == ["ETH_THB"]


def test_exactly_break_even_is_flat_not_profit_or_loss(db, settings):
    open_position(db, "BTC_THB", qty="1", price="100")
    r = build(db, settings, cash="0", quotes={"BTC_THB": fresh("100")})
    assert by_symbol(r)["BTC_THB"]["outcome"] == "FLAT"
    assert r["counts"]["FLAT"] == 1 and r["counts"]["PROFIT"] == r["counts"]["LOSS"] == 0


# --- fees, partial and full exits ------------------------------------------------


def test_buy_fee_counts_against_unrealized_and_exit_fee_is_estimated_separately(db, settings):
    # 10,025 THB left the wallet: 10,000 for the coins and a 25 THB buy fee.
    open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    r = build(db, settings, cash="39975", quotes={"LINK_THB": fresh("100")})
    p = by_symbol(r)["LINK_THB"]
    assert p["invested"] == "10025.00"
    assert p["unrealized_pnl"] == "-25.00" and p["outcome"] == "LOSS"
    assert p["estimated_exit_fee"] == "25.00"  # 10,000 x 0.25%
    assert r["total_equity"] == "49975.00"
    assert r["equity_after_exit_fees"] == "49950.00"
    assert r["total_pnl"] == "-25.00" and r["capital_base"] == "50000.00"


def test_partial_sell_is_counted_once(db, settings):
    position = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    # Sell 40 @ 110: proceeds 4,400, sell fee 11. Wallet: 39,975 + 4,389.
    book_exit_fill(
        db, position, sold=D("40"), exit_price=D("110"), proceeds=D("4400"),
        exit_fee=D("11"), slippage_cost=D("0"), reason=ExitReason.PARTIAL_TAKE_PROFIT,
        settings=settings, mode=PAPER,
    )
    r = build(db, settings, cash="44364", quotes={"LINK_THB": fresh("110")})
    p = by_symbol(r)["LINK_THB"]
    # Realized: 40 x 10 - 10 (40% of the buy fee) - 11 = 379.
    assert r["realized_pnl"] == "379.00"
    # Remaining 60: cost 6,000 + the other 15 of the buy fee.
    assert (p["cost_basis"], p["entry_fee_unrealized"], p["invested"]) == ("6000.00", "15.00", "6015.00")
    assert p["unrealized_pnl"] == "585.00"
    assert r["total_pnl"] == "964.00"
    # No double counting: total P&L is exactly equity minus the starting 50,000.
    assert r["total_equity"] == "50964.00"
    assert r["capital_base"] == "50000.00"


def test_full_close_leaves_open_market_value(db, settings):
    position = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    book_exit_fill(
        db, position, sold=D("100"), exit_price=D("105"), proceeds=D("10500"),
        exit_fee=D("26.25"), slippage_cost=D("0"), reason=ExitReason.TAKE_PROFIT,
        settings=settings, mode=PAPER,
    )
    r = build(db, settings, cash="50448.75", quotes={"LINK_THB": fresh("200")})
    assert r["positions"] == []
    assert r["holdings_value"] == "0.00"
    assert r["realized_pnl"] == "448.75"  # 500 - 25 - 26.25
    assert r["total_equity"] == "50448.75"
    assert r["capital_base"] == "50000.00"


# --- held vs sold --------------------------------------------------------------------


def sell(db, settings, position, *, qty, price, fee, reason):
    qty, price = D(qty), D(price)
    book_exit_fill(
        db, position, sold=qty, exit_price=price, proceeds=qty * price,
        exit_fee=D(fee), slippage_cost=D("0"), reason=reason, settings=settings, mode=PAPER,
    )


def test_partly_sold_position_shows_locked_in_and_on_paper_parts(db, settings):
    position = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    sell(db, settings, position, qty="40", price="110", fee="11", reason=ExitReason.PARTIAL_TAKE_PROFIT)
    r = build(db, settings, cash="44364", quotes={"LINK_THB": fresh("110")})
    p = by_symbol(r)["LINK_THB"]
    assert (D(p["sold_qty"]), p["sold_realized_pnl"], p["sells"]) == (40, "379.00", 1)
    assert p["unrealized_pnl"] == "585.00"  # still held, on paper
    assert p["position_pnl"] == "964.00"  # 379 locked in + 585 on paper
    assert p["outcome"] == "PROFIT"  # filters use the held part
    # The locked-in part belongs to a coin still held, not to a sold coin.
    assert (r["realized_from_held"], r["realized_from_sold"]) == ("379.00", "0.00")
    assert r["realized_reconciles"] is True
    assert r["sold"] == [] and r["sold_total"] == 0


def test_fully_sold_position_is_listed_with_its_result(db, settings):
    position = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    sell(db, settings, position, qty="100", price="105", fee="26.25", reason=ExitReason.TAKE_PROFIT)
    r = build(db, settings, cash="50448.75", quotes={})
    assert r["positions"] == []
    [s] = r["sold"]
    assert (s["symbol"], s["position_id"], s["sells"]) == ("LINK_THB", position.id, 1)
    assert (D(s["base_qty"]), D(s["avg_entry_price"]), D(s["avg_exit_price"])) == (100, 100, 105)
    assert (s["bought_for"], s["sold_for"], s["fees"]) == ("10025.00", "10473.75", "51.25")
    # sold_for - bought_for is exactly the stored net P&L.
    assert s["realized_pnl"] == "448.75" and s["realized_pct"] == "4.48"
    assert s["outcome"] == "PROFIT" and s["exit_reasons"] == ["TAKE_PROFIT"]
    assert r["sold_counts"]["PROFIT"] == 1
    assert (r["realized_from_held"], r["realized_from_sold"]) == ("0.00", "448.75")
    assert r["realized_pnl"] == "448.75" and r["realized_reconciles"] is True
    # Paper sells never appear in live.
    assert build(db, settings, cash="0", quotes={}, mode=TradingMode.LIVE)["sold"] == []


def test_several_sells_of_one_buy_are_one_sold_entry(db, settings):
    losing = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    sell(db, settings, losing, qty="40", price="110", fee="11", reason=ExitReason.PARTIAL_TAKE_PROFIT)
    sell(db, settings, losing, qty="60", price="90", fee="13.5", reason=ExitReason.STOP_LOSS)
    open_position(db, "BTC_THB", qty="1", price="1000")
    r = build(db, settings, cash="0", quotes={"BTC_THB": fresh("1100")})
    [s] = r["sold"]
    # +379 on the first sell, (90-100) x 60 - 15 - 13.5 = -628.50 on the second.
    assert s["realized_pnl"] == "-249.50" and s["outcome"] == "LOSS" and s["sells"] == 2
    assert (s["bought_for"], s["sold_for"]) == ("10025.00", "9775.50")
    assert s["exit_reasons"] == ["PARTIAL_TAKE_PROFIT", "STOP_LOSS"]
    # The held coin is in profit while the sold one lost: shown apart, not mixed.
    assert by_symbol(r)["BTC_THB"]["outcome"] == "PROFIT"
    assert r["sold_counts"]["LOSS"] == 1 and r["counts"]["PROFIT"] == 1
    assert r["total_pnl"] == "-149.50"  # -249.50 locked in + 100 on paper


def test_paper_reset_starts_the_sold_list_afresh(db, settings):
    position = open_position(db, "LINK_THB", qty="10", price="100")
    sell(db, settings, position, qty="10", price="90", fee="0", reason=ExitReason.STOP_LOSS)
    equity.rebase(db, PAPER, settings, D("50000"), reason="PAPER_RESET", actor="test")
    db.flush()
    r = build(db, settings, cash="50000", quotes={})
    assert r["sold"] == [] and r["realized_pnl"] == "0.00"
    assert r["realized_reconciles"] is True and r["tracking_since"] is not None


# --- prices ------------------------------------------------------------------------


def test_stale_price_is_used_but_flagged(db, settings):
    open_position(db, "LINK_THB", qty="10", price="100")
    old = portfolio.PriceQuote(D("105"), NOW - timedelta(minutes=5))
    r = build(db, settings, cash="0", quotes={"LINK_THB": old})
    p = by_symbol(r)["LINK_THB"]
    assert p["price_status"] == "STALE" and p["price_age_seconds"] == 300
    assert r["stale_price_symbols"] == ["LINK_THB"]
    assert r["total_equity"] == "1050.00"


def test_fallback_mark_without_timestamp_is_stale(db, settings):
    position = open_position(db, "LINK_THB", qty="10", price="100")
    r = build(db, settings, cash="0", quotes={},
              fallback={position.id: portfolio.PriceQuote(D("101"), None)})
    assert by_symbol(r)["LINK_THB"]["price_status"] == "STALE"


def test_missing_price_makes_totals_unknown_not_guessed(db, settings):
    open_position(db, "LINK_THB", qty="10", price="100")
    open_position(db, "ETH_THB", qty="10", price="100")
    r = build(db, settings, cash="1000", quotes={"ETH_THB": fresh("100")})
    p = by_symbol(r)["LINK_THB"]
    assert p["price_status"] == "MISSING"
    assert p["market_value"] is None and p["outcome"] == "UNKNOWN"
    assert r["prices_complete"] is False and r["missing_price_symbols"] == ["LINK_THB"]
    assert r["total_equity"] is None and r["holdings_value"] is None and r["total_pnl"] is None
    assert r["invested"] == "2000.00"  # cost basis is still known


def test_unknown_cash_makes_total_equity_unknown(db, settings):
    open_position(db, "LINK_THB", qty="10", price="100")
    r = build(db, settings, cash=None, quotes={"LINK_THB": fresh("110")})
    assert r["cash_known"] is False and r["available_cash"] is None
    assert r["total_equity"] is None
    assert r["unrealized_pnl"] == "100.00"  # holdings are still valued


# --- separation and persistence --------------------------------------------------------


def test_paper_and_live_never_mix(db, settings):
    open_position(db, "LINK_THB", qty="10", price="100", mode=TradingMode.PAPER)
    open_position(db, "ETH_THB", qty="10", price="100", mode=TradingMode.LIVE)
    quotes = {"LINK_THB": fresh("110"), "ETH_THB": fresh("50")}
    paper = build(db, settings, cash="1000", quotes=quotes, mode=TradingMode.PAPER)
    live = build(db, settings, cash="2000", quotes=quotes, mode=TradingMode.LIVE)
    assert [p["symbol"] for p in paper["positions"]] == ["LINK_THB"]
    assert [p["symbol"] for p in live["positions"]] == ["ETH_THB"]
    assert paper["mode"] == "paper" and live["mode"] == "live"
    assert paper["total_equity"] == "2100.00" and live["total_equity"] == "2500.00"


def test_restart_rebuilds_the_same_numbers_from_the_database(db, session_factory, settings):
    position = open_position(db, "LINK_THB", qty="100", price="100", fee="25")
    book_exit_fill(
        db, position, sold=D("40"), exit_price=D("110"), proceeds=D("4400"),
        exit_fee=D("11"), slippage_cost=D("0"), reason=ExitReason.PARTIAL_TAKE_PROFIT,
        settings=settings, mode=PAPER,
    )
    db.commit()
    before = build(db, settings, cash="44364", quotes={"LINK_THB": fresh("110")})

    other = session_factory()  # a new process sees only what was persisted
    try:
        after = build(other, settings, cash="44364", quotes={"LINK_THB": fresh("110")})
    finally:
        other.close()
    def numeric(value):
        if isinstance(value, dict):
            return {k: numeric(v) for k, v in value.items()}
        if isinstance(value, list):
            return [numeric(v) for v in value]
        if isinstance(value, str):
            try:
                return D(value)
            except ArithmeticError:
                return value
        return value

    assert numeric(after) == numeric(before)
    assert after["realized_pnl"] == "379.00" and after["positions"][0]["invested"] == "6015.00"


# --- API --------------------------------------------------------------------------------


@pytest.fixture
def client(db, session_factory):
    from app.api import deps
    from app.main import app

    settings_service.ensure_initialised(db)
    db.commit()

    def _session():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[deps.db_session] = _session
    app.dependency_overrides[deps.get_current_user] = lambda: User(username="op", role="admin", is_active=True)
    test_client = TestClient(app)
    test_client.cookies.set(env.csrf_cookie_name, "t" * 32)
    yield test_client
    app.dependency_overrides.clear()


def test_equity_endpoint_uses_the_paper_wallet_and_writes_nothing(client, db):
    db.add(PaperBalance(currency="THB", available=D("16000"), reserved=D("0")))
    position = open_position(db, "LINK_THB", qty="100", price="100")
    position.last_price, position.last_price_at = D("108"), datetime.now(UTC)
    db.commit()

    body = client.get("/api/portfolio/equity").json()
    assert body["mode"] == "paper"
    assert body["available_cash"] == "16000.00"
    assert body["total_equity"] == "26800.00"
    assert body["positions"][0]["price_status"] in {"FRESH", "STALE"}

    db.expire_all()
    assert db.get(Position, position.id).last_price == D("108")
