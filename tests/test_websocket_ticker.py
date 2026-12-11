"""Bitkub ticker websocket: real payload parsing, freshness, frozen markets, stop-loop refresh."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from app.core.enums import OrderErrorCode
from app.db.models import Position
from app.exchanges.base import MarketInfo, Ticker
from app.exchanges.bitkub.websocket import BitkubWebSocketClient
from app.services.market_data import MarketDataService

D = Decimal

# Shape captured from wss://api.bitkub.com/websocket-api/market.ticker.thb_btc on
# 2026-09-27. Note: there is NO "sym" field — the symbol is only in "stream".
REAL_PAYLOAD = {
    "stream": "market.ticker.thb_btc", "id": 1, "last": 2883194.85, "lowestAsk": 2883194.9,
    "lowestAskSize": 0.0070947, "highestBid": 2881000.31, "highestBidSize": 0.00470253,
    "change": 60000, "percentChange": 2.15, "baseVolume": 89.25334259, "quoteVolume": 256768588.16,
    "isFrozen": 0, "high24hr": 2916959.99, "low24hr": 2819009.05, "open": 2823000, "close": 2883194.85,
}


def ticker(symbol: str, last: str = "100", *, age: int = 0, frozen: bool | None = None) -> Ticker:
    return Ticker(
        symbol=symbol, last=D(last), highest_bid=D(last) - 1, lowest_ask=D(last) + 1,
        percent_change_24h=None, base_volume_24h=None, quote_volume_24h=None, high_24h=None,
        low_24h=None, fetched_at=datetime.now(UTC) - timedelta(seconds=age), is_frozen=frozen,
    )


async def test_real_payload_without_sym_field_is_applied():
    received: list[Ticker] = []

    async def on_ticker(t: Ticker) -> None:
        received.append(t)

    client = BitkubWebSocketClient(["BTC_THB", "ETH_THB"], on_ticker=on_ticker)
    client._connected = True
    await client._handle_message(json.dumps(REAL_PAYLOAD))

    assert [t.symbol for t in received] == ["BTC_THB"]
    t = received[0]
    assert t.last == D("2883194.85")
    assert t.highest_bid == D("2881000.31") and t.lowest_ask == D("2883194.9")
    assert t.is_frozen is False
    status = client.status()
    assert status["tickers_applied"] == 1 and status["receiving"] is True
    assert "BTC_THB" not in status["silent_symbols"] and "ETH_THB" in status["silent_symbols"]


async def test_malformed_stream_cannot_be_rescued_by_sym():
    client = BitkubWebSocketClient(["ETH_THB"])
    payload = REAL_PAYLOAD | {"stream": "market.ticker.x", "sym": "THB_ETH"}
    await client._handle_message(json.dumps(payload))
    assert client.latest == {}


async def test_uppercase_stream_and_unexpected_prefix():
    client = BitkubWebSocketClient(["BTC_THB"])
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"stream": "MARKET.TICKER.THB_BTC"}))
    assert "BTC_THB" in client.latest
    for stream in ("other.ticker.thb_btc", "market.ticker.thb_btc.extra",
                   "market.ticker.thb_btc/evil", "market.ticker.btc_thb"):
        await client._handle_message(json.dumps(REAL_PAYLOAD | {"stream": stream, "last": 1}))
    assert client.latest["BTC_THB"].last == D("2883194.85")


async def test_reconnect_and_watchlist_resubscription(monkeypatch):
    client = BitkubWebSocketClient(["BTC_THB"])
    urls = []
    delivered = False

    class Socket:
        async def __aenter__(self):
            if len(urls) == 1:
                raise OSError("first connection failed")
            return self

        async def __aexit__(self, *_args):
            return False

        def __aiter__(self):
            return self

        async def __anext__(self):
            nonlocal delivered
            if delivered:
                client._stop.set()
                raise StopAsyncIteration
            delivered = True
            return json.dumps(REAL_PAYLOAD)

    def connect(url, **_kwargs):
        urls.append(url)
        return Socket()

    async def no_delay(_seconds):
        pass

    monkeypatch.setattr("app.exchanges.bitkub.websocket.websockets.connect", connect)
    monkeypatch.setattr("app.exchanges.bitkub.websocket.asyncio.sleep", no_delay)
    await client._run()
    assert len(urls) == 2 and client.status()["reconnects"] == 1
    assert client.status()["tickers_applied"] == 1

    await client.update_symbols(["ETH_THB"])
    assert client.stream_url().endswith("market.ticker.thb_eth")
    await client._handle_message(json.dumps(REAL_PAYLOAD))
    assert client.status()["ignored_messages"] == 1


async def test_unsubscribed_malformed_and_non_ticker_messages_are_ignored():
    client = BitkubWebSocketClient(["BTC_THB"])
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"stream": "market.ticker.thb_doge"}))
    await client._handle_message("{not json")
    await client._handle_message(json.dumps({"stream": "market.trade.thb_btc"}))
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"last": 0}))
    status = client.status()
    assert client.latest == {}
    assert status["tickers_applied"] == 0 and status["receiving"] is False
    assert status["messages_received"] == 4
    assert status["ignored_messages"] == 2 and status["parse_failures"] == 2


async def test_frozen_flag_is_parsed_and_reported():
    client = BitkubWebSocketClient(["BTC_THB"])
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"isFrozen": 1}))
    assert client.latest["BTC_THB"].is_frozen is True
    assert client.status()["frozen_symbols"] == ["BTC_THB"]
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"isFrozen": "weird"}))
    assert client.latest["BTC_THB"].is_frozen is True  # unknown cannot clear a freeze
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"isFrozen": 2}))
    assert client.latest["BTC_THB"].is_frozen is True


class FakeRestClient:
    def __init__(self, tickers: dict[str, Ticker]) -> None:
        self.tickers = tickers
        self.calls = 0

    async def get_tickers(self, symbols=None):  # noqa: ANN001
        self.calls += 1
        return dict(self.tickers)


def test_stale_symbols_uses_per_symbol_age():
    md = MarketDataService(client=FakeRestClient({}))
    md.apply_ws_ticker(ticker("BTC_THB", age=2))
    md.apply_ws_ticker(ticker("ETH_THB", age=60))
    assert md.stale_symbols(["BTC_THB", "ETH_THB", "SOL_THB"], 10) == ["ETH_THB", "SOL_THB"]


async def test_rest_refresh_does_not_clear_a_websocket_frozen_flag(db):
    md = MarketDataService(client=FakeRestClient({"BTC_THB": ticker("BTC_THB")}))
    md.apply_ws_ticker(ticker("BTC_THB", age=300, frozen=True))
    await md.refresh_tickers()
    assert md.get_cached_ticker("BTC_THB").is_frozen is True


async def test_symbols_reconciles_frozen_only_with_complete_authoritative_flags(db):
    class Rest(FakeRestClient):
        raw = {"freeze_buy": False, "freeze_sell": False}

        async def get_markets(self):
            return [MarketInfo("BTC_THB", "BTC", "THB", "active", raw=self.raw)]

    rest = Rest({})
    md = MarketDataService(client=rest)
    md.apply_ws_ticker(ticker("BTC_THB", age=300, frozen=True))
    rest.raw = {"freeze_buy": False}
    await md.refresh_markets()
    assert md.get_cached_ticker("BTC_THB").is_frozen is True
    rest.raw = {"freeze_buy": False, "freeze_sell": False}
    await md.refresh_tickers()  # Engine refreshes REST prices before the next catalogue check.
    await md.refresh_markets()
    assert md.get_cached_ticker("BTC_THB").is_frozen is False


async def test_recent_ws_freeze_wins_over_active_symbols(db):
    class Rest(FakeRestClient):
        async def get_markets(self):
            return [MarketInfo("BTC_THB", "BTC", "THB", "active",
                               raw={"freeze_buy": False, "freeze_sell": False})]

    md = MarketDataService(client=Rest({"BTC_THB": ticker("BTC_THB")}))
    md.apply_ws_ticker(ticker("BTC_THB", frozen=True))
    await md.refresh_tickers()
    await md.refresh_markets()
    assert md.get_cached_ticker("BTC_THB").is_frozen is True


async def test_missing_frozen_flag_keeps_freeze_without_renewing_it(db):
    """A message without isFrozen must not clear a freeze, nor count as a new report."""
    class Rest(FakeRestClient):
        async def get_markets(self):
            return [MarketInfo("BTC_THB", "BTC", "THB", "active",
                               raw={"freeze_buy": False, "freeze_sell": False})]

    received: list[Ticker] = []

    async def on_ticker(t: Ticker) -> None:
        received.append(t)

    client = BitkubWebSocketClient(["BTC_THB"], on_ticker=on_ticker)
    await client._handle_message(json.dumps(REAL_PAYLOAD | {"isFrozen": 1}))
    no_flag = {k: v for k, v in REAL_PAYLOAD.items() if k != "isFrozen"}
    await client._handle_message(json.dumps(no_flag))
    # The client's own view keeps the freeze; the consumer sees the raw "not reported".
    assert client.latest["BTC_THB"].is_frozen is True
    assert [t.is_frozen for t in received] == [True, None]

    md = MarketDataService(client=Rest({"BTC_THB": ticker("BTC_THB")}))
    md.apply_ws_ticker(ticker("BTC_THB", age=600, frozen=True))  # real report, 10 min ago
    md.apply_ws_ticker(ticker("BTC_THB", frozen=None))           # fresh price, flag not reported
    assert md.get_cached_ticker("BTC_THB").is_frozen is True     # silence never unfreezes
    assert md.frozen_symbols() == ["BTC_THB"]
    await md.refresh_markets()                                   # exchange: active, not frozen
    assert md.get_cached_ticker("BTC_THB").is_frozen is False
    assert md.frozen_symbols() == []


async def test_catalogue_is_rechecked_sooner_while_a_market_is_frozen(db, fake_cache, monkeypatch):
    from app.runtime import engine as engine_module
    from app.runtime.engine import TradingEngine

    md = MarketDataService(client=FakeRestClient({}))
    bot = TradingEngine(market_data=md)
    calls: list[str] = []

    async def refresh_markets():
        calls.append("markets")
        return 0

    async def stop_after_markets(*_a, **_k):
        raise RuntimeError("stop tick here")

    md.refresh_markets = refresh_markets
    md.refresh_tickers = stop_after_markets
    ten_min_ago = datetime.now(UTC) - timedelta(minutes=10)

    bot._last_markets_refresh = ten_min_ago
    try:
        await bot._tick()
    except RuntimeError:
        pass
    assert calls == []  # nothing frozen: hourly catalogue refresh still applies

    md.apply_ws_ticker(ticker("BTC_THB", frozen=True))
    bot._last_markets_refresh = ten_min_ago
    try:
        await bot._tick()
    except RuntimeError:
        pass
    assert calls == ["markets"]
    assert engine_module.FROZEN_MARKET_REFRESH_INTERVAL_SECONDS < 600


async def test_ws_update_during_rest_refresh_wins(db):
    started = asyncio.Event()
    finish = asyncio.Event()

    class SlowRest(FakeRestClient):
        async def get_tickers(self, symbols=None):  # noqa: ANN001
            started.set()
            await finish.wait()
            return {"BTC_THB": ticker("BTC_THB", "90")}

    md = MarketDataService(client=SlowRest({}))
    task = asyncio.create_task(md.refresh_tickers())
    await started.wait()
    md.apply_ws_ticker(ticker("BTC_THB", "100", frozen=True))
    finish.set()
    await task
    assert md.get_cached_ticker("BTC_THB").last == D("100")
    assert md.get_cached_ticker("BTC_THB").is_frozen is True


async def test_protect_loop_refreshes_over_rest_when_open_position_price_is_old(db, fake_cache):
    """Regression: a connected-but-silent socket used to suppress the REST refresh."""
    from app.runtime.engine import TradingEngine

    rest = FakeRestClient({"ETH_THB": ticker("ETH_THB")})
    md = MarketDataService(client=rest)
    engine = TradingEngine(market_data=md)
    db.add(Position(symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("1"),
                    initial_base_qty=D("1"), avg_entry_price=D("100"), cost_basis=D("100"),
                    entry_fees=D("0"), stop_price=D("98"), initial_stop_price=D("98")))
    db.commit()

    class ConnectedButSilent:
        def status(self):
            return {"connected": True}

    engine._ws = ConnectedButSilent()

    async def one_pass(_settings):  # noqa: ANN001
        engine._stop.set()
        return []

    engine._manage_positions = one_pass

    md.apply_ws_ticker(ticker("ETH_THB", age=300))
    await engine._protect_loop()
    assert rest.calls == 1

    # A fresh price needs no REST call.
    engine._stop.clear()
    md.apply_ws_ticker(ticker("ETH_THB", age=0))
    await engine._protect_loop()
    assert rest.calls == 1


async def test_rest_failure_does_not_evaluate_stale_position(db, fake_cache):
    from app.runtime.engine import TradingEngine

    class FailingRest(FakeRestClient):
        async def get_tickers(self, symbols=None):  # noqa: ANN001
            raise RuntimeError("REST unavailable")

    md = MarketDataService(client=FailingRest({}))
    engine = TradingEngine(market_data=md)
    db.add(Position(symbol="ETH_THB", mode="paper", status="OPEN", base_qty=D("1"),
                    initial_base_qty=D("1"), avg_entry_price=D("100"), cost_basis=D("100"),
                    entry_fees=D("0"), stop_price=D("98"), initial_stop_price=D("98")))
    db.commit()
    md.apply_ws_ticker(ticker("ETH_THB", "50", age=300))
    called = False

    async def manage(_settings):  # noqa: ANN001
        nonlocal called
        called = True

    engine._manage_positions = manage
    async def one_sleep():
        await asyncio.sleep(0.02)
        engine._stop.set()

    stopper = asyncio.create_task(one_sleep())
    await engine._protect_loop()
    await stopper
    assert called is False


async def test_frozen_live_ticker_blocks_an_entry(db, session_factory, fake_cache, settings):
    from app.core.enums import BotState, TradingMode
    from app.db.models import Signal
    from app.services import bot_state
    from app.services.execution.paper import PaperOrderExecutionService
    from app.services.fees import FeeModel
    from app.services.order_manager import OrderManager
    from tests.engine_fakes import FakeMarketData
    from tests.test_order_manager import StubMarketData
    from tests.test_pre_trade_check import refused

    PaperOrderExecutionService.ensure_wallet(db, D("50000"))
    state = bot_state.get_state(db)
    state.state, state.reconciliation_required = BotState.RUNNING.value, False
    db.add(Signal(id=1, symbol="ETH_THB", strategy="s", mode="paper", score=90,
                  decision="BUY_CANDIDATE", reasons=[], risks=[], components={}, indicators={}))
    db.commit()
    quotes = FakeMarketData()
    quotes.set_price("ETH_THB", "100")

    class FrozenQuotes:
        def get_cached_ticker(self, symbol):  # noqa: ANN001
            return dataclasses.replace(quotes.get_cached_ticker(symbol), is_frozen=True)

    executor = PaperOrderExecutionService(StubMarketData(), FeeModel(D("0.0025"), D("0")))
    manager = OrderManager(executor, TradingMode.PAPER, quote_source=FrozenQuotes())
    order = await refused(manager, settings, db, OrderErrorCode.STATE_CHANGED)
    assert "frozen" in (order.error or "")
