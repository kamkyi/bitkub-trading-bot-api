"""Bitkub integration: symbol conventions, request signing and response parsing."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.core.errors import (
    ExchangeAuthError,
    ExchangeRateLimitError,
    ExchangeResponseError,
    ExchangeUnavailableError,
    InsufficientBalanceError,
    ValidationError,
)
from app.exchanges.bitkub import auth
from app.exchanges.bitkub import symbols as sym
from app.exchanges.bitkub.errors import describe, raise_for_code

# --- symbols ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BTC_THB", "BTC_THB"),
        ("btc_thb", "BTC_THB"),
        ("THB_BTC", "BTC_THB"),   # legacy quote_base ordering
        ("thb_btc", "BTC_THB"),
        ("BTC/THB", "BTC_THB"),
        ("BTCTHB", "BTC_THB"),
        ("BTC_USDT", "BTC_USDT"),
        ("usdt_btc", "BTC_USDT"),
        ("USDT_THB", "USDT_THB"),  # USDT as the base against THB
    ],
)
def test_normalisation_handles_every_documented_ordering(raw, expected):
    assert sym.normalize(raw) == expected


def test_normalisation_is_idempotent():
    once = sym.normalize("thb_eth")
    assert sym.normalize(once) == once


@pytest.mark.parametrize("bad", ["", "   ", "_", "X_", "_X", "NOTAPAIR"])
def test_unparseable_symbols_raise(bad):
    with pytest.raises(ValueError):
        sym.normalize(bad)


def test_split_returns_base_and_quote():
    assert sym.split("thb_btc") == ("BTC", "THB")


def test_endpoint_specific_formats():
    assert sym.to_rest_v3("thb_btc") == "BTC_THB"
    assert sym.to_tradingview("thb_btc") == "BTC_THB"
    # The websocket uses the quote_base lowercase form.
    assert sym.to_websocket_stream_symbol("BTC_THB") == "thb_btc"


def test_private_body_format_is_configurable(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setattr(sym, "settings", Settings(bitkub_private_symbol_format="base_quote",
                                                  jwt_secret="x" * 48))
    assert sym.to_private_body("THB_BTC") == "btc_thb"

    monkeypatch.setattr(sym, "settings", Settings(bitkub_private_symbol_format="quote_base",
                                                  jwt_secret="x" * 48))
    assert sym.to_private_body("BTC_THB") == "thb_btc"


# --- signing ------------------------------------------------------------------


def test_signature_payload_matches_the_documented_get_example():
    payload = auth.build_signature_payload(
        timestamp_ms=1699381086593, method="GET",
        path="/api/v3/market/my-order-history", query_string="?sym=BTC_THB", body=None,
    )
    assert payload == "1699381086593GET/api/v3/market/my-order-history?sym=BTC_THB"


def test_signature_payload_matches_the_documented_post_example():
    body = auth.encode_body({"sym": "thb_btc", "amt": 1000, "rat": 10, "typ": "limit"})
    assert body == '{"sym":"thb_btc","amt":1000,"rat":10,"typ":"limit"}'
    payload = auth.build_signature_payload(
        timestamp_ms=1699376552354, method="POST",
        path="/api/v3/market/place-bid", query_string="", body=body,
    )
    assert payload == (
        '1699376552354POST/api/v3/market/place-bid'
        '{"sym":"thb_btc","amt":1000,"rat":10,"typ":"limit"}'
    )


def test_signature_is_deterministic_hmac_sha256():
    a = auth.sign("secret", "message")
    b = auth.sign("secret", "message")
    assert a == b
    assert len(a) == 64 and all(c in "0123456789abcdef" for c in a)
    assert auth.sign("other-secret", "message") != a


def test_signed_request_sets_the_documented_headers():
    request = auth.build_signed_request(
        api_key="my-key", api_secret="my-secret", timestamp_ms=1700000000000,
        method="POST", path="/api/v3/market/place-bid",
        payload={"sym": "btc_thb", "amt": 1000, "rat": 0, "typ": "market"},
    )
    assert set(request.headers) >= {"X-BTK-APIKEY", "X-BTK-TIMESTAMP", "X-BTK-SIGN"}
    assert request.headers["X-BTK-TIMESTAMP"] == "1700000000000"
    # The signed body must be exactly what gets transmitted.
    assert request.body == '{"sym":"btc_thb","amt":1000,"rat":0,"typ":"market"}'


def test_signed_request_headers_redact_credentials():
    request = auth.build_signed_request(
        api_key="super-secret-key", api_secret="super-secret", timestamp_ms=1,
        method="GET", path="/api/v3/market/my-open-orders", params={"sym": "BTC_THB"},
    )
    redacted = request.redacted()
    assert redacted["X-BTK-APIKEY"] == "***REDACTED***"
    assert redacted["X-BTK-SIGN"] == "***REDACTED***"
    assert "super-secret-key" not in str(redacted)


def test_signing_without_credentials_fails_closed():
    """An unsigned request to a private endpoint must never be emitted."""
    with pytest.raises(ValueError, match="credentials are required"):
        auth.build_signed_request(
            api_key="", api_secret="", timestamp_ms=1, method="GET", path="/api/v3/market/wallet"
        )


def test_query_encoding_preserves_order_and_skips_none():
    assert auth.encode_query({"sym": "BTC_THB", "lmt": 10}) == "?sym=BTC_THB&lmt=10"
    assert auth.encode_query({"a": None}) == ""
    assert auth.encode_query(None) == ""


# --- error codes --------------------------------------------------------------


def test_code_zero_is_not_an_error():
    raise_for_code(0, endpoint="/api/v3/market/ticker")


@pytest.mark.parametrize(
    ("code", "exception"),
    [
        (3, ExchangeAuthError),        # invalid API key
        (6, ExchangeAuthError),        # bad signature
        (18, InsufficientBalanceError),
        (30, ExchangeRateLimitError),
        (11, ValidationError),         # invalid symbol
        (90, ExchangeUnavailableError),  # exchange-side server error
    ],
)
def test_error_codes_map_to_typed_exceptions(code, exception):
    with pytest.raises(exception):
        raise_for_code(code, endpoint="/api/v3/market/place-bid")


def test_unknown_error_codes_still_raise():
    with pytest.raises(ExchangeResponseError):
        raise_for_code(9999, endpoint="/api/v3/market/place-bid")
    assert "Unknown" in describe(9999)


# --- envelope handling --------------------------------------------------------


def test_v3_envelope_is_unwrapped():
    from app.exchanges.bitkub.client import BitkubHTTPClient

    result = BitkubHTTPClient._unwrap("/x", {"error": 0, "result": [1, 2, 3]})
    assert result == [1, 2, 3]


def test_v3_envelope_error_raises_even_on_http_200():
    """A non-zero `error` field is a failure regardless of the HTTP status."""
    from app.exchanges.bitkub.client import BitkubHTTPClient

    with pytest.raises(InsufficientBalanceError):
        BitkubHTTPClient._unwrap("/api/v3/market/place-bid", {"error": 18, "result": None})


def test_v4_envelope_is_unwrapped():
    from app.exchanges.bitkub.client import BitkubHTTPClient

    result = BitkubHTTPClient._unwrap(
        "/api/v4/wallet/balances",
        {"code": "0", "message": "success", "data": [{"currency": "THB"}]},
    )
    assert result == [{"currency": "THB"}]


def test_v4_envelope_error_raises():
    from app.exchanges.bitkub.client import BitkubHTTPClient

    with pytest.raises(ExchangeResponseError):
        BitkubHTTPClient._unwrap(
            "/api/v4/wallet/balances", {"code": "18", "message": "failed", "data": None}
        )


def test_bare_array_passes_through():
    from app.exchanges.bitkub.client import BitkubHTTPClient

    payload = [{"symbol": "BTC_THB", "last": "1"}]
    assert BitkubHTTPClient._unwrap("/api/v3/market/ticker", payload) == payload


# --- response parsing ---------------------------------------------------------


def test_decimal_parsing_is_tolerant():
    from app.exchanges.bitkub.public import to_decimal

    assert to_decimal("1.5") == Decimal("1.5")
    assert to_decimal(1.5) == Decimal("1.5")
    assert to_decimal(None) is None
    assert to_decimal("") is None
    assert to_decimal("not-a-number") is None
    assert to_decimal("bad", Decimal("0")) == Decimal("0")


def test_ticker_spread_calculation():
    from datetime import UTC, datetime

    from app.exchanges.base import Ticker

    ticker = Ticker(
        symbol="BTC_THB", last=Decimal("100"), highest_bid=Decimal("99.5"),
        lowest_ask=Decimal("100.5"), percent_change_24h=None, base_volume_24h=None,
        quote_volume_24h=None, high_24h=None, low_24h=None, fetched_at=datetime.now(UTC),
    )
    assert ticker.spread == Decimal("1.0")
    assert ticker.spread_pct == Decimal("1")


def test_orderbook_liquidity_and_mid():
    from datetime import UTC, datetime

    from app.core.enums import OrderSide
    from app.exchanges.base import OrderBook, OrderBookLevel

    book = OrderBook(
        symbol="BTC_THB",
        bids=[OrderBookLevel(price=Decimal("99"), size=Decimal("2"))],
        asks=[OrderBookLevel(price=Decimal("101"), size=Decimal("3"))],
        fetched_at=datetime.now(UTC),
    )
    assert book.mid_price == Decimal("100")
    assert book.quote_liquidity(OrderSide.BUY) == Decimal("303")
    assert book.quote_liquidity(OrderSide.SELL) == Decimal("198")


def test_rate_limiter_throttles_below_the_documented_ceiling():
    from app.exchanges.bitkub.ratelimit import DOCUMENTED_LIMITS, RateLimiter

    limiter = RateLimiter()
    limiter._bucket("/api/v3/market/depth")
    snapshot = limiter.usage_snapshot()
    entry = snapshot["/api/v3/market/depth"]
    assert entry["effective_rate_per_sec"] <= DOCUMENTED_LIMITS["/api/v3/market/depth"]
