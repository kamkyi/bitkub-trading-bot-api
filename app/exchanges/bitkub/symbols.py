"""Bitkub symbol conventions.

Bitkub is mid-migration between two orderings and the docs are explicitly
inconsistent about it, so this module is the *only* place that knows about it:

===============================  ==========================  =================
Endpoint                          Documented example           Ordering
===============================  ==========================  =================
GET /api/v3/market/symbols        ``"symbol": "BTC_THB"``      BASE_QUOTE
GET /api/v3/market/ticker         ``"symbol": "ADA_THB"``      BASE_QUOTE
GET /tradingview/history          ``symbol=BTC_THB``           BASE_QUOTE
GET /api/v3/market/my-open-orders ``sym=btc_thb``              BASE_QUOTE
POST /api/v3/market/place-bid     ``{"sym": "thb_btc"}``       QUOTE_BASE (legacy)
POST /api/v3/market/place-ask     ``{"sym": "btc_thb"}``       BASE_QUOTE
POST /api/v3/market/cancel-order  ``{"sym": "btc_thb"}``       BASE_QUOTE
wss://.../websocket-api           ``market.ticker.thb_btc``    QUOTE_BASE
===============================  ==========================  =================

Canonical internal form is **BASE_QUOTE uppercase** (``BTC_THB``). The ordering
used in *private trading request bodies* is left configurable via
``BITKUB_PRIVATE_SYMBOL_FORMAT`` because the current parameter specification
says BASE_QUOTE while the current place-bid example still shows QUOTE_BASE.
This is an UNVERIFIED behaviour: see ``docs/BITKUB_API.md``. It only affects
live trading, which is disabled by default.
"""

from __future__ import annotations

from app.core.config import settings

# Quote currencies Bitkub lists against, longest first so that splitting a
# concatenated symbol is unambiguous.
KNOWN_QUOTE_ASSETS = ("USDT", "THB")


def normalize(symbol: str) -> str:
    """Return the canonical BASE_QUOTE uppercase form.

    Accepts ``btc_thb``, ``THB_BTC``, ``BTC/THB`` and ``BTCTHB``.
    """
    raw = symbol.strip().upper().replace("/", "_").replace("-", "_")
    if "_" in raw:
        left, _, right = raw.partition("_")
        if not left or not right:
            raise ValueError(f"Unrecognised symbol: {symbol!r}")
        # If the LEFT side is a known quote asset, this is QUOTE_BASE — flip it.
        # THB_THB is not a real market so the ambiguity cannot arise.
        if left in KNOWN_QUOTE_ASSETS and right not in KNOWN_QUOTE_ASSETS:
            return f"{right}_{left}"
        return f"{left}_{right}"
    for quote in KNOWN_QUOTE_ASSETS:
        if raw.endswith(quote) and len(raw) > len(quote):
            return f"{raw[: -len(quote)]}_{quote}"
    raise ValueError(f"Unrecognised symbol: {symbol!r}")


def split(symbol: str) -> tuple[str, str]:
    """Return ``(base_asset, quote_asset)`` from any accepted form."""
    base, _, quote = normalize(symbol).partition("_")
    return base, quote


def to_rest_v3(symbol: str) -> str:
    """Form used by public v3 REST and by v3 GET query parameters: ``BTC_THB``."""
    return normalize(symbol)


def to_tradingview(symbol: str) -> str:
    """Form used by GET /tradingview/history: ``BTC_THB``."""
    return normalize(symbol)


def to_websocket_stream_symbol(symbol: str) -> str:
    """Form used in websocket stream names: ``thb_btc`` (QUOTE_BASE, lowercase)."""
    base, quote = split(symbol)
    return f"{quote}_{base}".lower()


def to_private_body(symbol: str) -> str:
    """Form placed in private trading request bodies.

    Controlled by ``BITKUB_PRIVATE_SYMBOL_FORMAT``; see the module docstring.
    """
    base, quote = split(symbol)
    if settings.bitkub_private_symbol_format == "quote_base":
        return f"{quote}_{base}".lower()
    return f"{base}_{quote}".lower()


def is_quote(symbol: str, quote_asset: str) -> bool:
    return split(symbol)[1] == quote_asset.upper()
