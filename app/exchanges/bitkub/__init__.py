"""Bitkub exchange integration.

Module layout mirrors the API surface so each concern stays small and testable:

* ``symbols``   — the three conflicting symbol orderings Bitkub uses
* ``auth``      — HMAC-SHA256 request signing (v3 and v4)
* ``ratelimit`` — per-endpoint token buckets from the documented limits
* ``client``    — shared HTTP transport, retries, envelope unwrapping
* ``errors``    — the documented error-code table
* ``public``    — public market data (no credentials required)
* ``account``   — private read-only balances
* ``trading``   — private order placement (guarded)
* ``websocket`` — real-time ticker stream
"""

from app.exchanges.bitkub.account import BitkubAccountClient
from app.exchanges.bitkub.client import BitkubHTTPClient
from app.exchanges.bitkub.public import BitkubMarketDataClient
from app.exchanges.bitkub.trading import BitkubTradingClient
from app.exchanges.bitkub.websocket import BitkubWebSocketClient

__all__ = [
    "BitkubAccountClient",
    "BitkubHTTPClient",
    "BitkubMarketDataClient",
    "BitkubTradingClient",
    "BitkubWebSocketClient",
]
