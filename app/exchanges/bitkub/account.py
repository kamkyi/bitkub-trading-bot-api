"""Bitkub private account data (read-only).

Uses ``GET /api/v4/wallet/balances``. The v3 equivalents
(``/api/v3/market/wallet`` and ``/api/v3/market/balances``) were deprecated on
09 June 2026 in favour of the v4 wallet endpoints, per the official docs.

This client never places, cancels or modifies an order, and there is no
withdrawal method anywhere in this codebase.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from app.core.errors import ExchangeResponseError
from app.core.logging import get_logger
from app.exchanges.base import Balance, ExchangeAccountClient
from app.exchanges.bitkub.client import BitkubHTTPClient
from app.exchanges.bitkub.public import to_decimal

logger = get_logger(__name__)

WALLET_BALANCES_PATH = "/api/v4/wallet/balances"


class BitkubAccountClient(ExchangeAccountClient):
    def __init__(self, http: BitkubHTTPClient | None = None) -> None:
        self._http = http or BitkubHTTPClient()

    @property
    def has_credentials(self) -> bool:
        return self._http.has_credentials

    async def get_balances(self) -> dict[str, Balance]:
        """Return ``{"THB": Balance(...), "BTC": Balance(...)}``.

        Raises rather than returning an empty dict when the balance cannot be
        determined: "unknown balance" must never be mistaken for "zero balance"
        by the risk manager.
        """
        data: Any = await self._http.request(
            "GET", WALLET_BALANCES_PATH, params={"segment": "funding"}, signed=True
        )
        if not isinstance(data, list):
            raise ExchangeResponseError(
                "Bitkub wallet/balances returned an unexpected shape",
                details={"path": WALLET_BALANCES_PATH},
            )

        balances: dict[str, Balance] = {}
        for entry in data:
            if not isinstance(entry, dict):
                continue
            currency = str(entry.get("currency") or "").upper()
            if not currency:
                continue
            available = to_decimal(entry.get("available"), Decimal("0")) or Decimal("0")
            reserved = to_decimal(entry.get("reserved"), Decimal("0")) or Decimal("0")
            balances[currency] = Balance(currency=currency, available=available, reserved=reserved)

        if not balances:
            raise ExchangeResponseError(
                "Bitkub wallet/balances returned no currencies; treating balance as UNKNOWN",
                details={"path": WALLET_BALANCES_PATH},
            )
        logger.info("bitkub.balances_fetched", extra={"currencies": sorted(balances)})
        return balances
