"""Bitkub request signing (v3 and v4 share the same scheme).

From the official documentation, the string to sign is the concatenation::

    {TIMESTAMP}{METHOD}{PATH}{QUERY_STRING_WITH_LEADING_?}{JSON_BODY}

signed with HMAC-SHA256 using the API secret, hex encoded, and sent as
``X-BTK-SIGN`` alongside ``X-BTK-APIKEY`` and ``X-BTK-TIMESTAMP``.

Documented examples::

    1699381086593GET/api/v3/market/my-order-history?sym=BTC_THB
    1699376552354POST/api/v3/market/place-bid{"sym":"thb_btc","amt":1000,"rat":10,"typ":"limit"}

The body is signed *exactly as transmitted*, so this module returns the encoded
body string and the caller must send those same bytes rather than re-serialising.

Nothing in this module ever logs, returns or stores the secret.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass
from urllib.parse import urlencode


@dataclass(frozen=True, slots=True)
class SignedRequest:
    headers: dict[str, str]
    query_string: str
    body: str | None

    def redacted(self) -> dict[str, str]:
        """Header view that is safe to log."""
        return {
            k: ("***REDACTED***" if k.lower() in {"x-btk-apikey", "x-btk-sign"} else v)
            for k, v in self.headers.items()
        }


def encode_body(payload: dict[str, object] | None) -> str | None:
    """Compact JSON with no spaces — matches the documented signing examples."""
    if payload is None:
        return None
    return json.dumps(payload, separators=(",", ":"), sort_keys=False)


def encode_query(params: dict[str, object] | None) -> str:
    """Return ``?a=1&b=2`` or an empty string. Order is preserved."""
    if not params:
        return ""
    filtered = {k: v for k, v in params.items() if v is not None}
    if not filtered:
        return ""
    return "?" + urlencode(filtered)


def build_signature_payload(
    *, timestamp_ms: int, method: str, path: str, query_string: str, body: str | None
) -> str:
    return f"{timestamp_ms}{method.upper()}{path}{query_string}{body or ''}"


def sign(secret: str, message: str) -> str:
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def build_signed_request(
    *,
    api_key: str,
    api_secret: str,
    timestamp_ms: int,
    method: str,
    path: str,
    params: dict[str, object] | None = None,
    payload: dict[str, object] | None = None,
) -> SignedRequest:
    """Produce headers plus the exact query string and body that were signed."""
    if not api_key or not api_secret:
        # Fail closed: never emit an unsigned request to a private endpoint.
        raise ValueError("Bitkub API credentials are required for private endpoints")

    query_string = encode_query(params)
    body = encode_body(payload)
    message = build_signature_payload(
        timestamp_ms=timestamp_ms, method=method, path=path, query_string=query_string, body=body
    )
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "X-BTK-APIKEY": api_key,
        "X-BTK-TIMESTAMP": str(timestamp_ms),
        "X-BTK-SIGN": sign(api_secret, message),
    }
    return SignedRequest(headers=headers, query_string=query_string, body=body)
