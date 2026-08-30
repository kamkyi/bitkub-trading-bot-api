"""Bitkub error-code table and mapping onto the application exception hierarchy.

Reproduced from the official API documentation. Any non-zero ``error`` field in
a response body is an error even when the HTTP status is 200 — a detail that is
easy to miss and would otherwise let a failed order look successful.
"""

from __future__ import annotations

from app.core.errors import (
    ExchangeAuthError,
    ExchangeError,
    ExchangeRateLimitError,
    ExchangeResponseError,
    ExchangeUnavailableError,
    InsufficientBalanceError,
    ValidationError,
)

BITKUB_ERROR_CODES: dict[int, str] = {
    0: "No error",
    1: "Invalid JSON payload",
    2: "Missing X-BTK-APIKEY",
    3: "Invalid API key",
    4: "API pending for activation",
    5: "IP not allowed",
    6: "Missing / invalid signature",
    7: "Missing timestamp",
    8: "Invalid timestamp",
    9: "Invalid user / freeze withdrawal / action blocked within 24 hours",
    10: "Invalid parameter",
    11: "Invalid symbol",
    12: "Invalid amount or below minimum threshold",
    13: "Invalid rate",
    14: "Improper rate",
    15: "Amount too low",
    16: "Failed to get balance",
    17: "Wallet is empty",
    18: "Insufficient balance",
    19: "Failed to insert order into database",
    20: "Failed to deduct balance",
    21: "Invalid order for cancellation (order id or symbol not found)",
    22: "Invalid side",
    23: "Failed to update order status",
    24: "Invalid order for lookup or KYC level",
    25: "KYC level 1 is required",
    30: "Limit exceeds",
    40: "Pending withdrawal exists",
    41: "Invalid currency for withdrawal",
    42: "Address is not in whitelist",
    43: "Failed to deduct crypto or insufficient balance",
    44: "Failed to create withdrawal record",
    47: "Withdrawal exceeds maximum limit",
    48: "Invalid bank account",
    49: "Bank limit exceeds",
    50: "Pending withdrawal or transaction exists",
    51: "Withdrawal is under maintenance",
    52: "Invalid permission",
    53: "Invalid internal address",
    54: "Address has been deprecated",
    55: "Cancel only mode",
    56: "User has been suspended from purchasing",
    57: "User has been suspended from selling",
    58: "User bank account is not verified",
    61: "Endpoint does not support broker coins",
    90: "Server error (contact support)",
}

AUTH_CODES = {2, 3, 4, 5, 6, 7, 8, 52}
VALIDATION_CODES = {1, 10, 11, 12, 13, 14, 15, 22, 24, 25}
BALANCE_CODES = {16, 17, 18, 20, 43}
UNAVAILABLE_CODES = {51, 55, 56, 57, 90}
RATE_LIMIT_CODES = {30}


def describe(code: int) -> str:
    return BITKUB_ERROR_CODES.get(code, f"Unknown Bitkub error code {code}")


def raise_for_code(code: int, *, endpoint: str, payload: object = None) -> None:
    """Translate a Bitkub error code into a typed exception. Code 0 is a no-op."""
    if code == 0:
        return
    details = {"bitkub_error_code": code, "endpoint": endpoint, "response": payload}
    message = f"Bitkub {endpoint} failed: {describe(code)} (code {code})"
    if code in AUTH_CODES:
        raise ExchangeAuthError(message, details=details)
    if code in BALANCE_CODES:
        raise InsufficientBalanceError(message, details=details)
    if code in RATE_LIMIT_CODES:
        raise ExchangeRateLimitError(message, details=details)
    if code in UNAVAILABLE_CODES:
        raise ExchangeUnavailableError(message, details=details)
    if code in VALIDATION_CODES:
        raise ValidationError(message, details=details)
    raise ExchangeResponseError(message, details=details)


__all__ = [
    "BITKUB_ERROR_CODES",
    "ExchangeError",
    "describe",
    "raise_for_code",
]
