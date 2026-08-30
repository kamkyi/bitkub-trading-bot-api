"""Application exception hierarchy.

Every exception that can reach an order-placement path is designed to be
*fail-closed*: callers treat any of these as "do not trade".
"""

from __future__ import annotations

from typing import Any


class BotError(Exception):
    """Base class for all application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {"error": self.code, "message": self.message, "details": self.details}


class ConfigurationError(BotError):
    code = "configuration_error"
    status_code = 500


class ValidationError(BotError):
    code = "validation_error"
    status_code = 422


class NotFoundError(BotError):
    code = "not_found"
    status_code = 404


class ConflictError(BotError):
    code = "conflict"
    status_code = 409


class AuthenticationError(BotError):
    code = "authentication_required"
    status_code = 401


class AuthorizationError(BotError):
    code = "forbidden"
    status_code = 403


# --- exchange -----------------------------------------------------------------


class ExchangeError(BotError):
    code = "exchange_error"
    status_code = 502


class ExchangeUnavailableError(ExchangeError):
    code = "exchange_unavailable"
    status_code = 503


class ExchangeRateLimitError(ExchangeError):
    code = "exchange_rate_limited"
    status_code = 429


class ExchangeAuthError(ExchangeError):
    code = "exchange_auth_error"
    status_code = 502


class ExchangeResponseError(ExchangeError):
    """Bitkub returned a non-zero `error` code or an unparseable body."""

    code = "exchange_response_error"


class UnsupportedOperationError(BotError):
    code = "unsupported_operation"
    status_code = 501


# --- trading ------------------------------------------------------------------


class TradingError(BotError):
    code = "trading_error"
    status_code = 400


class LiveTradingNotAllowedError(TradingError):
    """Raised by the central live-trading guard. Never caught to fall back to paper."""

    code = "live_trading_not_allowed"
    status_code = 403


class RiskRejectedError(TradingError):
    code = "risk_rejected"
    status_code = 409


class StaleMarketDataError(TradingError):
    code = "stale_market_data"
    status_code = 409


class EmergencyStopActiveError(TradingError):
    code = "emergency_stop_active"
    status_code = 423


class DuplicateOrderError(TradingError):
    code = "duplicate_order"
    status_code = 409


class LockUnavailableError(TradingError):
    """Could not acquire the per-symbol lock — another worker holds it, or Redis is down."""

    code = "lock_unavailable"
    status_code = 409


class InsufficientBalanceError(TradingError):
    code = "insufficient_balance"
    status_code = 409
