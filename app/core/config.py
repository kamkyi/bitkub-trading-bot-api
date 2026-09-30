"""Process-level configuration.

Two distinct layers of configuration exist in this system and confusing them is
a safety bug:

* **This module (environment)** — deployment facts and *safety switches* that a
  dashboard user must not be able to flip: trading mode, the live-trading
  enable flag, secrets, database location. Changing these requires shell access
  to the server and a container restart.

* **``bot_settings`` (database)** — trading *parameters*: capital, position
  sizing, limits, milestones, watchlist. Editable at runtime from the
  dashboard, validated on the backend, versioned and audited.

Environment values seed the first database settings row and are never re-read
as trading parameters afterwards.
"""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.enums import TradingMode

PLACEHOLDER_SECRETS = {
    "",
    "CHANGE_ME",
    "CHANGE_ME_TO_A_LONG_RANDOM_SECRET",
    "changeme",
    "secret",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -- application ---------------------------------------------------------
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    api_title: str = "Bitkub Trading Bot API"
    api_version: str = "0.1.0"

    # -- trading safety switches --------------------------------------------
    trading_mode: TradingMode = TradingMode.PAPER
    live_trading_enabled: bool = False
    require_live_resume_confirmation: bool = True
    # The adaptive (AUTO/MANUAL) risk & exit policy may only govern LIVE orders
    # when this is true AND the runtime setting selects it. Shell-only, like
    # LIVE_TRADING_ENABLED: a dashboard session cannot turn it on.
    adaptive_policy_live_allowed: bool = False

    paper_initial_balance_thb: Decimal = Decimal("50000")

    # -- cost model seeds ----------------------------------------------------
    trading_fee_rate: Decimal = Decimal("0.0025")
    estimated_slippage_rate: Decimal = Decimal("0.001")
    server_monthly_cost_thb: Decimal = Decimal("600")

    # -- risk defaults (seed values for the first bot_settings row) ----------
    allocated_trading_capital_thb: Decimal = Decimal("50000")
    daily_profit_milestone_thb: Decimal = Decimal("500")
    daily_max_loss_thb: Decimal = Decimal("500")
    max_position_thb: Decimal = Decimal("15000")
    max_simultaneous_positions: int = 2

    # -- market data ---------------------------------------------------------
    market_data_staleness_seconds: int = 180
    scan_interval_seconds: int = 60
    default_watchlist: str = "BTC_THB,ETH_THB,SOL_THB,XRP_THB,ADA_THB,KUB_THB,DOGE_THB"
    candle_backfill_limit: int = 400

    # -- exchange ------------------------------------------------------------
    bitkub_api_key: SecretStr = SecretStr("")
    bitkub_api_secret: SecretStr = SecretStr("")
    bitkub_rest_base_url: str = "https://api.bitkub.com"
    bitkub_ws_base_url: str = "wss://api.bitkub.com/websocket-api"
    bitkub_private_symbol_format: Literal["base_quote", "quote_base"] = "base_quote"
    bitkub_enable_websocket: bool = True
    bitkub_request_timeout_seconds: float = 15.0
    bitkub_max_retries: int = 3

    # -- persistence ---------------------------------------------------------
    database_url: str = "postgresql+psycopg://bitkub_bot:bitkub_bot@localhost:5432/bitkub_bot"
    db_pool_size: int = 5
    db_max_overflow: int = 5
    redis_url: str = "redis://localhost:6379/0"

    # -- authentication ------------------------------------------------------
    jwt_secret: SecretStr = SecretStr("")
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60
    secure_cookies: bool = False
    auth_cookie_name: str = "bkb_session"
    csrf_cookie_name: str = "bkb_csrf"
    csrf_header_name: str = "X-CSRF-Token"
    bootstrap_admin_username: str = ""
    bootstrap_admin_password: SecretStr = SecretStr("")

    # -- http ----------------------------------------------------------------
    cors_origins: str = ""

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @field_validator(
        "trading_fee_rate",
        "estimated_slippage_rate",
    )
    @classmethod
    def _rate_sane(cls, v: Decimal) -> Decimal:
        if v < 0 or v > Decimal("0.1"):
            raise ValueError("rate must be between 0 and 0.1 (10%)")
        return v

    # -- derived -------------------------------------------------------------
    @property
    def watchlist_seed(self) -> list[str]:
        return [s.strip().upper() for s in self.default_watchlist.split(",") if s.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"

    @property
    def has_exchange_credentials(self) -> bool:
        """True only when both key and secret are non-placeholder values."""
        key = self.bitkub_api_key.get_secret_value().strip()
        secret = self.bitkub_api_secret.get_secret_value().strip()
        return bool(key) and bool(secret) and key not in PLACEHOLDER_SECRETS

    @property
    def jwt_secret_is_weak(self) -> bool:
        value = self.jwt_secret.get_secret_value()
        return value in PLACEHOLDER_SECRETS or len(value) < 32

    def startup_warnings(self) -> list[str]:
        """Non-fatal configuration problems worth shouting about in the logs."""
        warnings: list[str] = []
        if self.jwt_secret_is_weak:
            warnings.append(
                "JWT_SECRET is unset, a placeholder, or shorter than 32 characters. "
                "Sessions are not secure. Generate one with: openssl rand -hex 48"
            )
        if self.trading_mode is TradingMode.LIVE and not self.live_trading_enabled:
            warnings.append(
                "TRADING_MODE=live but LIVE_TRADING_ENABLED=false. "
                "All live orders will be rejected by the live-trading guard."
            )
        if self.live_trading_enabled and not self.has_exchange_credentials:
            warnings.append(
                "LIVE_TRADING_ENABLED=true but Bitkub API credentials are missing. "
                "All live orders will be rejected."
            )
        return warnings

    def fatal_config_errors(self) -> list[str]:
        """Configuration that must abort startup in production."""
        errors: list[str] = []
        if self.is_production and self.jwt_secret_is_weak:
            errors.append("JWT_SECRET must be a strong random value in production.")
        return errors


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
