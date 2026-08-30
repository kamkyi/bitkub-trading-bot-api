"""Candle storage integrity, password/JWT handling and log redaction."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from app.core.enums import Timeframe
from app.exchanges.base import OHLCV
from app.services import candle_store


def candle(offset_minutes: int, close: str = "100", volume: str = "10") -> OHLCV:
    base = datetime(2026, 1, 1, tzinfo=UTC)
    return OHLCV(
        open_time=base + timedelta(minutes=offset_minutes),
        open=Decimal(close), high=Decimal(close), low=Decimal(close),
        close=Decimal(close), volume=Decimal(volume),
    )


# --- candle storage -----------------------------------------------------------


def test_upsert_stores_candles(db, session_factory):
    written = candle_store.upsert_candles(
        db, "BTC_THB", Timeframe.M5, [candle(0), candle(5), candle(10)]
    )
    db.commit()
    assert written == 3
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 3


def test_reingesting_the_same_window_does_not_duplicate(db, session_factory):
    """REST backfill overlapping a websocket update must be idempotent."""
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0), candle(5)])
    db.commit()
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0), candle(5), candle(10)])
    db.commit()
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 3


def test_reingest_updates_the_previously_open_candle(db, session_factory):
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0, close="100")])
    db.commit()
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0, close="105")])
    db.commit()
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 1
    latest = candle_store.latest_close(db, "BTC_THB", Timeframe.M5)
    assert latest is not None and latest[0] == Decimal("105")


def test_timeframes_are_stored_independently(db, session_factory):
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0)])
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.H1, [candle(0)])
    db.commit()
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 1
    assert candle_store.count(db, "BTC_THB", Timeframe.H1) == 1


def test_symbols_are_stored_independently(db, session_factory):
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, [candle(0)])
    candle_store.upsert_candles(db, "ETH_THB", Timeframe.M5, [candle(0)])
    db.commit()
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 1
    assert candle_store.count(db, "ETH_THB", Timeframe.M5) == 1


def test_out_of_order_candles_are_sorted_on_read(db, session_factory):
    candle_store.upsert_candles(
        db, "BTC_THB", Timeframe.M5, [candle(10, "3"), candle(0, "1"), candle(5, "2")]
    )
    db.commit()
    frame = candle_store.load_frame(db, "BTC_THB", Timeframe.M5)
    assert list(frame["close"]) == [1.0, 2.0, 3.0]
    assert frame["open_time"].is_monotonic_increasing


def test_load_frame_returns_the_most_recent_window(db, session_factory):
    candles = [candle(i * 5, close=str(100 + i)) for i in range(50)]
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, candles)
    db.commit()
    frame = candle_store.load_frame(db, "BTC_THB", Timeframe.M5, limit=10)
    assert len(frame) == 10
    assert frame["close"].iloc[-1] == 149.0  # newest kept


def test_empty_series_returns_an_empty_frame(db, session_factory):
    frame = candle_store.load_frame(db, "NOTHING_THB", Timeframe.M5)
    assert frame.empty
    assert candle_store.latest_open_time(db, "NOTHING_THB", Timeframe.M5) is None


def test_empty_upsert_is_a_no_op(db, session_factory):
    assert candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, []) == 0


def test_prune_keeps_the_newest_candles(db, session_factory):
    candles = [candle(i * 5) for i in range(30)]
    candle_store.upsert_candles(db, "BTC_THB", Timeframe.M5, candles)
    db.commit()
    removed = candle_store.prune(db, "BTC_THB", Timeframe.M5, keep=10)
    db.commit()
    assert removed == 20
    assert candle_store.count(db, "BTC_THB", Timeframe.M5) == 10


def test_timeframe_metadata():
    assert Timeframe.M5.seconds == 300
    assert Timeframe.H1.seconds == 3600
    assert Timeframe.H1.bitkub_resolution == "60"
    assert Timeframe.D1.bitkub_resolution == "1D"


# --- passwords ----------------------------------------------------------------


def test_password_hash_is_not_the_plaintext():
    from app.core.security import hash_password

    encoded = hash_password("a-real-password")
    assert "a-real-password" not in encoded
    assert encoded.startswith("scrypt$")


def test_password_hashes_are_salted():
    from app.core.security import hash_password

    assert hash_password("same") != hash_password("same")


def test_password_verification():
    from app.core.security import hash_password, verify_password

    encoded = hash_password("correct-horse")
    assert verify_password("correct-horse", encoded) is True
    assert verify_password("wrong-horse", encoded) is False


def test_malformed_hash_never_verifies():
    from app.core.security import verify_password

    for bad in ("", "garbage", "scrypt$bad", "bcrypt$1$2$3$4$5"):
        assert verify_password("anything", bad) is False


def test_password_policy():
    from app.core.security import password_problems

    assert password_problems("a-perfectly-fine-password") == []
    assert password_problems("short") != []
    assert password_problems("1234567890123") != []
    assert password_problems("password") != []


# --- tokens -------------------------------------------------------------------


def test_access_token_round_trip():
    from app.core.security import create_access_token, decode_access_token

    token, expires_at = create_access_token("operator", extra={"role": "admin"})
    payload = decode_access_token(token)
    assert payload["sub"] == "operator"
    assert payload["role"] == "admin"
    assert expires_at > datetime.now(UTC)


def test_tampered_token_is_rejected():
    from app.core.errors import AuthenticationError
    from app.core.security import create_access_token, decode_access_token

    token, _ = create_access_token("operator")
    with pytest.raises(AuthenticationError):
        decode_access_token(token[:-4] + "AAAA")


def test_expired_token_is_rejected(monkeypatch):
    from app.core import security
    from app.core.config import Settings
    from app.core.errors import AuthenticationError

    monkeypatch.setattr(
        security, "settings",
        Settings(access_token_expire_minutes=-1, jwt_secret="x" * 48),
    )
    token, _ = security.create_access_token("operator")
    with pytest.raises(AuthenticationError):
        security.decode_access_token(token)


def test_csrf_tokens_compare_safely():
    from app.core.security import csrf_tokens_match, generate_csrf_token

    token = generate_csrf_token()
    assert csrf_tokens_match(token, token) is True
    assert csrf_tokens_match(token, "other") is False
    assert csrf_tokens_match(None, token) is False
    assert csrf_tokens_match(token, None) is False


# --- log redaction ------------------------------------------------------------


def test_sensitive_keys_are_redacted_in_structures():
    from app.core.logging import REDACTED, redact_value

    payload = {
        "api_secret": "super-secret",
        "bitkub_api_key": "key-123",
        "password": "hunter2",
        "authorization": "Bearer abc.def",
        "X-BTK-SIGN": "deadbeef",
        "symbol": "BTC_THB",
        "nested": {"jwt_secret": "s3cr3t", "amount": "10000"},
        "list": [{"token": "abc"}],
    }
    cleaned = redact_value(payload)
    serialised = str(cleaned)
    for secret in ("super-secret", "key-123", "hunter2", "deadbeef", "s3cr3t", "abc.def"):
        assert secret not in serialised
    # Non-sensitive fields survive.
    assert cleaned["symbol"] == "BTC_THB"
    assert cleaned["nested"]["amount"] == "10000"
    assert cleaned["api_secret"] == REDACTED
    assert cleaned["list"][0]["token"] == REDACTED


def test_inline_secrets_in_messages_are_redacted():
    from app.core.logging import redact_text

    assert "abc123" not in redact_text("failed with api_secret=abc123 while trading")
    assert "xyz789" not in redact_text('{"password": "xyz789"}')
    assert "tok.en.value" not in redact_text("Authorization: Bearer tok.en.value")


def test_audit_records_are_redacted_before_persisting(db, session_factory):
    from app.core.enums import AuditEvent
    from app.services import audit

    entry = audit.record(
        db, AuditEvent.ORDER_SUBMITTED, "test order",
        data={"api_secret": "leaked", "symbol": "BTC_THB"},
    )
    db.commit()
    assert entry.data["api_secret"] != "leaked"
    assert entry.data["symbol"] == "BTC_THB"


def test_json_formatter_redacts_extra_context():
    import json
    import logging

    from app.core.logging import JsonFormatter

    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="placing order", args=(), exc_info=None,
    )
    record.api_secret = "leaked-secret"
    record.symbol = "BTC_THB"
    payload = json.loads(JsonFormatter().format(record))
    assert "leaked-secret" not in json.dumps(payload)
    assert payload["context"]["symbol"] == "BTC_THB"


def test_settings_never_expose_secret_values_in_repr():
    from app.core.config import Settings

    cfg = Settings(
        bitkub_api_secret="a-very-secret-value",
        jwt_secret="another-secret-value",
        postgres_password="db-password",
    )
    assert "a-very-secret-value" not in repr(cfg)
    assert "another-secret-value" not in repr(cfg)
    # The value is still retrievable where it is genuinely needed.
    assert cfg.bitkub_api_secret.get_secret_value() == "a-very-secret-value"


def test_placeholder_credentials_are_not_treated_as_configured():
    from app.core.config import Settings

    assert Settings(bitkub_api_key="", bitkub_api_secret="").has_exchange_credentials is False
    assert (
        Settings(bitkub_api_key="CHANGE_ME", bitkub_api_secret="CHANGE_ME").has_exchange_credentials
        is False
    )
    assert (
        Settings(bitkub_api_key="real-key", bitkub_api_secret="real-secret").has_exchange_credentials
        is True
    )


def test_weak_jwt_secret_is_detected():
    from app.core.config import Settings

    assert Settings(jwt_secret="CHANGE_ME_TO_A_LONG_RANDOM_SECRET").jwt_secret_is_weak is True
    assert Settings(jwt_secret="short").jwt_secret_is_weak is True
    assert Settings(jwt_secret="x" * 64).jwt_secret_is_weak is False


def test_production_refuses_a_weak_jwt_secret():
    from app.core.config import Settings

    cfg = Settings(app_env="production", jwt_secret="CHANGE_ME")
    assert cfg.fatal_config_errors()
