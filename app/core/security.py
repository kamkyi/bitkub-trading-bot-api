"""Password hashing, JWT issuance/verification and CSRF token helpers.

Password hashing uses ``hashlib.scrypt`` from the standard library: memory-hard,
no third-party dependency that can silently break, and the stored format carries
its own parameters so the cost can be raised later without invalidating existing
hashes. The scheme prefix leaves room for a future argon2 migration.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from app.core.config import settings
from app.core.errors import AuthenticationError

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16

MIN_PASSWORD_LENGTH = 10


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64d(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def hash_password(password: str) -> str:
    """Return an encoded hash. The plaintext is never stored or logged."""
    if not password:
        raise ValueError("password must not be empty")
    salt = secrets.token_bytes(_SALT_BYTES)
    dk = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P, dklen=_SCRYPT_DKLEN
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64e(salt)}${_b64e(dk)}"


def verify_password(password: str, encoded: str) -> bool:
    """Constant-time verification. Returns False on any malformed hash."""
    try:
        scheme, n_s, r_s, p_s, salt_s, hash_s = encoded.split("$")
        if scheme != "scrypt":
            return False
        dk = hashlib.scrypt(
            password.encode("utf-8"),
            salt=_b64d(salt_s),
            n=int(n_s),
            r=int(r_s),
            p=int(p_s),
            dklen=len(_b64d(hash_s)),
        )
    except (ValueError, TypeError, MemoryError):
        return False
    return hmac.compare_digest(dk, _b64d(hash_s))


def password_problems(password: str) -> list[str]:
    """Minimum viable password policy, enforced on the backend."""
    problems: list[str] = []
    if len(password) < MIN_PASSWORD_LENGTH:
        problems.append(f"must be at least {MIN_PASSWORD_LENGTH} characters")
    if password.isdigit():
        problems.append("must not be only digits")
    if password.lower() in {"password", "changeme", "administrator", "bitkubbot"}:
        problems.append("is too common")
    return problems


def _jwt_key() -> str:
    key = settings.jwt_secret.get_secret_value()
    if not key:
        # Never sign with an empty key. A random per-process key means tokens
        # simply do not survive a restart, which fails closed.
        key = secrets.token_hex(48)
    return key


def create_access_token(subject: str, *, extra: dict[str, Any] | None = None) -> tuple[str, datetime]:
    now = datetime.now(UTC)
    expires_at = now + timedelta(minutes=settings.access_token_expire_minutes)
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "jti": secrets.token_hex(8),
        "typ": "access",
    }
    if extra:
        payload.update(extra)
    token = jwt.encode(payload, _jwt_key(), algorithm=settings.jwt_algorithm)
    return token, expires_at


def decode_access_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, _jwt_key(), algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Session expired. Please sign in again.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid session.") from exc
    if payload.get("typ") != "access":
        raise AuthenticationError("Invalid session.")
    return payload


def generate_csrf_token() -> str:
    return secrets.token_urlsafe(32)


def csrf_tokens_match(cookie_value: str | None, header_value: str | None) -> bool:
    if not cookie_value or not header_value:
        return False
    return hmac.compare_digest(cookie_value, header_value)
