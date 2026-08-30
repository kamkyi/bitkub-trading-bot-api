"""Authentication endpoints."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select

from app.api.deps import (
    CurrentUser,
    DbSession,
    clear_auth_cookies,
    require_csrf,
    set_auth_cookies,
    user_count,
)
from app.core.enums import AuditEvent, Severity
from app.core.errors import AuthenticationError, ConflictError, ValidationError
from app.core.logging import get_logger
from app.core.security import (
    create_access_token,
    generate_csrf_token,
    hash_password,
    password_problems,
    verify_password,
)
from app.db.base import utcnow
from app.db.models import User
from app.services import audit

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

MAX_FAILED_LOGINS = 8
LOCKOUT_MINUTES = 15


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")
    password: str = Field(min_length=1, max_length=256)


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=1, max_length=256)


class UserOut(BaseModel):
    username: str
    role: str
    mfa_enabled: bool
    last_login_at: str | None = None


@router.get("/bootstrap-status")
def bootstrap_status(db: DbSession) -> dict[str, Any]:
    """Whether a first account still needs to be created."""
    return {"needs_bootstrap": user_count(db) == 0}


@router.post("/bootstrap", status_code=201)
def bootstrap(payload: Credentials, db: DbSession) -> dict[str, Any]:
    """Create the first operator account.

    Only works while the users table is empty, so this cannot be used to add an
    account to a running deployment.
    """
    if user_count(db) > 0:
        raise ConflictError("An account already exists. Sign in instead.")
    problems = password_problems(payload.password)
    if problems:
        raise ValidationError("Password is not acceptable: " + "; ".join(problems))

    user = User(
        username=payload.username,
        password_hash=hash_password(payload.password),
        role="admin",
    )
    db.add(user)
    db.flush()
    audit.record(
        db,
        AuditEvent.AUTH_EVENT,
        f"First operator account '{payload.username}' created.",
        actor=payload.username,
        severity=Severity.CRITICAL,
    )
    db.commit()
    logger.info("auth.bootstrap", extra={"username": payload.username})
    return {"created": True, "username": user.username}


@router.post("/login")
def login(payload: Credentials, request: Request, response: Response, db: DbSession) -> dict[str, Any]:
    user = db.execute(select(User).where(User.username == payload.username)).scalars().first()
    now = datetime.now(UTC)

    if user is not None and user.locked_until is not None:
        locked_until = user.locked_until
        if locked_until.tzinfo is None:
            locked_until = locked_until.replace(tzinfo=UTC)
        if now < locked_until:
            raise AuthenticationError(
                f"Account is temporarily locked until {locked_until.isoformat()}."
            )

    # Always run a verification so a missing user and a wrong password take a
    # similar amount of time.
    stored = user.password_hash if user else hash_password("placeholder-not-a-real-account")
    valid = verify_password(payload.password, stored) and user is not None and user.is_active

    if not valid:
        if user is not None:
            user.failed_login_count += 1
            if user.failed_login_count >= MAX_FAILED_LOGINS:
                user.locked_until = now + timedelta(minutes=LOCKOUT_MINUTES)
                audit.record(
                    db,
                    AuditEvent.AUTH_EVENT,
                    f"Account '{user.username}' locked after repeated failed sign-ins.",
                    actor=user.username,
                    severity=Severity.CRITICAL,
                )
            db.commit()
        logger.warning(
            "auth.login_failed",
            extra={"username": payload.username, "client": request.client.host if request.client else None},
        )
        raise AuthenticationError("Incorrect username or password.")

    assert user is not None
    user.failed_login_count = 0
    user.locked_until = None
    user.last_login_at = utcnow()

    token, expires_at = create_access_token(user.username, extra={"role": user.role})
    csrf_token = generate_csrf_token()
    max_age = int((expires_at - now).total_seconds())
    set_auth_cookies(response, token, csrf_token, max_age)

    audit.record(
        db,
        AuditEvent.AUTH_EVENT,
        f"Operator '{user.username}' signed in.",
        actor=user.username,
    )
    db.commit()
    logger.info("auth.login", extra={"username": user.username})
    return {
        "user": {"username": user.username, "role": user.role, "mfa_enabled": user.mfa_enabled},
        "expires_at": expires_at.isoformat(),
    }


@router.post("/logout")
def logout(request: Request, response: Response, db: DbSession) -> dict[str, Any]:
    require_csrf(request)
    clear_auth_cookies(response)
    return {"logged_out": True}


@router.get("/me", response_model=UserOut)
def me(user: CurrentUser) -> UserOut:
    return UserOut(
        username=user.username,
        role=user.role,
        mfa_enabled=user.mfa_enabled,
        last_login_at=user.last_login_at.isoformat() if user.last_login_at else None,
    )


@router.post("/change-password")
def change_password(
    payload: PasswordChange, request: Request, response: Response, user: CurrentUser, db: DbSession
) -> dict[str, Any]:
    require_csrf(request)
    if not verify_password(payload.current_password, user.password_hash):
        raise AuthenticationError("The current password is incorrect.")
    problems = password_problems(payload.new_password)
    if problems:
        raise ValidationError("New password is not acceptable: " + "; ".join(problems))

    user.password_hash = hash_password(payload.new_password)
    audit.record(
        db,
        AuditEvent.AUTH_EVENT,
        f"Operator '{user.username}' changed their password.",
        actor=user.username,
        severity=Severity.WARNING,
    )
    db.commit()
    # Force re-authentication with the new credentials.
    clear_auth_cookies(response)
    return {"changed": True, "reauthentication_required": True}
