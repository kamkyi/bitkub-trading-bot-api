"""FastAPI dependencies: authentication, CSRF and shared services.

Session tokens are carried in an ``HttpOnly``, ``SameSite=Strict`` cookie rather
than in ``localStorage``, so a cross-site script cannot read them. Because a
cookie is sent automatically, mutating requests additionally require a
double-submit CSRF token: a readable cookie whose value must be echoed in the
``X-CSRF-Token`` header. Only a page on the same origin can do that.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.errors import AuthenticationError, AuthorizationError
from app.core.security import csrf_tokens_match, decode_access_token
from app.db.models import User
from app.db.session import get_db

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


def db_session() -> Iterator[Session]:
    yield from get_db()


DbSession = Annotated[Session, Depends(db_session)]


def get_current_user(request: Request, db: DbSession) -> User:
    token = request.cookies.get(settings.auth_cookie_name)
    if not token:
        raise AuthenticationError("Not authenticated.")
    payload = decode_access_token(token)
    username = payload.get("sub")
    if not username:
        raise AuthenticationError("Invalid session.")
    user = db.execute(select(User).where(User.username == username)).scalars().first()
    if user is None or not user.is_active:
        raise AuthenticationError("Account is not active.")
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]


def require_csrf(request: Request) -> None:
    """Double-submit CSRF check on every state-changing request."""
    if request.method in SAFE_METHODS:
        return
    cookie = request.cookies.get(settings.csrf_cookie_name)
    header = request.headers.get(settings.csrf_header_name)
    if not csrf_tokens_match(cookie, header):
        raise AuthorizationError(
            "CSRF validation failed. Reload the dashboard and try again."
        )


def require_admin(user: CurrentUser) -> User:
    if user.role != "admin":
        raise AuthorizationError("This operation requires an administrator account.")
    return user


AdminUser = Annotated[User, Depends(require_admin)]
# Applied at the router level to every mutating trading endpoint.
CsrfProtected = Depends(require_csrf)


def user_count(db: Session) -> int:
    return int(db.execute(select(func.count(User.id))).scalar_one())


def set_auth_cookies(response: Response, token: str, csrf_token: str, max_age: int) -> None:
    response.set_cookie(
        settings.auth_cookie_name,
        token,
        max_age=max_age,
        httponly=True,            # unreadable from JavaScript
        secure=settings.secure_cookies,
        samesite="strict",
        path="/",
    )
    response.set_cookie(
        settings.csrf_cookie_name,
        csrf_token,
        max_age=max_age,
        httponly=False,           # must be readable so the SPA can echo it
        secure=settings.secure_cookies,
        samesite="strict",
        path="/",
    )


def clear_auth_cookies(response: Response) -> None:
    response.delete_cookie(settings.auth_cookie_name, path="/")
    response.delete_cookie(settings.csrf_cookie_name, path="/")
