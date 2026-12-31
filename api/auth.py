"""
api/auth.py — admin authentication.

There is one admin password (INGESTION_PASSWORD). It is sent once, to
POST /auth/login, which returns a short-lived signed token; the browser keeps
the token, never the password. Admin routes accept either
`Authorization: Bearer <token>` (the frontend) or HTTP Basic with the password
(Swagger /docs and curl).

Wrong passwords are rate-limited per client IP: after MAX_FAILURES failures
within LOCKOUT_SECONDS the IP gets 429 until the window passes.

Tokens are HMAC-signed with a key derived from the password, so changing
INGESTION_PASSWORD invalidates every issued token.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import logging
import os
import secrets
import threading
import time
from collections import defaultdict, deque

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPBasic, HTTPBearer

logger = logging.getLogger(__name__)

MAX_FAILURES = int(os.getenv("AUTH_MAX_FAILURES", "5"))
LOCKOUT_SECONDS = int(os.getenv("AUTH_LOCKOUT_SECONDS", "900"))
TOKEN_TTL_SECONDS = int(os.getenv("ADMIN_TOKEN_HOURS", "12")) * 3600

# Declared only so Swagger /docs shows both login options; the header is
# parsed below so a Bearer request is not rejected by the Basic scheme.
_basic_scheme = HTTPBasic(auto_error=False)
_bearer_scheme = HTTPBearer(auto_error=False)


def _expected_password() -> str:
    return (os.getenv("INGESTION_PASSWORD") or "").strip('"')


# ── Failed-attempt limiter ────────────────────────────────────────────────────

_failures: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


def client_ip(request: Request) -> str:
    # Render puts the real client first in X-Forwarded-For.
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _recent(ip: str, now: float) -> deque:
    q = _failures[ip]
    while q and now - q[0] > LOCKOUT_SECONDS:
        q.popleft()
    return q


def _retry_after(ip: str) -> int:
    """Seconds until this IP may try again, 0 if not locked."""
    now = time.time()
    with _lock:
        q = _recent(ip, now)
        if len(q) < MAX_FAILURES:
            return 0
        return max(1, int(LOCKOUT_SECONDS - (now - q[0])))


def _record_failure(ip: str) -> None:
    with _lock:
        q = _recent(ip, time.time())
        q.append(time.time())
        if len(q) >= MAX_FAILURES:
            logger.warning("Admin login locked for %s after %d failed attempts", ip, len(q))
        # Bound memory if many IPs fail once.
        if len(_failures) > 10_000:
            for key in [k for k, v in _failures.items() if not v][:5_000]:
                _failures.pop(key, None)


def _clear_failures(ip: str) -> None:
    with _lock:
        _failures.pop(ip, None)


# ── Tokens ────────────────────────────────────────────────────────────────────

def _signing_key(password: str) -> bytes:
    return hmac.new(b"research-agent/admin-token/v1", password.encode("utf8"), hashlib.sha256).digest()


def issue_token() -> tuple[str, int]:
    expires = int(time.time()) + TOKEN_TTL_SECONDS
    payload = f"{expires}.{secrets.token_urlsafe(12)}"
    sig = hmac.new(_signing_key(_expected_password()), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{sig}", expires


def token_ok(token: str) -> bool:
    password = _expected_password()
    if not password or token.count(".") != 2:
        return False
    payload, sig = token.rsplit(".", 1)
    expected = hmac.new(_signing_key(password), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        return int(payload.split(".", 1)[0]) > time.time()
    except ValueError:
        return False


# ── Request authentication ────────────────────────────────────────────────────

def _password_from_basic(value: str) -> str | None:
    try:
        decoded = base64.b64decode(value, validate=True).decode("utf8")
    except (binascii.Error, UnicodeDecodeError):
        return None
    _, sep, password = decoded.partition(":")
    return password if sep else None


def _authenticate(request: Request) -> bool:
    """True for a valid token or password. Cached per request so a route that
    checks twice (admin gate + role) counts one failure, not two."""
    cached = getattr(request.state, "is_admin", None)
    if cached is not None:
        return cached

    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    scheme = scheme.lower()
    ok = False
    if scheme == "bearer" and value:
        ok = token_ok(value.strip())
    elif scheme == "basic" and value:
        ip = client_ip(request)
        wait = _retry_after(ip)
        if wait:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many failed attempts. Try again in {max(1, wait // 60)} min.",
                headers={"Retry-After": str(wait)},
            )
        supplied = _password_from_basic(value.strip()) or ""
        expected = _expected_password()
        ok = bool(expected) and secrets.compare_digest(supplied.encode("utf8"), expected.encode("utf8"))
        if ok:
            _clear_failures(ip)
        else:
            _record_failure(ip)
    request.state.is_admin = ok
    return ok


def verify_ingestion_password(request: Request, _b=Depends(_basic_scheme), _t=Depends(_bearer_scheme)) -> None:
    """Admin-only gate. Fails closed when no password is configured."""
    if not _expected_password():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin access is disabled: INGESTION_PASSWORD is not configured.",
        )
    if not _authenticate(request):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access restricted. Sign in as admin.",
        )


def get_role(request: Request, _b=Depends(_basic_scheme), _t=Depends(_bearer_scheme)) -> str:
    """'admin' for a valid token or password, else 'guest'. Raises only 429."""
    if not _expected_password():
        return "guest"
    return "admin" if _authenticate(request) else "guest"
