"""
graph/aura.py — wake a paused Neo4j Aura instance through the Aura API.

Aura Free pauses itself after ~72 hours without activity and refuses
connections until resumed. With AURA_CLIENT_ID / AURA_CLIENT_SECRET set
(console → Account → API keys), the backend resumes it automatically on the
next visit instead of someone clicking Resume in the console. Without the
keys every function here is a no-op.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import httpx

from config import cfg

logger = logging.getLogger(__name__)

API = "https://api.neo4j.io"
_lock = threading.Lock()
_token: tuple[str, float] | None = None      # (access token, expiry epoch)
_last_status: tuple[str, float] | None = None  # (status, checked-at epoch)
STATUS_CACHE_SECONDS = 15


def enabled() -> bool:
    return bool(cfg.AURA_CLIENT_ID and cfg.AURA_CLIENT_SECRET and instance_id())


def instance_id() -> str:
    """AURA_INSTANCE_ID, else the id in neo4j+s://<id>.databases.neo4j.io."""
    if cfg.AURA_INSTANCE_ID:
        return cfg.AURA_INSTANCE_ID
    m = re.match(r"^[a-z0-9+]+://([a-z0-9]+)\.databases\.neo4j\.io", cfg.NEO4J_URI or "")
    return m.group(1) if m else ""


def _access_token(client: httpx.Client) -> str:
    global _token
    if _token and _token[1] - 60 > time.time():
        return _token[0]
    r = client.post(
        f"{API}/oauth/token",
        auth=(cfg.AURA_CLIENT_ID, cfg.AURA_CLIENT_SECRET),
        data={"grant_type": "client_credentials"},
    )
    r.raise_for_status()
    body = r.json()
    _token = (body["access_token"], time.time() + float(body.get("expires_in", 3600)))
    return _token[0]


def status() -> str:
    """Instance status: running | paused | resuming | ... | unknown."""
    global _last_status
    if not enabled():
        return "unknown"
    if _last_status and time.time() - _last_status[1] < STATUS_CACHE_SECONDS:
        return _last_status[0]
    try:
        with httpx.Client(timeout=10) as client:
            r = client.get(
                f"{API}/v1/instances/{instance_id()}",
                headers={"Authorization": f"Bearer {_access_token(client)}"},
            )
            r.raise_for_status()
            value = r.json()["data"]["status"]
    except Exception as exc:  # noqa: BLE001
        logger.warning("Aura status check failed: %s", exc)
        value = "unknown"
    _last_status = (value, time.time())
    return value


def wake() -> str:
    """Resume the instance if it is paused. Returns the status after the
    call. Safe to call on every failed connection: only one resume request
    is sent, and the status is cached briefly between visitors."""
    global _last_status
    with _lock:
        current = status()
        if current != "paused":
            return current
        try:
            with httpx.Client(timeout=10) as client:
                r = client.post(
                    f"{API}/v1/instances/{instance_id()}/resume",
                    headers={"Authorization": f"Bearer {_access_token(client)}"},
                )
                r.raise_for_status()
            logger.info("Aura instance %s was paused; resume requested", instance_id())
            _last_status = ("resuming", time.time())
            return "resuming"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Aura resume failed: %s", exc)
            return current
