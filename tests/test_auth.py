"""Admin auth: token login, failed-attempt lockout, guest limits."""
import time

import pytest
from fastapi.testclient import TestClient

import api.main as main
from api import auth

PW = "Correct-Horse-9!"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("INGESTION_PASSWORD", PW)
    auth._failures.clear()
    yield TestClient(main.app)
    auth._failures.clear()


def _login(client, pw=PW):
    return client.post("/auth/login", auth=("user", pw))


def test_login_returns_token_not_password(client):
    r = _login(client)
    assert r.status_code == 200
    body = r.json()
    assert body["role"] == "admin" and body["expires_at"] > time.time()
    assert PW not in body["token"]
    assert auth.token_ok(body["token"])


def test_token_opens_admin_routes(client, monkeypatch):
    monkeypatch.setattr(main.chat_store, "enabled", lambda: False)
    token = _login(client).json()["token"]
    assert client.get("/api/chats", headers={"Authorization": f"Bearer {token}"}).status_code == 200
    assert client.get("/api/chats").status_code == 401
    assert client.get("/api/chats", headers={"Authorization": "Bearer 1.x.forged"}).status_code == 401


def test_tampered_or_expired_token_rejected(client, monkeypatch):
    token = _login(client).json()["token"]
    exp, nonce, sig = token.split(".")
    assert not auth.token_ok(f"{int(exp) + 9999}.{nonce}.{sig}")   # extended expiry
    monkeypatch.setattr(auth.time, "time", lambda: int(exp) + 1)
    assert not auth.token_ok(token)


def test_password_change_invalidates_tokens(client, monkeypatch):
    token = _login(client).json()["token"]
    monkeypatch.setenv("INGESTION_PASSWORD", "another-password-123")
    assert not auth.token_ok(token)


def test_lockout_after_repeated_failures(client):
    for _ in range(auth.MAX_FAILURES):
        assert _login(client, "wrong").status_code == 401
    r = _login(client)   # even the right password is refused while locked
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) > 0


def test_lockout_is_per_ip(client):
    for _ in range(auth.MAX_FAILURES):
        client.post("/auth/login", auth=("u", "wrong"), headers={"X-Forwarded-For": "1.1.1.1"})
    assert client.post("/auth/login", auth=("u", PW), headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 429
    assert client.post("/auth/login", auth=("u", PW), headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 200


def test_success_resets_failure_count(client):
    for _ in range(auth.MAX_FAILURES - 1):
        _login(client, "wrong")
    assert _login(client).status_code == 200
    assert _login(client, "wrong").status_code == 401   # count restarted, not locked


def test_fails_closed_without_password(client, monkeypatch):
    monkeypatch.delenv("INGESTION_PASSWORD")
    assert client.get("/api/chats", auth=("u", "")).status_code == 503
    assert _login(client, "").status_code == 401
