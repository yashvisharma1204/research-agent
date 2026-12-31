"""Waking databases after idle: Aura resume logic and /health states."""
import pytest
from fastapi.testclient import TestClient

import api.main as main
from config import cfg
from graph import aura
from utils import chat_store


@pytest.fixture(autouse=True)
def _reset_aura(monkeypatch):
    monkeypatch.setattr(aura, "_last_status", None)
    monkeypatch.setattr(cfg, "AURA_INSTANCE_ID", "")
    yield


def test_instance_id_from_uri(monkeypatch):
    monkeypatch.setattr(cfg, "NEO4J_URI", "neo4j+s://e0c08780.databases.neo4j.io")
    assert aura.instance_id() == "e0c08780"
    monkeypatch.setattr(cfg, "AURA_INSTANCE_ID", "override1")
    assert aura.instance_id() == "override1"
    monkeypatch.setattr(cfg, "AURA_INSTANCE_ID", "")
    monkeypatch.setattr(cfg, "NEO4J_URI", "bolt://localhost:7687")
    assert aura.instance_id() == ""


def test_wake_is_noop_without_keys(monkeypatch):
    monkeypatch.setattr(cfg, "AURA_CLIENT_ID", "")
    assert not aura.enabled()
    assert aura.wake() == "unknown"


def test_wake_resumes_only_when_paused(monkeypatch):
    calls = []
    monkeypatch.setattr(aura, "status", lambda: "paused")

    class FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def post(self, url, **k):
            calls.append(url)
            class R:
                def raise_for_status(self): pass
            return R()

    monkeypatch.setattr(aura.httpx, "Client", FakeClient)
    monkeypatch.setattr(aura, "_access_token", lambda client: "tok")
    monkeypatch.setattr(cfg, "AURA_INSTANCE_ID", "abc123")
    assert aura.wake() == "resuming"
    assert calls == [f"{aura.API}/v1/instances/abc123/resume"]

    calls.clear()
    monkeypatch.setattr(aura, "status", lambda: "running")
    assert aura.wake() == "running"
    assert calls == []


def test_health_reports_waking_database(monkeypatch):
    monkeypatch.setattr(main, "_check_neo4j", lambda: "resuming")
    monkeypatch.setattr(chat_store, "ping", lambda: "ok")
    body = TestClient(main.app).get("/health").json()
    assert body == {"status": "ok", "neo4j": "resuming", "mongo": "ok"}


def test_ensure_agent_returns_503_while_resuming(monkeypatch):
    monkeypatch.setattr(main, "retriever", None)

    def fail():
        raise ConnectionError("paused")

    monkeypatch.setattr(main, "_init_agent", fail)
    monkeypatch.setattr(aura, "wake", lambda: "resuming")
    r = TestClient(main.app).get("/stats")
    assert r.status_code == 503
    assert "waking up" in r.json()["detail"]
