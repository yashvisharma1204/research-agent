"""Chat log (MongoDB) — record shape, no-op when disabled, id validation."""
from datetime import datetime, timezone

from api.main import _CONV_ID_RE
from config import cfg
from utils import chat_store


def test_build_record_keeps_exchange_without_context():
    resp = {
        "answer": "LoRA freezes the weights [1].",
        "sources": [{"n": 1, "title": "LoRA", "url": "https://arxiv.org/abs/2106.09685"}],
        "seeds": [{"name": "LoRA", "type": "Paper", "year": 2021, "citations": 10, "score": 9.1}],
        "route": "HYBRID",
        "model": "gemini-2.5-flash",
        "context": {"graph_triples": ["big"]},
    }
    rec = chat_store.build_record("abc12345", "what is lora", None, resp, 1234)
    assert rec["conversation_id"] == "abc12345"
    assert rec["question"] == "what is lora"
    assert rec["sources"][0]["n"] == 1
    assert rec["seeds"][0]["name"] == "LoRA"
    assert rec["latency_ms"] == 1234
    assert rec["needs_disambiguation"] is False
    assert isinstance(rec["created_at"], datetime)
    assert "context" not in rec


def test_save_is_noop_when_disabled(monkeypatch):
    monkeypatch.setattr(cfg, "MONGODB_URI", "")
    called = []
    monkeypatch.setattr(chat_store, "_messages", lambda: called.append(1))
    chat_store.save({"question": "x"})
    assert not chat_store.enabled()
    assert called == []


def test_save_never_raises(monkeypatch):
    monkeypatch.setattr(cfg, "MONGODB_URI", "mongodb://example")

    def boom():
        raise RuntimeError("atlas down")

    monkeypatch.setattr(chat_store, "_messages", boom)
    chat_store.save({"question": "x"})  # must not raise


def test_clean_serialises_dates_and_drops_id():
    doc = chat_store._clean({"_id": 1, "created_at": datetime(2025, 1, 2, tzinfo=timezone.utc)})
    assert "_id" not in doc
    assert doc["created_at"].startswith("2025-01-02T")


def test_conversation_id_validation():
    assert _CONV_ID_RE.fullmatch("0f3c9a5e8b2d4c1a9e7f6b5a4c3d2e1f")
    assert not _CONV_ID_RE.fullmatch("short")
    assert not _CONV_ID_RE.fullmatch("abc12345');alert(1)//")
