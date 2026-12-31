"""
utils/chat_store.py — permanent chat log in MongoDB Atlas.

Every /query exchange (question + answer + sources) is stored as one document
in the messages collection, grouped by `conversation_id`. Logging is optional:
with MONGODB_URI unset every function is a no-op, and a Mongo outage never
breaks chat (writes run after the response and only log a warning).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from config import cfg

logger = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(cfg.MONGODB_URI)


@lru_cache(maxsize=1)
def _client():
    # Imported lazily so pymongo is only loaded when logging is configured.
    from pymongo import MongoClient

    kwargs: dict[str, Any] = {
        "serverSelectionTimeoutMS": 5000,
        "appname": "research-agent",
        # Close pooled connections idle for 10 minutes; reopened on demand.
        "maxIdleTimeMS": 600_000,
    }
    # Credentials normally live in the URI; MONGODB_USERNAME/PASSWORD are used
    # only when the URI has none.
    if "@" not in cfg.MONGODB_URI and cfg.MONGODB_USERNAME:
        kwargs.update(username=cfg.MONGODB_USERNAME, password=cfg.MONGODB_PASSWORD)
    return MongoClient(cfg.MONGODB_URI, **kwargs)


_indexes_ready = False


def _messages():
    global _indexes_ready
    coll = _client()[cfg.MONGODB_DB][cfg.MONGODB_MESSAGES_COLLECTION]
    if not _indexes_ready:
        coll.create_index([("conversation_id", 1), ("created_at", 1)])
        coll.create_index([("created_at", -1)])
        _indexes_ready = True
    return coll


def ping() -> str:
    """'ok', 'down', or 'off' (not configured). Also warms the connection."""
    if not enabled():
        return "off"
    try:
        _client().admin.command("ping")
        return "ok"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Health: MongoDB unreachable: %s", exc)
        return "down"


def close() -> None:
    if enabled() and _client.cache_info().currsize:
        _client().close()
        _client.cache_clear()


def build_record(conversation_id: str, question: str, center: str | None,
                 response: dict, latency_ms: int) -> dict:
    """The stored document: the exchange as the user saw it, minus the raw
    retrieval context (large, and rebuildable from the graph)."""
    return {
        "conversation_id": conversation_id,
        "created_at": datetime.now(timezone.utc),
        "question": question,
        "center": center,
        "answer": response.get("answer", ""),
        "sources": response.get("sources", []),
        "seeds": response.get("seeds", []),
        "entity_seeds": response.get("entity_seeds", []),
        "route": response.get("route", ""),
        "model": response.get("model", ""),
        "is_faithful": response.get("is_faithful", True),
        "critique_notes": response.get("critique_notes", ""),
        "graph_triple_count": response.get("graph_triple_count", 0),
        "vector_result_count": response.get("vector_result_count", 0),
        "needs_disambiguation": response.get("needs_disambiguation", False),
        "candidates": response.get("candidates", []),
        "latency_ms": latency_ms,
    }


def save(record: dict) -> None:
    """Insert one exchange. Never raises."""
    if not enabled():
        return
    try:
        _messages().insert_one(dict(record))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chat log write failed: %s", exc)


def _clean(doc: dict) -> dict:
    doc.pop("_id", None)
    for key in ("created_at", "started_at", "updated_at"):
        if isinstance(doc.get(key), datetime):
            doc[key] = doc[key].replace(tzinfo=timezone.utc).isoformat()
    return doc


def list_conversations(limit: int = 20, skip: int = 0) -> list[dict]:
    """Conversations, newest activity first: id, first question, counts."""
    pipeline = [
        {"$sort": {"created_at": 1}},
        {"$group": {
            "_id": "$conversation_id",
            "title": {"$first": "$question"},
            "started_at": {"$first": "$created_at"},
            "updated_at": {"$last": "$created_at"},
            "message_count": {"$sum": 1},
        }},
        {"$sort": {"updated_at": -1}},
        {"$skip": max(skip, 0)},
        {"$limit": max(1, min(limit, 100))},
    ]
    rows = _messages().aggregate(pipeline)
    out = []
    for row in rows:
        row["conversation_id"] = row.pop("_id")
        out.append(_clean(row))
    return out


def get_conversation(conversation_id: str) -> list[dict]:
    cursor = _messages().find({"conversation_id": conversation_id}).sort("created_at", 1)
    return [_clean(doc) for doc in cursor]
