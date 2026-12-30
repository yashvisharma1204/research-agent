"""
utils/gemini.py
Shared Google GenAI (google-genai) client factory.

Centralizes client creation so every module uses the same configured client
and API key. Uses the new `google-genai` SDK (the legacy `google-generativeai`
package is deprecated).
"""
from __future__ import annotations

import logging
from functools import lru_cache

from google import genai

from config import cfg

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> "genai.Client":
    """Return a cached google-genai Client configured with the Gemini API key."""
    if not cfg.GEMINI_API_KEY:
        logger.warning(
            "Creating Gemini client without an API key; LLM calls will fail "
            "until GEMINI_API_KEY is set."
        )
    return genai.Client(api_key=cfg.GEMINI_API_KEY)


# ── Retry for transient Gemini errors ─────────────────────────────────────────

_RETRYABLE_MARKERS = ("429", "500", "502", "503", "504", "UNAVAILABLE",
                      "RESOURCE_EXHAUSTED", "DEADLINE_EXCEEDED", "INTERNAL")


def is_retryable(exc: Exception) -> bool:
    """True for overload / rate-limit / transient server errors."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and (code == 429 or 500 <= code < 600):
        return True
    text = str(exc)
    return any(m in text for m in _RETRYABLE_MARKERS)


def generate_content(client, *, what: str = "gemini", retries: int | None = None, **kwargs):
    """`client.models.generate_content(**kwargs)` with exponential backoff on
    transient errors (429/5xx, e.g. "model is experiencing high demand").
    Non-transient errors and the final failure are re-raised to the caller."""
    import time

    retries = max(0, cfg.GEMINI_MAX_RETRIES if retries is None else retries)
    delay = cfg.GEMINI_RETRY_BASE_SECONDS
    for attempt in range(retries + 1):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries or not is_retryable(exc):
                raise
            logger.warning(
                "%s: transient Gemini error (attempt %d/%d), retrying in %.0fs: %s",
                what, attempt + 1, retries + 1, delay, str(exc)[:160],
            )
            time.sleep(delay)
            delay *= 2
