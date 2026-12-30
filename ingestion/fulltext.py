"""
ingestion/fulltext.py
Full-text enrichment: download a paper's PDF, drop the reference list, and run
concept extraction over the body in a few windows, so the graph gets the
method / experiment / result details an abstract never mentions.

Runs after the abstract-level ingest has already been stored and returned to
the client (see api/main.py, a FastAPI background task), because several
sequential Gemini calls per paper would otherwise risk request timeouts.

Status is written to the paper node as `fulltext_status`:
  pending | done | partial | failed | unavailable
"""
from __future__ import annotations

import logging
import re
import threading
from typing import Callable

import httpx

from config import cfg
from ingestion.extractors import ExtractionError, extract_triples_results_contributions

logger = logging.getLogger(__name__)

_ARXIV_PDF_URL = "https://arxiv.org/pdf/{id}"
_MAX_PDF_BYTES = 25 * 1024 * 1024

# One enrichment at a time per process: keeps Gemini calls sequential so a
# batch ingest doesn't trip the free-tier rate limit.
_lock = threading.Lock()

_REFERENCES_RE = re.compile(
    r"^\s*(?:\d+\.?\s*|[A-Z]\.?\s+)?(references|bibliography|literature cited)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_INTRO_RE = re.compile(r"^\s*(?:1\.?|I\.?)?\s*introduction\s*$", re.IGNORECASE | re.MULTILINE)


# ── PDF download + text ───────────────────────────────────────────────────────

def pdf_url_for(arxiv_id: str = "", pdf_url: str = "") -> str:
    if arxiv_id:
        return _ARXIV_PDF_URL.format(id=arxiv_id)
    return pdf_url or ""


def download_pdf_text(url: str) -> str:
    """Download a PDF and return its text ('' on any failure)."""
    import fitz  # PyMuPDF

    try:
        with httpx.Client(timeout=60, follow_redirects=True) as client:
            r = client.get(url, headers={"User-Agent": "research-agent/1.0 (full-text ingest)"})
            r.raise_for_status()
            data = r.content
    except Exception as exc:  # noqa: BLE001
        logger.warning("Full-text download failed for %s: %s", url, exc)
        return ""
    if not data or len(data) > _MAX_PDF_BYTES or not data.startswith(b"%PDF"):
        logger.warning("Full-text download from %s is not a usable PDF (%d bytes)", url, len(data or b""))
        return ""

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not open PDF from %s: %s", url, exc)
        return ""
    try:
        parts, total = [], 0
        for page in doc:
            parts.append(page.get_text("text"))
            total += len(parts[-1])
            if total >= cfg.FULLTEXT_MAX_CHARS * 2:
                break
    finally:
        doc.close()
    return "\n".join(parts)


# ── Text shaping ──────────────────────────────────────────────────────────────

def clean_body(text: str) -> str:
    """Keep the paper body: from the Introduction heading (if found early) up to
    the References heading (if found after the first fifth of the text).
    De-hyphenates line breaks and caps length at FULLTEXT_MAX_CHARS."""
    if not text:
        return ""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    m = _INTRO_RE.search(text)
    if m and m.start() < len(text) * 0.25:
        text = text[m.start():]

    for m in _REFERENCES_RE.finditer(text):
        if m.start() > len(text) * 0.2:
            text = text[: m.start()]
            break

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[: cfg.FULLTEXT_MAX_CHARS]


def split_windows(text: str, window_chars: int, max_windows: int) -> list[str]:
    """Pack lines into windows of at most *window_chars*, keeping the first
    *max_windows*. Line-based so sentences aren't cut mid-way more than needed."""
    windows: list[str] = []
    buf: list[str] = []
    size = 0
    for line in text.splitlines():
        if size + len(line) + 1 > window_chars and buf:
            windows.append("\n".join(buf))
            if len(windows) >= max_windows:
                return windows
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf and len(windows) < max_windows:
        windows.append("\n".join(buf))
    return [w for w in windows if w.strip()]


# ── Enrichment ────────────────────────────────────────────────────────────────

def _set_status(merger, paper_name: str, status: str, **extra) -> None:
    props = {"fulltext_status": status, **extra}
    try:
        with merger.driver.session() as s:
            s.run("MATCH (p:Entity {name: $n}) SET p += $props", n=paper_name, props=props)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Could not record full-text status for '%s': %s", paper_name, exc)


def current_status(merger, paper_name: str) -> str | None:
    try:
        with merger.driver.session() as s:
            rec = s.run("MATCH (p:Entity {name: $n}) RETURN p.fulltext_status AS st", n=paper_name).single()
            return rec["st"] if rec else None
    except Exception:  # noqa: BLE001
        return None


def enrich_paper(
    job: dict,
    merger,
    retriever,
    on_delta: Callable[[dict, list, list], None] | None = None,
) -> str:
    """Full-text enrichment for one paper. *job* keys: paper_name, source_id,
    published_date, abstract, arxiv_id, pdf_url. Returns the final status."""
    name = job["paper_name"]
    url = pdf_url_for(job.get("arxiv_id", ""), job.get("pdf_url", ""))
    if not url:
        _set_status(merger, name, "unavailable")
        return "unavailable"

    body = clean_body(download_pdf_text(url))
    if len(body) < 2000:
        logger.info("Full text for '%s' unavailable or too short (%d chars)", name, len(body))
        _set_status(merger, name, "unavailable")
        return "unavailable"

    windows = split_windows(body, cfg.FULLTEXT_WINDOW_CHARS, cfg.FULLTEXT_MAX_WINDOWS)
    logger.info("Full-text enrichment for '%s': %d chars, %d window(s)", name, len(body), len(windows))

    total, failed = 0, 0
    for i, window in enumerate(windows, 1):
        try:
            # Contributions are taken from the abstract pass only; body windows
            # would restate them many times over.
            triples, results, _ = extract_triples_results_contributions(
                window,
                source_id=job["source_id"],
                published_date=job.get("published_date") or "Unknown",
                paper_title=name,
            )
        except ExtractionError as exc:
            failed += 1
            logger.warning("Full-text window %d/%d failed for '%s': %s", i, len(windows), name, exc)
            continue
        merger.upsert_document_triples(triples, job["source_id"], paper_name=name)
        merger.upsert_results(results, job["source_id"])
        total += len(triples)
        if on_delta:
            on_delta({"title": name}, triples, results)

    # Chunk the full body too, so vector search reaches method/result passages.
    retriever.index_document(
        {"id": job["source_id"], "title": name, "abstract": job.get("abstract", ""),
         "published_date": job.get("published_date") or "Unknown"},
        extra_chunk_text=body,
    )

    if failed == len(windows):
        status = "failed"
    elif failed:
        status = "partial"
    else:
        status = "done"
    _set_status(merger, name, status, fulltext_triples=total, fulltext_windows=len(windows))
    logger.info("Full-text enrichment for '%s' %s: %d triples from %d window(s)", name, status, total, len(windows))
    return status


def run_enrichment_jobs(jobs: list[dict], merger, retriever, on_delta=None) -> None:
    """Background entry point: enrich each paper sequentially. Never raises."""
    with _lock:
        for job in jobs:
            try:
                enrich_paper(job, merger, retriever, on_delta)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Full-text enrichment crashed for '%s': %s", job.get("paper_name"), exc)
                _set_status(merger, job.get("paper_name", ""), "failed")
