"""
api/main.py
FastAPI application exposing:
  POST /auth/login             — verify admin password (admin / guest role)
  POST /query                  — ask a question against the KG
  POST /ingest/arxiv           — fetch & ingest arXiv papers by query
  POST /ingest/text            — ingest raw text on demand
  GET  /stats                  — graph statistics
  GET  /health                 — liveness probe
  GET  /graph                  — D3/Vis.js visualiser endpoint
  GET  /api/ingestion/history  — recent ingestion history
  GET  /api/paper/summary/{paper_title} — real AI summary generator
  GET  /api/chats              — logged conversations (admin, MongoDB)
  GET  /api/chats/{id}         — one conversation's messages (admin)
"""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from google.genai import types

import fitz  # PyMuPDF — PDF text extraction

from api.graph_events import hub

from config import cfg
from graph.merger import KGMerger, STUB_PREDICATE, extract_arxiv_id
from graph import aura
from graph.neo4j_client import get_driver
from ingestion.extractors import ExtractionError, extract_triples, extract_triples_and_results, extract_triples_results_contributions
from ingestion.fetchers import fetch_foundational
from ingestion import fulltext
from rag.retriever import Retriever
from rag.synthesiser import Synthesiser
from utils.gemini import get_client, generate_content as _gen
from utils import chat_store
import os
import re
import secrets
import time
import uuid
from fastapi.security import HTTPBasic, HTTPBasicCredentials

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

security = HTTPBasic()

def verify_ingestion_password(credentials: HTTPBasicCredentials = Depends(security)):
    expected_password = os.getenv("INGESTION_PASSWORD")

    # Fail closed: if no password is configured, ingestion is disabled rather
    # than protected by a well-known hardcoded fallback secret.
    if not expected_password:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion is disabled: INGESTION_PASSWORD is not configured.",
        )

    expected_password_bytes = expected_password.strip('"').encode("utf8")
    supplied_password_bytes = (credentials.password or "").encode("utf8")

    # Password-only auth: the HTTP Basic username field is ignored; only the
    # password is validated, using a constant-time comparison.
    if not secrets.compare_digest(supplied_password_bytes, expected_password_bytes):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Access restricted. Invalid ingestion password.",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


# ── Role detection (admin / guest) ────────────────────────────────────────────
# auto_error=False so a missing Authorization header yields None instead of a
# 401 — guests are allowed to call endpoints that use get_role().
optional_security = HTTPBasic(auto_error=False)


def _password_ok(supplied: str | None) -> bool:
    expected = os.getenv("INGESTION_PASSWORD")
    if not expected or not supplied:
        return False
    return secrets.compare_digest(supplied.encode("utf8"), expected.strip('"').encode("utf8"))


def get_role(credentials: HTTPBasicCredentials | None = Depends(optional_security)) -> str:
    """'admin' for a correct password, else 'guest'. Never raises."""
    return "admin" if credentials and _password_ok(credentials.password) else "guest"

# ── App state ─────────────────────────────────────────────────────────────────

retriever: Retriever | None = None
synthesiser: Synthesiser | None = None
merger: KGMerger | None = None


def _init_agent() -> None:
    """Connect to Neo4j and build the agent. Raises if Neo4j is unreachable."""
    global retriever, synthesiser, merger
    driver = get_driver()
    retriever = Retriever(driver)
    synthesiser = Synthesiser()
    merger = KGMerger(driver)


_init_lock = asyncio.Lock()


async def ensure_agent() -> None:
    """Dependency for routes that need the graph. After a long idle period
    Neo4j may be unreachable at startup (Aura Free pauses itself), so the
    agent is built lazily here; a paused Aura instance is resumed."""
    if retriever and synthesiser and merger:
        return
    async with _init_lock:
        if retriever and synthesiser and merger:
            return
        try:
            await asyncio.to_thread(_init_agent)
            logger.info("Neo4j connected; agent ready")
        except Exception as exc:  # noqa: BLE001
            state = await asyncio.to_thread(aura.wake)
            logger.warning("Neo4j unavailable (%s, aura=%s): %s", type(exc).__name__, state, exc)
            detail = ("The database is waking up after being idle. Try again in a minute or two."
                      if state in ("resuming", "paused") else "Graph database unavailable.")
            raise HTTPException(503, detail)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Capture the running loop so the (sync) ingestion path can broadcast live
    # graph deltas to WebSocket clients via hub.publish_threadsafe().
    hub.bind_loop(asyncio.get_running_loop())
    try:
        await ensure_agent()
    except HTTPException as exc:
        # Start anyway: /health reports the state and requests retry the
        # connection, so a paused database never crash-loops the server.
        logger.warning("Starting without Neo4j: %s", exc.detail)
    logger.info("Research agent ready (chat log: %s)",
                "MongoDB" if chat_store.enabled() else "off")
    yield
    chat_store.close()
    if get_driver.cache_info().currsize:
        get_driver().close()
    # Clear the cached driver so a subsequent startup (e.g. --reload) creates a
    # fresh, open driver instead of returning this now-closed instance.
    get_driver.cache_clear()


app = FastAPI(
    title="Self-Updating Research Agent",
    description="KG + RAG research assistant with live graph updates (Gemini-powered)",
    version="1.1.0",
    lifespan=lifespan,
)

# CORS origins are configurable via env (comma-separated). Browsers reject the
# combination of wildcard origin + credentials, so only enable credentials when
# explicit origins are provided.
_cors_origins = [
    o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()
]
_allow_credentials = _cors_origins != ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str
    include_context: bool = False
    # Node name chosen from a "Did you mean...?" list; skips seed guessing.
    center: str | None = None
    # Groups exchanges in the chat log. Omit to start a new conversation.
    conversation_id: str | None = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    entity_seeds: list[str]
    graph_triple_count: int
    vector_result_count: int
    route: str
    model: str
    is_faithful: bool         
    critique_notes: str        
    context: dict | None = None
    # Ranked starting nodes used for retrieval (best first).
    seeds: list[dict] = []
    # When true, no answer was produced: ask the user to pick one of `candidates`.
    needs_disambiguation: bool = False
    candidates: list[dict] = []
    # Numbered sources for the [n] markers in `answer`: {n, title, url}.
    sources: list[dict] = []
    # Conversation this exchange was logged under (send it back to continue).
    conversation_id: str = ""

class IngestURLRequest(BaseModel):
    arxiv_query: str
    max_results: int = 5


class IngestTextRequest(BaseModel):
    title: str
    text: str
    doc_id: str = ""
    published_date: str = "Unknown"


class IngestResponse(BaseModel):
    documents_processed: int
    triples_extracted: int
    # Documents that were stored (metadata + chunks) but whose concept
    # extraction failed, e.g. Gemini overloaded. Re-ingest them later.
    failed: list[dict] = []
    # Papers queued for background full-text extraction (PDF body).
    fulltext_queued: int = 0


class StatsResponse(BaseModel):
    entities: int
    relations: int
    papers: int                # fully ingested papers/documents
    vector_index_size: int
    cited_stubs: int = 0       # title-only papers known only from reference lists
    authors: int = 0
    results: int = 0


class GraphResponse(BaseModel):
    nodes: list[dict]
    links: list[dict]


# ── Helper Function: Live graph deltas over WebSocket ─────────────────────────

def _n(name: str, ntype: str) -> dict:
    """Shape a node exactly like the /graph endpoint so the frontend can reuse
    its existing merge/render path verbatim."""
    return {"id": name, "name": name, "type": ntype or "Unknown", "mention_count": 1}


def build_ingest_delta(doc: dict, triples: list, results: list) -> dict:
    """Build a `{nodes, links}` delta for one freshly-ingested document.

    Derived from the in-memory extraction output (no extra Neo4j round-trip) and
    deduplicated by id/edge so the payload is compact. Node/link shapes mirror
    GET /graph so the client applies them through one code path. The frontend is
    responsible for discarding ids it already has — deltas are advisory, not
    authoritative, which keeps this resilient to fuzzy entity-resolution renames.
    """
    nodes: dict[str, dict] = {}
    links: list[dict] = []
    seen_links: set[tuple] = set()

    # Paper node (if this was a paper ingest) plus its author/citation subgraph.
    title = doc.get("title") if doc else None
    if title:
        nodes[title] = _n(title, "Paper")
        for author in (doc.get("authors") or []):
            author = (author or "").strip()
            if not author:
                continue
            nodes.setdefault(author, _n(author, "Author"))
            key = (author, title, "authored")
            if key not in seen_links:
                seen_links.add(key)
                links.append({"source": author, "target": title,
                              "predicate": "authored", "confidence": 1.0,
                              "mention_count": 1, "sources": []})

    # Extracted semantic triples (:RELATION edges).
    for t in triples or []:
        nodes.setdefault(t.subject, _n(t.subject, t.subject_type))
        nodes.setdefault(t.obj, _n(t.obj, t.obj_type))
        key = (t.subject, t.obj, t.predicate)
        if key not in seen_links:
            seen_links.add(key)
            links.append({"source": t.subject, "target": t.obj,
                          "predicate": t.predicate,
                          "confidence": float(getattr(t, "confidence", 1.0) or 1.0),
                          "mention_count": 1, "sources": []})

    # Reified benchmark results: (:Model)->(:Result)->(:Dataset)/(:Metric).
    for r in results or []:
        model = (getattr(r, "model", "") or "").strip()
        dataset = (getattr(r, "dataset", "") or "").strip()
        metric = (getattr(r, "metric", "") or "").strip()
        if not (model and dataset and metric):
            continue
        rid = f"{model}::{dataset}::{metric}"
        nodes.setdefault(model, _n(model, "Model"))
        nodes.setdefault(dataset, _n(dataset, "Dataset"))
        nodes.setdefault(metric, _n(metric, "Metric"))
        nodes.setdefault(rid, {"id": rid, "name": getattr(r, "value", "") or "Result",
                               "type": "Result", "mention_count": 1})
        for src, dst, pred in ((model, rid, "achieves"), (rid, dataset, "on"),
                               (rid, metric, "measured_by")):
            key = (src, dst, pred)
            if key not in seen_links:
                seen_links.add(key)
                links.append({"source": src, "target": dst, "predicate": pred,
                              "confidence": 1.0, "mention_count": 1, "sources": []})

    return {"type": "graph_delta", "nodes": list(nodes.values()), "links": links}


def broadcast_delta(doc: dict, triples: list, results: list) -> None:
    """Best-effort publish of a document's delta to live WS clients.

    Never raises into the ingestion path: a visualisation feature must not be
    able to fail a MERGE. Skips the work entirely when nobody is listening.
    """
    try:
        if hub.client_count == 0:
            return
        delta = build_ingest_delta(doc, triples, results)
        if delta["nodes"] or delta["links"]:
            hub.publish_threadsafe(delta)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Graph delta broadcast skipped: %s", exc)


# ── Helper Function: Extract text from an uploaded PDF (PyMuPDF) ──────────────

# Guard rails for PDF ingestion.
_MAX_PDF_BYTES = 25 * 1024 * 1024          # 25 MB upload cap
_MAX_PDF_EXTRACT_CHARS = 200_000           # cap extracted text to bound LLM cost


def extract_pdf_text(data: bytes) -> tuple[str, str]:
    """Extract concatenated page text and a best-effort title from PDF *bytes*.

    Returns (text, title). Title falls back to '' when PDF metadata has none;
    the caller supplies a filename-based default. Raises ValueError on an
    unreadable / non-PDF payload so the route can return a clean 400.
    """
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Could not open PDF: {exc}") from exc

    try:
        parts: list[str] = []
        total = 0
        for page in doc:
            parts.append(page.get_text("text"))
            total += len(parts[-1])
            if total >= _MAX_PDF_EXTRACT_CHARS:
                break
        text = "\n".join(parts).strip()[:_MAX_PDF_EXTRACT_CHARS]
        meta_title = (doc.metadata or {}).get("title", "") or ""
    finally:
        doc.close()

    return text, meta_title.strip()


# ── Helper Function: Generate Scientific Summary ──────────────────────────────

def generate_paper_summary(paper_title: str, text: str, relations: list) -> str:
    """Uses Gemini to generate a strict 3-bullet point scientific summary with no preamble."""
    prompt = f"""Provide a concise 3-bullet point scientific summary of this paper based on its abstract text and connected knowledge graph relations. 
    
    CRITICAL INSTRUCTION: Output ONLY the 3 bullet points. Do not include any conversational intro, title, or outro text.

    Paper Title: {paper_title}
    Abstract Text: {text[:3000]}
    Connected Graph Relations: {relations[:15]}
    """
    
    gemini_client = get_client()
    response = _gen(gemini_client, what="paper summary",
        model=cfg.LLM_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(max_output_tokens=512),
    )
    return (response.text or "").strip()

# ── Endpoints ─────────────────────────────────────────────────────────────────

def _check_neo4j() -> str:
    try:
        get_driver().verify_connectivity()
        return "ok"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Health: Neo4j unreachable: %s", exc)
        state = aura.wake()   # resumes a paused Aura instance (if keys are set)
        return state if state in ("resuming", "paused") else "down"


@app.get("/health")
async def health():
    """Liveness plus database state. The frontend calls this on page load, so
    it also wakes things up: reconnects Neo4j (resuming a paused Aura
    instance) and opens the Atlas connection. Always 200 while the API is up."""
    neo4j_state, mongo_state = await asyncio.gather(
        asyncio.to_thread(_check_neo4j), asyncio.to_thread(chat_store.ping)
    )
    if neo4j_state == "ok" and not (retriever and merger):
        try:
            await ensure_agent()
        except HTTPException:
            neo4j_state = "down"
    return {"status": "ok", "neo4j": neo4j_state, "mongo": mongo_state}


@app.post("/auth/login")
async def login(role: str = Depends(get_role)):
    """Verify the admin password without triggering any ingestion.

    200 -> {"role": "admin"}; 401 otherwise. Deliberately no WWW-Authenticate
    header, so the browser doesn't pop its native login dialog over the modal.
    """
    if role != "admin":
        raise HTTPException(status_code=401, detail="Incorrect password.")
    return {"role": "admin"}


@app.websocket("/ws/graph")
async def ws_graph(websocket: WebSocket):
    """Live graph delta stream.

    On connect the server sends a `{"type": "hello"}` frame; thereafter it
    pushes `{"type": "graph_delta", "nodes": [...], "links": [...]}` frames each
    time a document is ingested. The client reconciles deltas against its own
    node set, so no initial snapshot is sent here — the client already loaded
    one via GET /graph. Inbound messages are ignored (one-way stream) but we
    keep reading so the socket close handshake is detected promptly.
    """
    await hub.connect(websocket)
    try:
        await websocket.send_json({"type": "hello", "message": "graph stream connected"})
        while True:
            # We don't expect client messages; this await returns when the
            # client disconnects, raising WebSocketDisconnect.
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        logger.debug("Graph WS error: %s", exc)
    finally:
        await hub.disconnect(websocket)


def _source_links(titles: list[str], answer: str = "") -> list[dict]:
    """Sources the answer actually cites ([n] markers), numbered as in the
    answer, each with its URL (arXiv link preferred)."""
    cited = {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer or "")
             for n in re.split(r"\s*,\s*", group)}
    titles = [t if i in cited else None for i, t in enumerate(titles, 1)]
    if not any(titles):
        return []
    urls: dict[str, str] = {}
    try:
        with get_driver().session() as session:
            for rec in session.run(
                "MATCH (p:Entity) WHERE p.name IN $names "
                "RETURN p.name AS name, p.arxiv_id AS aid, p.url AS url",
                names=[t for t in titles if t],
            ).data():
                urls[rec["name"]] = (
                    f"https://arxiv.org/abs/{rec['aid']}" if rec.get("aid") else (rec.get("url") or "")
                )
    except Exception as exc:  # noqa: BLE001
        logger.debug("Source URL lookup failed: %s", exc)
    return [{"n": i, "title": t, "url": urls.get(t, "")} for i, t in enumerate(titles, 1) if t]


_CONV_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")


@app.post("/query", response_model=QueryResponse, dependencies=[Depends(verify_ingestion_password), Depends(ensure_agent)])
async def query(req: QueryRequest, background_tasks: BackgroundTasks,
                role: str = Depends(get_role)):
    # Chat is admin-only: every question costs several Gemini calls.
    started = time.monotonic()
    # Client-supplied ids are kept only if they look like ours (hex/uuid-ish).
    supplied = (req.conversation_id or "").strip()
    conversation_id = supplied if _CONV_ID_RE.fullmatch(supplied) else uuid.uuid4().hex

    def log_exchange(resp: QueryResponse) -> None:
        # Written after the response is sent, so the chat log never slows or
        # breaks the answer.
        if chat_store.enabled():
            record = chat_store.build_record(
                conversation_id, req.question, req.center,
                resp.model_dump(exclude={"context"}),
                int((time.monotonic() - started) * 1000),
            )
            background_tasks.add_task(chat_store.save, record)

    context = retriever.retrieve(req.question, center=req.center)

    if context.needs_disambiguation:
        response = QueryResponse(
            question=req.question, answer="", entity_seeds=[],
            graph_triple_count=0, vector_result_count=0, route=context.route,
            model="", is_faithful=True, critique_notes="",
            needs_disambiguation=True, candidates=list(context.candidates),
            conversation_id=conversation_id,
        )
        log_exchange(response)
        return response

    answer_obj = synthesiser.answer(req.question, context)

    response = QueryResponse(
        question=answer_obj.question,
        answer=answer_obj.answer,
        entity_seeds=answer_obj.entity_seeds,
        graph_triple_count=answer_obj.graph_triple_count,
        vector_result_count=answer_obj.vector_result_count,
        route=context.route,
        model=answer_obj.model,
        is_faithful=answer_obj.is_faithful,         # <--- Map it here
        critique_notes=answer_obj.critique_notes,   # <--- Map it here
        seeds=list(context.seeds),
        sources=_source_links(answer_obj.sources, answer_obj.answer),
        conversation_id=conversation_id,
    )
    log_exchange(response)

    # Raw retrieval context (graph triples / vector chunks) is admin-only;
    # guests still get the full answer, just without the underlying evidence.
    if req.include_context and role == "admin":
        response.context = {
            "graph_triples": [
                {"s": t.subject, "p": t.predicate, "o": t.obj, "confidence": t.confidence}
                for t in context.graph_triples
            ],
            "vector_results": [
                {"text": r.text[:200], "score": r.score, "doc_id": r.doc_id}
                for r in context.vector_results
            ],
        }

    return response

@app.get("/api/chats", dependencies=[Depends(verify_ingestion_password)])
def list_chats(limit: int = 20, skip: int = 0):
    """Logged conversations, most recently active first (admin-only)."""
    if not chat_store.enabled():
        return {"enabled": False, "conversations": []}
    try:
        return {"enabled": True, "conversations": chat_store.list_conversations(limit, skip)}
    except Exception as exc:  # noqa: BLE001
        logger.error("Chat log read failed: %s", exc)
        raise HTTPException(503, "Chat log unavailable")


@app.get("/api/chats/{conversation_id}", dependencies=[Depends(verify_ingestion_password)])
def get_chat(conversation_id: str):
    """Every exchange in one conversation, oldest first (admin-only)."""
    if not chat_store.enabled():
        raise HTTPException(404, "Chat log is not configured")
    try:
        messages = chat_store.get_conversation(conversation_id)
    except Exception as exc:  # noqa: BLE001
        logger.error("Chat log read failed: %s", exc)
        raise HTTPException(503, "Chat log unavailable")
    if not messages:
        raise HTTPException(404, "Conversation not found")
    return {"conversation_id": conversation_id, "messages": messages}


@app.post("/admin/backfill-origins", dependencies=[Depends(verify_ingestion_password), Depends(ensure_agent)])
async def backfill_origins():
    """Derive INTRODUCES edges and arxiv_id for papers ingested before they existed."""
    return merger.backfill_origins()


@app.post("/ingest/arxiv", response_model=IngestResponse, dependencies=[Depends(verify_ingestion_password), Depends(ensure_agent)])
async def ingest_arxiv_endpoint(req: IngestURLRequest, background_tasks: BackgroundTasks):

    docs = fetch_foundational(req.arxiv_query, max_results=req.max_results)
    total_triples = 0

    failed: list[dict] = []
    fulltext_jobs: list[dict] = []

    for doc in docs:
        # Upsert the paper FIRST and use the name it resolves to everywhere
        # below. The merger may match this title to an existing node with
        # different casing (e.g. a citation stub "Attention is All you Need"
        # for arXiv's "Attention Is All You Need"); using the raw fetched title
        # afterwards would miss that node and skip chunk indexing.
        paper_name = merger.upsert_paper(doc) or doc["title"]
        doc = {**doc, "title": paper_name}

        text = f"{paper_name}. {doc['abstract']}"
        pub_date = doc.get("published_date") or "Unknown"

        try:
            triples, results, contributions = extract_triples_results_contributions(
                text, source_id=doc["id"], published_date=pub_date, paper_title=paper_name
            )
        except ExtractionError as exc:
            logger.warning("Ingest: %s", exc)
            failed.append({"title": paper_name, "error": str(exc.__cause__ or exc)[:300]})
            triples, results, contributions = [], [], []

        # paper_name anchors the paper node to the entities extracted from its
        # own abstract (:Paper)-[:MENTIONS]->(:Entity), so it is never an orphan.
        merger.upsert_document_triples(triples, doc["id"], paper_name=paper_name)
        merger.upsert_results(results, doc["id"])
        # Reified contributions linked back to the :Paper node (keyed on title).
        merger.upsert_contributions(contributions, doc["id"], paper_name=paper_name)

        # Chunks are indexed even when extraction failed, so the abstract is
        # still searchable.
        retriever.index_document(doc)
        total_triples += len(triples)

        # Push the newly-created subgraph to any live WebSocket viewers so the
        # D3 canvas animates this document in as it lands.
        broadcast_delta(doc, triples, results)

        # Queue full-text extraction (method/experiments/results) unless this
        # paper's body was already processed successfully.
        if cfg.FULLTEXT_ENABLED:
            arxiv_id = (
                extract_arxiv_id(doc.get("arxiv_id", ""))
                or extract_arxiv_id(doc.get("id", ""))
                or extract_arxiv_id(doc.get("url", ""))
            )
            pdf_url = doc.get("pdf_url", "")
            if (arxiv_id or pdf_url) and fulltext.current_status(merger, paper_name) != "done":
                fulltext._set_status(merger, paper_name, "pending")
                fulltext_jobs.append({
                    "paper_name": paper_name, "source_id": doc["id"],
                    "published_date": pub_date, "abstract": doc.get("abstract", ""),
                    "arxiv_id": arxiv_id, "pdf_url": pdf_url,
                })

    if fulltext_jobs:
        # Runs after the response is sent; graph updates stream over the WS.
        background_tasks.add_task(
            fulltext.run_enrichment_jobs, fulltext_jobs, merger, retriever, broadcast_delta
        )

    return IngestResponse(
        documents_processed=len(docs),
        triples_extracted=total_triples,
        failed=failed,
        fulltext_queued=len(fulltext_jobs),
    )


@app.post("/ingest/text", response_model=IngestResponse, dependencies=[Depends(verify_ingestion_password), Depends(ensure_agent)])
async def ingest_text_endpoint(req: IngestTextRequest):

    doc_id = req.doc_id or req.title

    # Upsert first; use the canonical name it resolves to (see /ingest/arxiv).
    title = merger.upsert_entity(req.title, "Document", {
        "text": req.text,
        "published_date": req.published_date,
    }) or req.title

    failed: list[dict] = []
    try:
        triples, results, contributions = extract_triples_results_contributions(
            req.text, source_id=doc_id, published_date=req.published_date, paper_title=title
        )
    except ExtractionError as exc:
        logger.warning("Ingest: %s", exc)
        failed.append({"title": title, "error": str(exc.__cause__ or exc)[:300]})
        triples, results, contributions = [], [], []

    merger.upsert_document_triples(triples, doc_id, paper_name=title)
    merger.upsert_results(results, doc_id)
    # Reified contributions linked back to the :Document node (keyed on title).
    merger.upsert_contributions(contributions, doc_id, paper_name=title)

    retriever.index_document({
        "id": doc_id,
        "title": title,
        "abstract": req.text[:2000],
        "published_date": req.published_date
    })

    # Live-stream this document's subgraph to connected WS viewers. The text
    # path has no author/citation metadata, so pass a title-only doc.
    broadcast_delta({"title": title}, triples, results)

    return IngestResponse(documents_processed=1, triples_extracted=len(triples), failed=failed)


@app.post("/ingest/pdf", response_model=IngestResponse, dependencies=[Depends(verify_ingestion_password), Depends(ensure_agent)])
async def ingest_pdf_endpoint(
    file: UploadFile = File(...),
    title: str = Form(""),
    published_date: str = Form("Unknown"),
):
    """Ingest a full-text PDF (goes beyond abstracts).

    Accepts multipart/form-data: a `file` (the PDF) plus optional `title` and
    `published_date` fields. Text is extracted with PyMuPDF, then run through the
    exact same pipeline as /ingest/text (triple + result extraction, idempotent
    KG merge, chunk vector indexing, live WS delta). Protected by the ingestion
    password like the other /ingest/* routes.
    """

    filename = file.filename or "uploaded.pdf"
    if not filename.lower().endswith(".pdf") and (file.content_type or "") != "application/pdf":
        raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if len(data) > _MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF exceeds the 25 MB upload limit.")

    try:
        text, meta_title = extract_pdf_text(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not text:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in the PDF (it may be a scanned image).",
        )

    # Title precedence: explicit form field > PDF metadata title > filename stem.
    resolved_title = (title.strip() or meta_title or filename.rsplit("/", 1)[-1][:-4]).strip()
    if not resolved_title:
        resolved_title = "Untitled PDF"
    doc_id = resolved_title

    # Upsert first; use the canonical name it resolves to (see /ingest/arxiv).
    resolved_title = merger.upsert_entity(resolved_title, "Document", {
        "text": text,
        "published_date": published_date,
    }) or resolved_title

    failed: list[dict] = []
    try:
        triples, results = extract_triples_and_results(
            text, source_id=doc_id, published_date=published_date, paper_title=resolved_title
        )
    except ExtractionError as exc:
        logger.warning("Ingest: %s", exc)
        failed.append({"title": resolved_title, "error": str(exc.__cause__ or exc)[:300]})
        triples, results = [], []

    merger.upsert_document_triples(triples, doc_id, paper_name=resolved_title)
    merger.upsert_results(results, doc_id)

    retriever.index_document({
        "id": doc_id,
        "title": resolved_title,
        "text": text,
        "published_date": published_date,
    })

    broadcast_delta({"title": resolved_title}, triples, results)

    return IngestResponse(documents_processed=1, triples_extracted=len(triples), failed=failed)


@app.get("/stats", response_model=StatsResponse, dependencies=[Depends(ensure_agent)])
async def stats():

    graph_stats = merger.get_stats()
    return StatsResponse(
        entities=graph_stats["entities"],
        relations=graph_stats["relations"],
        papers=graph_stats["papers"],
        cited_stubs=graph_stats.get("cited_stubs", 0),
        vector_index_size=graph_stats.get("vectors", 0),
        authors=graph_stats.get("authors", 0),
        results=graph_stats.get("results", 0),
    )


@app.get("/api/paper/summary/{paper_title}")
async def get_paper_summary(paper_title: str):
    """Fetches or generates a stored summary, saving it to Neo4j on the first request."""
    cypher_fetch = """
    MATCH (p:Entity {name: $title})
    OPTIONAL MATCH (p)-[r]->(o:Entity)
    RETURN p.text AS text, p.summary AS summary, collect({pred: type(r), obj: o.name}) AS relations
    """
    
    try:
        with get_driver().session() as session:
            record = session.run(cypher_fetch, title=paper_title).single()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database query error: {str(e)}")
        
    if not record or not record.get("text"):
        raise HTTPException(status_code=404, detail="Paper text or abstract not found in graph storage.")
        
    paper_text = record["text"]
    stored_summary = record.get("summary")
    
    # Return cached summary if it already exists in Neo4j
    if stored_summary:
        return {
            "title": paper_title,
            "summary": stored_summary,
            "source_text_snippet": paper_text[:400] + "..."
        }
    
    # Otherwise, generate it via Gemini
    relations = record["relations"]
    try:
        summary = generate_paper_summary(paper_title, paper_text, relations)
        
        # Store the generated summary directly back into the Neo4j Paper node
        cypher_save = """
        MATCH (p:Entity {name: $title})
        SET p.summary = $summary
        """
        with get_driver().session() as session:
            session.run(cypher_save, title=paper_title, summary=summary)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Summary generation error: {str(e)}")
    
    return {
        "title": paper_title,
        "summary": summary,
        "source_text_snippet": paper_text[:400] + "..."
    }

@app.get("/api/ingestion/history")
async def get_ingestion_history():
    """Retrieves history of ingested papers/documents from the graph."""
    cypher = """
    MATCH (e:Entity)
    WHERE e.text IS NOT NULL
    RETURN DISTINCT
        e.name AS title,
        e.type AS type,
        size(coalesce(e.text, '')) AS text_length,
        e.published_date AS published_date,
        e.fulltext_status AS fulltext_status,
        coalesce(e.created, e.updated, 0) AS created
    ORDER BY created DESC, title ASC
    LIMIT 20
    """
    try:
        with get_driver().session() as session:
            records = session.run(cypher).data()
        return {"history": records}
    except Exception as exc:
        logger.error("Failed to fetch ingestion history: %s", exc)
        return {"history": []}

@app.get("/graph", response_model=GraphResponse, dependencies=[Depends(ensure_agent)])
async def get_graph(limit: int = 120, include_stubs: bool = False):
    """Returns graph nodes and edges for visualizer UI.

    Citation stubs (title-only papers from reference lists, with their CITES
    edges) are hidden unless include_stubs=true; otherwise a single paper's
    reference list would bury its extracted concepts."""

    # 1) Extracted semantic triples (generic :RELATION edges).
    #    A :Contribution node's `name` is an internal id (prefixed with the
    #    source doc URL). For display we surface the owning paper's TITLE (via
    #    the makes_claim edge) so the node reads as the paper, while remaining a
    #    first-class :Contribution. The paper url is passed through for the drawer.
    relation_cypher = """
    MATCH (s:Entity)-[r:RELATION]->(o:Entity)
    WHERE $include_stubs OR NOT (""" + STUB_PREDICATE.format(v="s") + " OR " + STUB_PREDICATE.format(v="o") + """)
    OPTIONAL MATCH (sp:Paper)-[:RELATION {type:'makes_claim'}]->(s)
      WHERE s:Contribution
    OPTIONAL MATCH (op:Paper)-[:RELATION {type:'makes_claim'}]->(o)
      WHERE o:Contribution
    RETURN
        s.name AS s_name, s.type AS s_type, s.mention_count AS s_mention,
        coalesce(sp.name, s.name) AS s_label, sp.url AS s_url, s.statement AS s_statement,
        o.name AS e_name, o.type AS e_type, o.mention_count AS e_mention,
        coalesce(op.name, o.name) AS e_label, op.url AS e_url, o.statement AS e_statement,
        r.type AS r_type, r.confidence AS r_confidence, r.mention_count AS r_mention, r.sources AS r_sources
    LIMIT $limit
    """

    # 2) Structural + reified edges introduced by the ontology redesign.
    #    Each row carries typed endpoints so authors, papers, and reified
    #    result subgraphs surface in the visualiser (they never use :RELATION).
    #    :Result nodes are NOT :Entity-labelled, so they are coalesced with a
    #    literal "Result" type for palette colouring on the frontend.
    structural_cypher = """
    MATCH (a)-[r:AUTHORED|CITES|ACHIEVES|ON|MEASURED_BY|MENTIONS]->(b)
    WHERE $include_stubs OR NOT (""" + STUB_PREDICATE.format(v="a") + " OR " + STUB_PREDICATE.format(v="b") + """)
    OPTIONAL MATCH (ap:Paper)-[:RELATION {type:'makes_claim'}]->(a)
      WHERE a:Contribution
    OPTIONAL MATCH (bp:Paper)-[:RELATION {type:'makes_claim'}]->(b)
      WHERE b:Contribution
    RETURN
        a.name AS s_name,
        coalesce(a.type, head([l IN labels(a) WHERE l <> 'Entity'])) AS s_type,
        a.mention_count AS s_mention,
        coalesce(ap.name, a.name) AS s_label, coalesce(ap.url, a.url) AS s_url, a.statement AS s_statement,
        b.name AS e_name,
        coalesce(b.type, head([l IN labels(b) WHERE l <> 'Entity'])) AS e_type,
        b.mention_count AS e_mention,
        coalesce(bp.name, b.name) AS e_label, coalesce(bp.url, b.url) AS e_url, b.statement AS e_statement,
        type(r) AS r_type
    LIMIT $limit
    """

    # 3) Any remaining nodes with no rendered edge, so the visualiser total
    #    lines up with /stats instead of silently dropping isolated nodes.
    isolated_cypher = """
    MATCH (n)
    WHERE (n:Entity OR n:Result)
      AND ($include_stubs OR NOT """ + STUB_PREDICATE.format(v="n") + """)
    OPTIONAL MATCH (np:Paper)-[:RELATION {type:'makes_claim'}]->(n)
      WHERE n:Contribution
    RETURN
        n.name AS name,
        coalesce(n.type, head([l IN labels(n) WHERE l <> 'Entity'])) AS type,
        n.mention_count AS mention,
        coalesce(np.name, n.name) AS label, coalesce(np.url, n.url) AS url, n.statement AS statement
    LIMIT $node_limit
    """

    nodes_map: dict[str, dict] = {}
    links: list[dict] = []

    def neo_int(val) -> int:
        if isinstance(val, dict) and "low" in val:
            return val["low"] + val.get("high", 0) * (2 ** 32)
        return int(val) if val is not None else 0

    def add_node(node_id, node_type, mention, label=None, url=None, statement=None):
        if not node_id:
            return
        if node_id not in nodes_map:
            display = (label or node_id)
            node = {
                "id": node_id,
                "name": display,
                "type": node_type or "Unknown",
                "mention_count": neo_int(mention if mention is not None else 1),
            }
            # Expose the source paper URL (used by the inspector drawer's
            # "View paper" link), e.g. for Contribution nodes pointing back to
            # the owning paper.
            if url:
                node["url"] = url
            # The contribution's own one-line claim, shown in the drawer body
            # (the node label itself is the owning paper's title).
            if statement:
                node["statement"] = statement
            nodes_map[node_id] = node

    with get_driver().session() as session:
        relation_records = session.run(relation_cypher, limit=limit, include_stubs=include_stubs).data()
        structural_records = session.run(structural_cypher, limit=limit, include_stubs=include_stubs).data()
        # Allow enough headroom to backfill isolated nodes up to the node budget.
        isolated_records = session.run(isolated_cypher, node_limit=limit * 4, include_stubs=include_stubs).data()

    for rec in relation_records:
        s_id = rec.get("s_name")
        e_id = rec.get("e_name")
        # A relation whose endpoint has no name is a malformed node — skip it
        # rather than collapsing every such edge into one shared "?" hub.
        if not s_id or not e_id:
            continue
        add_node(s_id, rec.get("s_type"), rec.get("s_mention"), rec.get("s_label"), rec.get("s_url"), rec.get("s_statement"))
        add_node(e_id, rec.get("e_type"), rec.get("e_mention"), rec.get("e_label"), rec.get("e_url"), rec.get("e_statement"))
        links.append({
            "source": s_id,
            "target": e_id,
            "predicate": rec.get("r_type", "related_to"),
            "confidence": float(rec.get("r_confidence", 1.0) or 1.0),
            "mention_count": neo_int(rec.get("r_mention", 1)),
            "sources": rec.get("r_sources", []),
        })

    for rec in structural_records:
        s_id = rec.get("s_name")
        e_id = rec.get("e_name")
        if not s_id or not e_id:
            continue
        add_node(s_id, rec.get("s_type"), rec.get("s_mention"), rec.get("s_label"), rec.get("s_url"), rec.get("s_statement"))
        add_node(e_id, rec.get("e_type"), rec.get("e_mention"), rec.get("e_label"), rec.get("e_url"), rec.get("e_statement"))
        links.append({
            "source": s_id,
            "target": e_id,
            "predicate": (rec.get("r_type") or "related_to").lower(),
            "confidence": 1.0,
            "mention_count": 1,
            "sources": [],
        })

    # Backfill isolated nodes (no rendered edge) so counts match /stats.
    for rec in isolated_records:
        add_node(rec.get("name"), rec.get("type"), rec.get("mention"), rec.get("label"), rec.get("url"), rec.get("statement"))

    return GraphResponse(nodes=list(nodes_map.values()), links=links)
