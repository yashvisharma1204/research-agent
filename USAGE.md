# Usage & Reference

Setup, configuration, API and graph schema. For what the project is and why it's built this way, see the [README](README.md).

## Setup

Requires **Python 3.11–3.13** (Python 3.14 is not supported yet: `numpy` fails to build), a Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey), and Neo4j 5.11+ (Aura Free works).

```bash
git clone https://github.com/yashvisharma1204/research-agent.git
cd research-agent

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Create .env (see Configuration below). Minimum:
#   GEMINI_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, INGESTION_PASSWORD

# Neo4j: either point NEO4J_URI at Aura, or run it locally (compose file includes APOC)
docker compose up -d neo4j

# Backend (interactive API docs at http://localhost:8000/docs)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Frontend, in a second terminal: open http://localhost:3000 and set the API URL to http://localhost:8000
cd frontend && python3 -m http.server 3000
```

Schema (constraints and indexes) is created automatically on startup. When upgrading a graph built by an older version, run `POST /admin/backfill-origins` once.

**Auth.** Chat, ingestion and saved chats are admin-only, protected by `INGESTION_PASSWORD`. `POST /auth/login` (HTTP Basic, username ignored) returns a signed token valid for `ADMIN_TOKEN_HOURS` (default 12); send it as `Authorization: Bearer <token>`. HTTP Basic with the password also works on every admin route, for Swagger and curl. After `AUTH_MAX_FAILURES` (5) wrong passwords an IP is locked out for `AUTH_LOCKOUT_SECONDS` (900) with 429. Changing the password invalidates all tokens. Without a password set, admin endpoints return 503. Guests can browse the graph, stats, history and stored paper summaries; generating a new summary (a Gemini call) is admin-only, so guests see the abstract instead.

**Tests.** `python -m pytest -q`

## Configuration

All settings are environment variables (or `.env`). The Neo4j, Gemini and `INGESTION_PASSWORD` values are required; everything else has a default.

```bash
# Neo4j Database Configuration
NEO4J_URI=bolt://localhost:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=YourSecurePassword

# Google Gemini API (required for routing, extraction, and synthesis)
GEMINI_API_KEY=your-gemini-api-key

# Ingestion auth — password-only. If unset, the /ingest/* endpoints are disabled.
INGESTION_PASSWORD=your-ingestion-password

# CORS — comma-separated allowed origins. Defaults to "*".
# Credentials are only enabled when explicit (non-wildcard) origins are set.
CORS_ALLOW_ORIGINS=*   # in production set your frontend, e.g. https://your-site.netlify.app

# Ingestion tuning (optional)
RESEARCH_TOPICS=large language models,retrieval augmented generation,knowledge graphs
FETCH_INTERVAL_HOURS=24
MAX_PAPERS_PER_TOPIC=20
TRIPLE_EXTRACTION_METHOD=llm
ENTITY_MERGE_THRESHOLD=0.92

# Author handling. Default (false): authors are stored as a plain `authors`
# list property on the :Paper node — no embedded :Author entities, keeping the
# graph + vector index focused on research content. Set true to restore the
# (:Author)-[:AUTHORED]->(:Paper) subgraph (still without name embeddings).
EXTRACT_AUTHORS=false

# RAG retrieval tuning (optional)
GRAPH_HOP_LIMIT=2
VECTOR_TOP_K=5
GRAPH_TRIPLE_LIMIT=40
SEED_RESOLUTION_THRESHOLD=0.55
SEED_RESOLUTION_TOP_K=3

# Seed ranking weights and disambiguation (optional)
SEED_TOP_N=2
SEED_W_EXACT=5.0
SEED_W_ORIGIN=3.0
SEED_W_CITATIONS=2.0
SEED_W_MENTIONS=1.0
SEED_W_EARLIEST=0.5
DISAMBIGUATION_MARGIN=0.75
DISAMBIGUATION_MAX=5

# Full-text enrichment (optional). Each window is one Gemini call.
FULLTEXT_ENABLED=true
FULLTEXT_MAX_WINDOWS=4
FULLTEXT_WINDOW_CHARS=12000
FULLTEXT_MAX_CHARS=120000

# External APIs (optional)
GEMINI_MAX_RETRIES=4
GEMINI_RETRY_BASE_SECONDS=2
SEMANTIC_SCHOLAR_API_KEY=        # free key; the keyless pool rate-limits often
SEMANTIC_SCHOLAR_MAX_RETRIES=3
OPENALEX_EMAIL=                  # puts OpenAlex requests in the faster "polite pool"

# Embedding memory controls. Defaults keep memory flat on 512 MB instances.
EMBED_BATCH_SIZE=1
EMBED_FIXED_PADDING=true

```

## Deploying on Render free tier

The free tier has 512 MB of RAM. The embedding model is the largest consumer (~220 MB once loaded); the embedder encodes one text at a time padded to a fixed length (so onnxruntime never caches allocations for new input shapes), runs without its memory arena on one thread, and loads only the `tokenizers` library. Locally this keeps peak memory under 400 MB, including embedding a full paper.

- Run a single worker: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`. Each extra worker loads its own copy of the model.
- Set `MALLOC_ARENA_MAX=2` so glibc doesn't hold on to freed memory.
- Free instances sleep after ~15 minutes idle. Full-text enrichment runs in the background for a minute or two per paper, so keep the service awake until the History tab shows `full text: done`.
- Neo4j Aura Free pauses after ~3 days without queries; resume it from the Aura console.

## API

Interactive docs are served at `/docs`.

| Method | Endpoint | Query / Body Params | Response Type | Description |
| --- | --- | --- | --- | --- |
| **GET** | `/health` | None | `JSON` | Liveness probe. Returns `{ "status": "ok" }`. |
| **GET** | `/stats` | None | `JSON` | Aggregate graph metrics. `papers` counts fully ingested papers only; `cited_stubs` counts papers known only from reference lists. |
| **POST** | `/query` | `{ "question": "string", "include_context": false, "center": null }` | `JSON` | Hybrid graph-vector retrieval, then synthesized answer from Gemini with a faithfulness audit. Returns `needs_disambiguation` + `candidates` instead of an answer when the question is ambiguous; re-send with `center` set to the chosen node. `sources` lists the documents cited as `[n]` in the answer. Requires the admin password. |
| **POST** | `/ingest/arxiv` | `{ "arxiv_query": "string", "max_results": 5 }` | `JSON` | Resolves the query to papers (title, arXiv ID, or topic), merges them into the graph, and queues full-text enrichment. Response includes `failed` (stored but extraction failed) and `fulltext_queued`. Requires ingestion password (HTTP Basic). |
| **POST** | `/ingest/pdf` | multipart: `file`, optional `title`, `published_date` | `JSON` | Ingests an uploaded PDF (25 MB max). Requires ingestion password. |
| **POST** | `/admin/backfill-origins` | None | `JSON` | One-off migration for data ingested before these features: derives `INTRODUCES` edges, fills `arxiv_id`, and marks citation stubs. Idempotent. Requires ingestion password. |
| **POST** | `/ingest/text` | `{ "title": "string", "text": "string", "doc_id": "", "published_date": "Unknown" }` | `JSON` | Manual ingestion of raw text / notes. Requires ingestion password (HTTP Basic). |
| **GET** | `/graph` | `?limit=120&include_stubs=false` | `JSON` | Serialized `{ nodes, links }` dataset for D3.js force-directed rendering. Citation stubs are excluded unless `include_stubs=true` (the UI's *Show cited papers* toggle). |
| **GET** | `/api/paper/summary/{paper_title}` | Path Parameter: `paper_title` | `JSON` | Read-through cache lookup for a paper summary; lazily invokes Gemini on cache miss and writes it back to the node. |
| **GET** | `/api/ingestion/history` | None | `JSON` | Recent ingested documents (title, type, text length, published date, full-text status), newest first, limited to 20. |

## Retrieval and seed ranking

Every graph answer starts from one or two *seed* nodes, and the traversal fans out from them. Choosing the right seed matters more than anything downstream, so `/query` picks it in stages:

1. **Exact lookup first.** If the question is a paper title or an arXiv ID, or an entity extracted from it matches a node name exactly (case-insensitive, including a parenthesised abbreviation such as `Low-Rank Adaptation (LoRA)`), that node is the seed. Vector search is not used for seeding in this case.
2. **Loose matching otherwise.** Substring matches plus names found through the `entity_name_embedding` index.
3. **Seed ranking.** Candidates are scored and the top `SEED_TOP_N` (default 2) are traversed:

   ```
   score = 5.0·exact + 3.0·origin + 2.0·citations + 1.0·mentions + 0.5·earliest
   ```

   `exact` and `origin` are 0/1. Citations and mentions are log-scaled to 0–1 across the candidates, and `earliest` gives the oldest candidate the full weight. All weights are configurable (`SEED_W_*`).
4. **Concept → origin paper.** Ingestion records `(:Paper)-[:INTRODUCES]->(:Entity)` for concepts a paper proposes. A concept with a known origin is folded into that paper as one candidate, so asking about a method prefers the paper that introduced it over papers that merely use it.
5. **Disambiguation.** When no exact match exists and the two best papers score within `DISAMBIGUATION_MARGIN`, `/query` returns `needs_disambiguation` with a candidate list (title, year, citations) instead of guessing. The UI shows it as a *"Did you mean…?"* picker, and the choice is re-sent as `center`.

Citation stubs (title-only papers from reference lists) are only used as seeds when named exactly.

To tune the weights, ask questions whose correct starting paper you know, check `seeds` in the `/query` response (as admin, with `include_context: true`), and change one `SEED_W_*` value at a time.

## Graph schema

Every node is an `:Entity` with its ontology type also applied as a label (`:Paper`, `:Model`, `:Concept`, …). Extracted relations are a single `:RELATION` edge type with the predicate in `type`; structural edges have their own types.

### Node Constraints & Properties (`:Entity`)

Nodes represent core concepts, artifacts, authors, and methodologies.

| Property | Type | Indexing | Description |
| :--- | :--- | :--- | :--- |
| `name` | `STRING` | **Unique Constraint** | Canonical entity identifier (e.g., `"DistilBERT"`). |
| `type` | `STRING` | Range Index | Ontology type, mirrored as a Neo4j label: `Model`, `ArchitecturalInnovation`, `TrainingObjective`, `LossFunction`, `HardwareConstraint`, `Dataset`, `Metric`, `Task`, `Concept`, `Author`, `Organisation`, `Paper`, `Document`, or `Unknown`. |
| `name_embedding` | `LIST<FLOAT>` | Vector Index | 384-dim name vector used **only** for entity resolution / dedup. Deliberately absent on reified `:Contribution` nodes and on `:Author` nodes (when `EXTRACT_AUTHORS=true`) so provenance/claim nodes never pollute the resolution index. |
| `mention_count` | `INTEGER` | None | Frequency counter incremented on distinct paper ingestion. |
| `text` | `STRING` | None | Raw unstructured text snippet or original abstract payload. |
| `summary` | `STRING` | None | Cached 3-bullet markdown summary generated by Gemini. |
| `citations` / `venue` / `year` / `url` | mixed | None | Paper metadata promoted onto first-class `:Paper` nodes. |
| `authors` | `LIST<STRING>` | None | Author names stored as a lightweight property on `:Paper` nodes (default). Not embedded as entities unless `EXTRACT_AUTHORS=true`. |
| `arxiv_id` | `STRING` | None | Bare arXiv id (e.g. `2106.09685`) on `:Paper` nodes; used for exact lookup and PDF download. |
| `stub` | `BOOLEAN` | None | `true` for title-only papers created from another paper's reference list; cleared when the paper itself is ingested. Stubs are hidden from the graph view and `/stats` paper count by default. |
| `fulltext_status` | `STRING` | None | Full-text enrichment state: `pending`, `done`, `partial`, `failed`, or `unavailable` (no PDF). |

### Reified Result Nodes (`:Result`)

| Property | Type | Description |
| :--- | :--- | :--- |
| `id` | `STRING` | **Unique Constraint** — deterministic `<model>::<dataset>::<metric>` for idempotent re-ingestion. |
| `value` | `STRING` | The reported score as stated (e.g., `"88.5"`, `"92.3%"`). |
| `source` | `STRING` | Originating document id for provenance. |

### Reified Contribution Nodes (`:Entity:Contribution`)

A `:Contribution` captures a paper's actual contribution as a navigable node rather than scattered `:Concept` fragments. It links to the problem it `addresses` and the mechanism it works `via`.

| Property | Type | Description |
| :--- | :--- | :--- |
| `name` | `STRING` | Deterministic id `<source_id>::contrib::<sha1[:12]>` for idempotent re-ingestion. |
| `statement` | `STRING` | One-sentence description of the contribution in the paper's own terms. |
| `kind` | `STRING` | Controlled vocabulary: `proposes_method`, `fixes_limitation`, `improves_metric`, `new_dataset`. |
| `source` | `STRING` | Originating document id for provenance. |

### Edge Types

Extracted semantic triples use a single generic `:RELATION` edge (predicate stored in `type`). Structural edges use dedicated relationship types.

| Relationship | Endpoints | Purpose |
| :--- | :--- | :--- |
| `:RELATION` | `(:Entity)-[:RELATION]->(:Entity)` | Extracted predicate (`type`, `confidence`, `sources`, `mention_count`). Also carries the reified-contribution predicates `makes_claim`, `addresses`, and `via` (registered as high-signal weights so contribution paths dominate traversal). |
| `:FROM_DOC` | `(:Chunk)-[:FROM_DOC]->(:Entity)` | Links a passage chunk to its source document node. |
| `:ACHIEVES` / `:ON` / `:MEASURED_BY` | `(:Model)`→`(:Result)`→`(:Dataset)` / `(:Metric)` | Reified benchmark result subgraph. |
| `:AUTHORED` | `(:Author)-[:AUTHORED]->(:Paper)` | Authorship for the literature network. **Only written when `EXTRACT_AUTHORS=true`**; by default authors live as the `:Paper.authors` property instead. |
| `:CITES` | `(:Paper)-[:CITES]->(:Paper)` | Citation edges (cited papers created as lightweight stubs with `stub: true`). |
| `:INTRODUCES` | `(:Paper)-[:INTRODUCES]->(:Entity)` | The paper that introduced a concept or method. Drives concept → origin-paper seed ranking. |
| `:MENTIONS` | `(:Paper)-[:MENTIONS]->(:Entity)` | Structural anchor from a paper to the entities extracted from its text (not traversed for answers). |

Constraints and indexes are defined in [`graph/schema.cypher`](graph/schema.cypher) and applied on startup by `graph/neo4j_client.py`.

## Project layout

```text
api/
  main.py            FastAPI app: query, ingest, graph, stats, summaries, auth
  graph_events.py    WebSocket hub for live graph updates
ingestion/
  fetchers.py        Paper lookup: Semantic Scholar, OpenAlex, arXiv, RSS
  extractors.py      Triple / result / contribution extraction (llm | rebel | gliner)
  fulltext.py        Background PDF download and windowed extraction
graph/
  merger.py          Entity resolution, idempotent upserts, stubs, origin edges
  neo4j_client.py    Driver and schema bootstrap
  schema.cypher      Constraints and indexes
rag/
  router.py          Route a question: graph, vector or hybrid
  retriever.py       Exact lookup, seed ranking, traversal, vector search, chunk indexing
  synthesiser.py     Answer generation and faithfulness audit
utils/
  embedder.py        ONNX MiniLM embeddings and text chunking
  gemini.py          Gemini client and retry helper
frontend/
  index.html         Workbench: chat, D3 graph, ingest, history
tests/               pytest suite
```
