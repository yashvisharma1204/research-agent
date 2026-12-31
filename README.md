<div align="center">

# Self-Evolving Research Agent

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Neo4j](https://img.shields.io/badge/Database-Neo4j_Aura-008CC1?style=flat-square&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![Vector Index](https://img.shields.io/badge/Vector_Index-Neo4j_Native-008CC1?style=flat-square&logo=neo4j&logoColor=white)](https://neo4j.com/docs/cypher-manual/current/indexes/semantic-indexes/vector-indexes/)
[![Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-228B22?style=flat-square&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![ONNX](https://img.shields.io/badge/Embeddings-ONNX_Runtime-005CBB?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)



<img width="812" height="541" alt="Self Evolving Research Agent" src="https://github.com/user-attachments/assets/ce20ad31-7171-4716-ba50-3a07ab22df79" />

</div>



---

## Executive Summary

The **Self-Evolving Research Agent (Research Workbench)** is a production-grade, continuous-learning hybrid Retrieval-Augmented Generation (RAG) platform. Traditional vector-only RAG pipelines suffer from context dilution, a lack of deterministic lineage, and an inability to perform multi-hop reasoning over connected domain concepts.

This platform bridges dense semantic vector retrieval with deterministic property graph topologies. It operates as an autonomous backend that ingests unstructured scientific literature (via arXiv, Semantic Scholar, OpenAlex, RSS feeds, PDFs, or raw payloads), reads the full paper text, not just the abstract, parses semantic relationships into subject-predicate-object knowledge triples, builds an interconnected **Neo4j Knowledge Graph**, indexes dense embeddings directly in **Neo4j's native vector index** (computed locally via **ONNX Runtime**), and coordinates synthesis through **Google Gemini 2.5 Flash**.

---

## Table of Contents
- [Theoretical Foundations](#theoretical-foundations--system-philosophy)
- [System Architecture](#system-architecture--micro-layers)
- [Retrieval & Seed Selection](#retrieval--seed-selection)
- [Knowledge Graph Ontology](#knowledge-graph-schema--ontology)
- [API Reference](#api-reference-specification)
- [Environment & Setup](#environment-configuration--setup)
- [Deploying on a Small Instance](#deploying-on-a-small-instance-render-free-tier)


## Theoretical Foundations & System Philosophy


```
                           ┌─────────────────────────┐
                           │  Scientific Literature  │
                           │  (arXiv, RSS, Payloads) │
                           └────────────┬────────────┘
                                        │
                                        ▼
                           ┌─────────────────────────┐
                           │   FastAPI Orchestrator  │
                           └──────┬───────────┬──────┘
                                  │           │
       ┌──────────────────────────┘           └──────────────────────────┐
       ▼                                                                 ▼

┌───────────────────────────────────────┐                         ┌──────────────────────┐
│       Knowledge Graph Engine          │                         │ Dense Vector Engine  │
│  (Neo4j Deterministic Triples)        │                         │ (Neo4j Native Vector)│
└──────────────────┬────────────────────┘                         └──────────┬───────────┘
                   │                                                         │
                   │          ┌───────────────────────────────────┐          │
                   └─────────►│ Hybrid Traversal & Context Fusion │◄─────────┘
                              └─────────────────┬─────────────────┘
                                                │
                                                ▼
                              ┌───────────────────────────────────┐
                              │    Generative Synthesis Engine    │
                              │      (Google Gemini 2.5 Flash)    │
                              └───────────────────────────────────┘

```

### 1. Vector Search vs. Graph Traversal
Standard vector retrieval translates text blocks into embeddings $\mathbf{v} \in \mathbb{R}^d$ and performs nearest-neighbor search based on cosine similarity:

$$\text{Sim}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \|\mathbf{d}\|}$$

While effective for unstructured semantic matching, vector similarity fails to represent **explicit, multi-step relational structures** (e.g., *Model A* `USES_METHOD` *Optimization B*, which `IMPROVES` *Metric C*).

The Research Workbench implements a dual retrieval model:
* **Probabilistic Semantic Search (Neo4j Native Vector Index):** Localizes relevant document chunks across high-dimensional semantic spaces using embeddings stored directly on graph nodes.
* **Deterministic Graph Traversal (Neo4j):** Executes variable-length Cypher path traversals to collect $n$-hop relation subgraphs surrounding candidate nodes.

### 2. Solving Catastrophic Forgetting & Static Indices
Static vector indices cannot natively adapt when new information contradicts or extends prior documents without complete re-indexing. By decoupling entity persistence from raw text, our architecture dynamically updates node attributes (such as `mention_count` and node degree) and merges relation edges idempotently.

### 3. Open Information Extraction (OpenIE) Formulation
Unstructured document text is converted into set representations of relational triples:

$$\mathcal{T} = \{ (s, p, o) \mid s \in \mathcal{E}, o \in \mathcal{E}, p \in \mathcal{R} \}$$

Where $\mathcal{E}$ represents the set of extracted entities and $\mathcal{R}$ represents the set of directed predicates. Each triple is assigned an extraction confidence score $c \in [0.0, 1.0]$.

---

## System Architecture & Micro-Layers

The system is decoupled into four functional execution layers:


```

┌──────────────────────────────────────────────────────────────────────────────────┐
│                                 FASTAPI ORCHESTRATOR                             │
│  - Async I/O Event Loop        - Connection Pooling       - Cache-Aside Manager  │
└──────────┬───────────────────────────────┬───────────────────────────────┬───────┘
           │                               │                               │
           ▼                               ▼                               ▼
┌────────────────────────┐        ┌───────────────────────┐       ┌──────────────────────┐
│ INGESTION & EXTRACTION │        │ HYBRID STORAGE ENGINE │       │ GENERATIVE AI LAYER  │
│ - arXiv / RSS Fetch    │        │ - Neo4j (Graph DB)    │       │ - Gemini 2.5 Flash   │
│ - ONNX Transformer     │        │ - Neo4j Vector Index  │       │ - Lazy Summary       │
│ - Triple Extraction    │        │ - Idempotent KG Merger│       │ - Sub-graph Synthesis│
└────────────────────────┘        └───────────────────────┘       └──────────────────────┘

```

### 1. The Orchestrator (FastAPI)
Acts as the asynchronous API gateway and state machine controller.
* **Concurrency Model:** Built on Python’s native `asyncio` event loop. Unblocking tasks (e.g., remote arXiv fetching, parallel LLM inference calls) are scheduled asynchronously.
* **Cache-Aside / Read-Through Pattern:** Incoming requests for paper summaries query the primary Neo4j node attributes. On a cache miss, execution routes to the LLM generation layer, streams the response back to the API route, and asynchronously executes a node mutation back-write.

### 2. Ingestion & Extraction Engine
Executes natural language processing to extract structural graph data from raw documents.
* **Fetchers:** Resolves an ingest query in this order: arXiv ID → exact/close title match (Semantic Scholar, then OpenAlex, then arXiv) → curated reading list for known topics → citation-ranked topic search (Semantic Scholar, then OpenAlex) → arXiv keyword search (short topic queries only). Title matching ignores case and punctuation and only accepts close matches, so a near-miss is never ingested in place of the paper asked for. A query with no close match returns nothing instead of a random keyword hit.
* **Full-Text Enrichment:** After the abstract is stored and the request returns, a background task downloads the paper's PDF (arXiv or open-access link), keeps the body from *Introduction* to *References*, and runs extraction over it in a few windows. The body is also chunked for vector search. Progress is recorded on the paper as `fulltext_status`.
* **Reliability:** Gemini and Semantic Scholar calls retry transient errors (429 / 5xx) with exponential backoff. If extraction still fails, the paper and its chunks are saved anyway and the ingest response lists it under `failed` so it can be re-ingested later.
* **Entity Identification & Disambiguation:** Parses extracted entities into unified canonical forms, preventing duplicate nodes for terms like *"LLMs"*, *"Large Language Models"*, and *"large language model"*.
* **Confidence Scoring:** Triples undergo threshold filtering. Extracted relationships with confidence scores below a configurable limit ($c < \tau$) are dropped prior to database insertion.

### 3. Hybrid Storage Engine
* **Neo4j Property Graph:** Maintains transactional integrity for the knowledge graph. Stores entities as nodes and predicates as directed edges. Handles real-time graph projections for visualization and multi-hop Cypher querying.
* **Two Separated Vector Spaces (Neo4j Native Vector Index):** The system keeps two distinct embedding spaces so name-similarity and passage-similarity never pollute each other:
  * **Name embeddings** (`entity_name_embedding` index on `:Entity.name_embedding`) hold a short vector of the entity *name*, used exclusively for **entity resolution** — deduplicating *"LLMs"*, *"Large Language Models"*, and *"large language model"* into one canonical node.
  * **Chunk embeddings** (`chunk_embedding` index on `:Chunk.embedding`) hold passage-level vectors used for **semantic retrieval**. Each ingested document is split into overlapping sliding-window passages, embedded, and stored as `:Chunk` nodes linked to their source `:Entity` via `[:FROM_DOC]`. Retrieval matches at the passage level and then resolves the parent document, giving far finer precision than embedding a whole abstract as one vector.

  Text payloads are vectorized locally using ONNX Runtime transformer models, avoiding API network latency during embedding creation. Keeping vectors in Neo4j means there is no separate index file to persist — a key advantage on ephemeral hosting (e.g. free-tier PaaS) where local files are wiped on restart.

### 4. Generative AI & Synthesis Layer (Google Gemini 2.5 Flash)
* **Structured Retrieval Context:** Merges vector search results with structural graph neighborhood sub-graphs into a unified prompt context.
* **Lazy Evaluation Summarizer:** Generates standardized 3-bullet point scientific summaries bound by strict system instruction schemas.
* **Self-Correction Audit:** A second Gemini pass audits the generated answer against the retrieved context for hallucinations and returns a faithfulness verdict.

---

## Retrieval & Seed Selection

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

---

## Knowledge Graph Schema & Ontology

The Neo4j database uses a custom scientific ontology designed to capture academic literature structure. Every node carries a base `:Entity` label plus a **real Neo4j label** for its ontology type (e.g. `:Entity:Model`), applied via `apoc.create.addLabels` from a fixed whitelist so a malformed extraction can never inject an arbitrary label.


```
                         (:Entity:Paper)
                              │
        ┌─────────────────────┼──────────────────────┐
        │                     │                      │
  (makes_claim)          (proposes)              (CITES)
        │                     │                      │
        ▼                     ▼                      ▼
 (:Entity:Contribution) (:Entity:Model)         (:Entity:Paper)
        │                     │
   ┌────┴────┐          (ACHIEVES)
(addresses) (via)             │
   │         │                ▼
   ▼         ▼           (:Result)───(ON)──►(:Entity:Dataset)
(:Task)  (:Architectural       │
/Concept) Innovation)    (MEASURED_BY)
                              │
                              ▼
                       (:Entity:Metric)

```

Benchmark outcomes are **reified**: instead of a flat `(:Model)-[achieves_score]->(:Metric)` triple, a first-class `:Result` node carries the numeric evidence and links the model, dataset, and metric — so "BERT achieves 88.5 F1 on SQuAD" is a queryable subgraph with provenance.

A paper's **contributions are reified** the same way. Flat triples shatter a paper's actual contribution into disconnected `:Concept` nodes joined by weak `related_to` edges (retrieval noise). Instead, a first-class `:Contribution` node captures *what the paper did* — `(:Paper)-[makes_claim]->(:Contribution)-[addresses]->(problem)` and `-[via]->(mechanism)` — using the existing `:RELATION` edge pattern with high-signal predicates so these paths dominate graph traversal.

**Authors are provenance, not research content.** By default they are stored as a plain `authors` list property on the `:Paper` node — *not* as embedded `:Author` entities — so they no longer flood the graph or the entity vector index. Setting `EXTRACT_AUTHORS=true` restores the full `(:Author)-[:AUTHORED]->(:Paper)` subgraph (still without name embeddings).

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

### Cypher Schema Definitions
```cypher
// Enforce canonical entity name uniqueness (entities are MERGEd on name only)
CREATE CONSTRAINT entity_name IF NOT EXISTS
FOR (e:Entity) REQUIRE e.name IS UNIQUE;

// Chunk id uniqueness for idempotent re-ingestion
CREATE CONSTRAINT chunk_id IF NOT EXISTS
FOR (c:Chunk) REQUIRE c.id IS UNIQUE;

// Reified result id uniqueness for idempotent benchmark claims
CREATE CONSTRAINT result_id IF NOT EXISTS
FOR (r:Result) REQUIRE r.id IS UNIQUE;

// Performance indexes
CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.type);
CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS FOR (e:Entity) ON EACH [e.name];
CREATE INDEX relation_confidence IF NOT EXISTS FOR ()-[r:RELATION]-() ON (r.confidence);
CREATE INDEX relation_last_seen IF NOT EXISTS FOR ()-[r:RELATION]-() ON (r.last_seen);
CREATE INDEX paper_year_idx IF NOT EXISTS FOR (p:Paper) ON (p.year);

// Vector index for ENTITY RESOLUTION — short name vectors on :Entity.name_embedding
CREATE VECTOR INDEX entity_name_embedding IF NOT EXISTS
FOR (e:Entity) ON (e.name_embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}};

// Vector index for SEMANTIC RETRIEVAL — passage vectors on :Chunk.embedding
CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS
FOR (c:Chunk) ON (c.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarity_function`: 'cosine'}};

```

---

## Data Pipeline Lifecycle

```
[User / Cron Trigger] ──► POST /ingest/arxiv
                                 │
                                 ▼
                    [Fetch Raw Abstract / Metadata]
                                 │
                                 ▼
                     [ONNX Text Vectorization]
                                 │
                                 ▼
                    [Extract Triples + Results + Contributions]
                                 │
         ┌───────────────────────┴───────────────────────┐
         ▼                                               ▼
[Neo4j Cypher Idempotent MERGE]             [Neo4j Chunk Vector Write]
  - MERGE (s:Entity {name: ...})              - Split text into passages
  - :Entity + real type label (:Model)        - Embed each chunk (ONNX)
  - MERGE (s)-[r:RELATION]->(o)               - CREATE (:Chunk)-[:FROM_DOC]->(:Entity)
  - Reify (:Model)-[:ACHIEVES]->(:Result)
  - Reify (:Paper)-[makes_claim]->(:Contribution)
  - authors → :Paper.authors (property), :CITES
         │                                               │
         └───────────────────────┬───────────────────────┘
                                 │
                                 ▼
             [Response returned]  ──►  [Background: full-text enrichment]
                                          - Download PDF (arXiv / open access)
                                          - Keep Introduction → References
                                          - Extract per window, chunk the body
                                          - Set fulltext_status
                                 │
                                 ▼
                    [Ready for Context Retrieval]
                                 │
                                 ▼
                   GET /api/paper/summary/{title}
                                 │
                 ┌───────────────┴───────────────┐
            (Cache Hit)                     (Cache Miss)
                 │                               │
                 ▼                               ▼
       [Return Node Summary]            [Query Gemini 2.5 LLM]
                                                 │
                                                 ▼
                                     [Write-Back to Neo4j Node]

```

### 1. Ingestion Phase

An ingestion job is initialized via API payload or worker trigger:

1. **Fetch & Normalize:** Raw text, metadata, and DOIs are retrieved.
2. **Text Chunking & Embedding:** The payload is processed using standard sliding-window tokenization and converted into dense vectors via ONNX runtime bindings.
3. **Extraction:** The text block is analyzed to generate candidate $(s, p, o)$ triples along with confidence metrics $c$.
4. **Origin Marking:** Concepts the paper itself proposes get a `(:Paper)-[:INTRODUCES]->(:Entity)` edge.
5. **Full-Text Enrichment (background):** The PDF body is extracted in windows and chunked, as described above.

### 2. Graph Merge Strategy (Idempotent Cypher Mutations)

To prevent network graph fragmentation and duplicate entity generation, updates are wrapped in transactional Cypher `MERGE` blocks:

```cypher
UNWIND $triples AS triple
MERGE (s:Entity {name: triple.subject})
  ON CREATE SET s.type = triple.subject_type, s.mention_count = 1
  ON MATCH SET s.mention_count = s.mention_count + 1

MERGE (o:Entity {name: triple.object})
  ON CREATE SET o.type = triple.object_type, o.mention_count = 1
  ON MATCH SET o.mention_count = o.mention_count + 1

MERGE (s)-[r:RELATION {type: triple.predicate}]->(o)
  ON CREATE SET r.confidence = triple.confidence, r.sources = [triple.source_id]
  ON MATCH SET r.sources = apoc.coll.toSet(r.sources + triple.source_id);

```

---

## API Reference Specification

All endpoints are served via FastAPI with automatic OpenAPI documentation available at `/docs`.

| Method | Endpoint | Query / Body Params | Response Type | Description |
| --- | --- | --- | --- | --- |
| **GET** | `/health` | None | `JSON` | Liveness probe. Returns `{ "status": "ok" }`. |
| **GET** | `/stats` | None | `JSON` | Aggregate graph metrics. `papers` counts fully ingested papers only; `cited_stubs` counts papers known only from reference lists. |
| **POST** | `/query` | `{ "question": "string", "include_context": false, "center": null }` | `JSON` | Hybrid graph-vector retrieval, then synthesized answer from Gemini with a faithfulness audit. Returns `needs_disambiguation` + `candidates` instead of an answer when the question is ambiguous; re-send with `center` set to the chosen node. Anyone can query; `context` is admin-only. |
| **POST** | `/ingest/arxiv` | `{ "arxiv_query": "string", "max_results": 5 }` | `JSON` | Resolves the query to papers (title, arXiv ID, or topic), merges them into the graph, and queues full-text enrichment. Response includes `failed` (stored but extraction failed) and `fulltext_queued`. Requires ingestion password (HTTP Basic). |
| **POST** | `/ingest/pdf` | multipart: `file`, optional `title`, `published_date` | `JSON` | Ingests an uploaded PDF (25 MB max). Requires ingestion password. |
| **POST** | `/admin/backfill-origins` | None | `JSON` | One-off migration for data ingested before these features: derives `INTRODUCES` edges, fills `arxiv_id`, and marks citation stubs. Idempotent. Requires ingestion password. |
| **POST** | `/ingest/text` | `{ "title": "string", "text": "string", "doc_id": "", "published_date": "Unknown" }` | `JSON` | Manual ingestion of raw text / notes. Requires ingestion password (HTTP Basic). |
| **GET** | `/graph` | `?limit=120&include_stubs=false` | `JSON` | Serialized `{ nodes, links }` dataset for D3.js force-directed rendering. Citation stubs are excluded unless `include_stubs=true` (the UI's *Show cited papers* toggle). |
| **GET** | `/api/paper/summary/{paper_title}` | Path Parameter: `paper_title` | `JSON` | Read-through cache lookup for a paper summary; lazily invokes Gemini on cache miss and writes it back to the node. |
| **GET** | `/api/ingestion/history` | None | `JSON` | Recent ingested documents (title, type, text length, published date, full-text status), newest first, limited to 20. |

### API Payload Schema Examples

#### Request: `POST /query`

```json
{
  "question": "What optimization techniques are applied to DistilBERT models?",
  "include_context": false
}

```

#### Response: `POST /query`

```json
{
  "question": "What optimization techniques are applied to DistilBERT models?",
  "answer": "DistilBERT models primarily utilize Knowledge Distillation during pre-training, combined with 8-bit Quantization to reduce inference latency without significant accuracy degradation...",
  "entity_seeds": ["DistilBERT", "Knowledge Distillation"],
  "graph_triple_count": 12,
  "vector_result_count": 5,
  "route": "hybrid",
  "model": "gemini-2.5-flash",
  "is_faithful": true,
  "critique_notes": "None",
  "context": null,
  "seeds": [
    {"name": "DistilBERT, a distilled version of BERT", "type": "Paper", "year": 2019, "citations": 6000, "score": 9.4}
  ],
  "needs_disambiguation": false,
  "candidates": []
}

```

> When `include_context` is `true`, the `context` field is populated with the
> raw `graph_triples` and `vector_results` used to synthesize the answer.

---

## Frontend System Engineering & Graph Physics

The frontend UI (`index.html`) is designed for high-throughput visualization without the runtime overhead of complex JavaScript frameworks.
<img width="3024" height="1720" alt="image" src="https://github.com/user-attachments/assets/12cfde78-f3c3-415b-94f8-c434ef812e25" />



### 1. Bento UI Architecture

Structured using CSS Grid (`.workbench-grid`) to isolate visualization components:

* **Hushed Color Palette:** High-contrast neutral tones (`#F8F9FA`, `#1E293B`) reduce visual fatigue during graph analysis.
* **Responsive Layout:** Adjusts component density based on view size while maintaining visual hierarchy.
* **Chat:** Each answer shows the node it was centred on, with a *show in graph* link. Ambiguous questions get a *"Did you mean…?"* picker (title, year, citations).
* **Graph Controls:** *Show cited papers* toggles citation stubs (hidden by default). The History tab shows each paper's full-text status.

### 2. D3.js Force Simulation Dynamics

The visualization canvas uses `d3-force` to map graph database nodes to a 2D physics engine:

* **Node Repulsion (`forceManyBody`):** Applied with a negative strength scalar to prevent node overlap:
$$F_{\text{repulsion}} = \frac{-\gamma}{d^2}$$


* **Radial Categorical Gravity (`forceRadial`):** Pulls nodes toward distinct concentric radius bands based on their ontological `type`:
$$F_{\text{radial}} = \alpha \cdot (r_{\text{target}} - r_{\text{current}})$$


* **Dynamic Node Radii:** Node size scales relative to its structural importance using logarithmically bucketed degree frequencies:
$$R(n) = R_{\text{base}} + k \cdot \log(1 + \text{mentionCount}(n))$$


* **Ontological Palette Mapping** (representative subset of `COLOR_PALETTE`):
* `Paper` $\rightarrow$ Sky Blue (`#0ea5e9`)
* `Model` $\rightarrow$ Light Blue (`#e0f2fe`)
* `Dataset` $\rightarrow$ Fuchsia (`#d946ef`)
* `Metric` $\rightarrow$ Crimson (`#f42a55`)
* `Concept` $\rightarrow$ Emerald (`#10b981`)
* `Author` $\rightarrow$ Pale Yellow (`#fef9c3`)
* `Organisation` $\rightarrow$ Rose (`#ffe4e6`)
* `Unknown` $\rightarrow$ Terracotta (`#db6e4d`) — fallback for unclassified nodes



### 3. Inspector Drawer Mechanics

Clicking a node halts the local simulation execution loop to release CPU resources. It triggers a slide-out drawer (`.inspector-drawer`) that retrieves cached Gemini summaries from `/api/paper/summary/{title}` and presents extracted relation metrics.

---

## Environment Configuration & Setup

### Environment Variables (`.env`)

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
CORS_ALLOW_ORIGINS=*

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

# Embedding batch size (lower = less memory)
EMBED_BATCH_SIZE=8

```

> Embeddings are computed locally with ONNX Runtime (`all-MiniLM-L6-v2`, 384-dim)
> and stored directly on Neo4j nodes — there is no separate vector index file to
> configure or persist.

### Local Installation & Execution

Requires **Python 3.11–3.13**. Python 3.14 is not supported yet (`numpy` fails to build).

```bash
# 1. Clone repository
git clone https://github.com/yashvisharma1204/research-agent.git
cd research-agent

# 2. Virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Start Neo4j (compose file includes APOC), or point NEO4J_URI at Neo4j Aura
docker compose up -d neo4j

# 5. Backend (API docs at http://localhost:8000/docs)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# 6. Frontend, in a second terminal (open http://localhost:3000 and set the API URL to http://localhost:8000)
cd frontend && python3 -m http.server 3000

# Tests
python -m pytest -q
```

If you are upgrading an existing graph, run `POST /admin/backfill-origins` once after deploying.

## Deploying on a Small Instance (Render Free Tier)

The free tier has 512 MB of RAM, and the embedding model is the largest consumer (~220 MB once loaded). The embedder is tuned to stay under the limit: it encodes in batches of `EMBED_BATCH_SIZE`, runs onnxruntime with its memory arena disabled on one thread, and loads only the `tokenizers` library rather than `transformers`. Locally this keeps peak memory around 400 MB.

* **Start command:** run a single worker (`uvicorn api.main:app --host 0.0.0.0 --port $PORT`). Each extra worker loads its own copy of the model.
* **Environment:** set `MALLOC_ARENA_MAX=2` to stop glibc from holding freed memory across threads.
* **Sleep:** free instances sleep after ~15 minutes idle. Full-text enrichment runs in the background for a minute or two per paper, so keep the service awake until the History tab shows `full text: done`.
* **Neo4j Aura Free** pauses after ~3 days without queries; resume it from the Aura console.

---
<div align="center">
Self-Evolving Research Agent • Built for Autonomous Scientific Knowledge Discovery
</div>
