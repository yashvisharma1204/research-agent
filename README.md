<div align="center">

# Research Agent

**A research assistant that reads papers, builds a knowledge graph from them, and answers questions by walking that graph.**

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Neo4j](https://img.shields.io/badge/Graph_+_Vectors-Neo4j_Aura-008CC1?style=flat-square&logo=neo4j&logoColor=white)](https://neo4j.com/)
[![MongoDB](https://img.shields.io/badge/Chat_History-MongoDB_Atlas-47A248?style=flat-square&logo=mongodb&logoColor=white)](https://www.mongodb.com/atlas)
[![Gemini](https://img.shields.io/badge/LLM-Gemini_2.5_Flash-228B22?style=flat-square&logo=google&logoColor=white)](https://deepmind.google/technologies/gemini/)
[![ONNX](https://img.shields.io/badge/Embeddings-ONNX_Runtime-005CBB?style=flat-square&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![D3](https://img.shields.io/badge/Graph_UI-D3.js-F9A03C?style=flat-square&logo=d3dotjs&logoColor=white)](https://d3js.org/)

<img width="812" height="541" alt="Self Evolving Research Agent" src="https://github.com/user-attachments/assets/ce20ad31-7171-4716-ba50-3a07ab22df79" />

</div>

---

## What it does

Give it a paper title, an arXiv ID or a topic. It finds the paper, reads the abstract and then the full PDF, and turns what it reads into a graph: the methods a paper proposes, the problems they address, the models and datasets involved, the benchmark results it reports, and which paper introduced which idea.

Ask it a question and it finds the right starting point in that graph, follows the connections around it, adds matching passages from the papers, and has Gemini write an answer from that evidence only. A second Gemini pass checks the answer against the evidence before it is returned.

The graph grows with every paper you add, and you can watch it grow live in the browser.

<img width="3024" height="1720" alt="image" src="https://github.com/user-attachments/assets/033cc31d-ff21-4123-8ffe-1992b5cb3676" />


## Why a graph and not just vector search

Vector search finds passages that *sound like* the question. It can't follow a chain like *LoRA → addresses → costly full fine-tuning → compared against → adapter layers*, and it has no idea which paper came first. A graph stores those links explicitly, so an answer can be assembled from connected facts with a clear source for each one. This project uses both: the graph for structure, vectors for the wording the graph doesn't capture.

## Highlights

**Finding the right starting point.** Most wrong answers come from starting at the wrong node, so this gets the most care:
- An exact title, arXiv ID or entity name always wins before any fuzzy matching.
- Candidates are ranked on exact match, whether they are the *origin* paper of a concept, citation count, mentions and publication year.
- Asking about a method prefers the paper that **introduced** it (ingestion records `(:Paper)-[:INTRODUCES]->(:Concept)`), so "LoRA" lands on Hu et al. 2021 rather than on a paper that only uses LoRA.
- When two papers are about equally likely, it asks *"Did you mean…?"* with title, year and citations instead of guessing.

**Reading the whole paper.** The abstract is processed first so the request returns quickly. The PDF is then downloaded in the background, trimmed to the body (Introduction to References), and extracted in windows, so the graph picks up method and results details an abstract never mentions. New nodes stream into the graph view as each window finishes.

**A graph that stays clean.**
- Name embeddings deduplicate entities at ingest ("GPT-4" and "GPT4" become one node).
- A paper's actual claims are stored as `Contribution` nodes linked to the problem they address and the mechanism they use, rather than as scattered concept fragments.
- Benchmark scores become `Result` nodes linking model, dataset and metric.
- Papers known only from reference lists are kept as lightweight stubs and hidden by default, so a single paper's bibliography doesn't bury its content.
- Repeated facts reinforce each other: relationship confidence is averaged across every paper that states it.

**Getting the right paper in.** Title lookup ignores case and punctuation but only accepts close matches, and a query that matches nothing returns "not found" rather than ingesting a random keyword hit. Lookups go through Semantic Scholar, OpenAlex and arXiv, with OpenAlex's citation ranking as the fallback when Semantic Scholar rate-limits.

**Answers you can check.** Answers cite the graph facts and passages they used. The audit pass returns a faithfulness verdict, and when it finds unsupported claims it swaps in a corrected answer.

**Built to run for free.** The whole system runs on Render's free tier (512 MB RAM) with Neo4j Aura Free. Embeddings are computed locally with ONNX Runtime (no PyTorch), one fixed-shape input at a time with the memory arena disabled, which keeps peak memory under 400 MB even while embedding a full paper. Vectors live inside Neo4j, so nothing is lost when the free instance restarts. Gemini and Semantic Scholar calls retry rate limits and overload errors with backoff.

## How it works

```
             title / arXiv ID / topic
                        │
                        ▼
   ┌──────────────── Ingestion ────────────────┐
   │ Semantic Scholar · OpenAlex · arXiv        │
   │ abstract → Gemini extraction → graph merge │
   │ PDF body → windowed extraction (background)│
   │ passages → ONNX embeddings → chunk index   │
   └────────────────────┬──────────────────────┘
                        ▼
   ┌────────────────── Neo4j ──────────────────┐
   │ Papers, concepts, contributions, results  │
   │ INTRODUCES · CITES · weighted RELATIONs    │
   │ name vectors (dedup) · chunk vectors (RAG) │
   └────────────────────┬──────────────────────┘
                        ▼
   ┌──────────────── Answering ────────────────┐
   │ route (graph / vector / hybrid)            │
   │ exact lookup → ranked seeds → or picker    │
   │ 2-hop traversal + passage search           │
   │ Gemini answer → Gemini faithfulness audit  │
   └────────────────────┬──────────────────────┘
                        ▼
        D3.js workbench: chat, live graph, inspector
```

Traversal scores each path by `confidence × log(mentions + 1) × predicate weight`, so specific relations like *addresses*, *proposes* or *benchmarked superior to* outrank vague *related to* links.

## Tech stack

| Layer | Choice |
| --- | --- |
| API | FastAPI, WebSocket for live graph updates |
| Graph and vector store | Neo4j Aura (native vector indexes) |
| LLM | Gemini 2.5 Flash: routing, extraction, answers, audit, summaries |
| Embeddings | all-MiniLM-L6-v2 on ONNX Runtime |
| Paper sources | Semantic Scholar, OpenAlex, arXiv, PyMuPDF for PDFs |
| Frontend | Single-page HTML with D3.js force layout |
| Hosting | Render (free tier) |

## Engineering notes

A few problems that shaped the design:

- **One paper became 66.** Ingesting LoRA created a node for each of its 65 references, which dominated the graph view and the paper count. References are now flagged as stubs and shown only on request.
- **The wrong paper got ingested.** A lowercase title skipped the title lookup and fell through to keyword search, which returned an unrelated paper. Title lookup now runs for any multi-word query, and keyword fallback is never used for title-like queries.
- **The service kept restarting.** Peak memory was about 590 MB against a 512 MB limit, almost all of it from embedding large batches. The cause was onnxruntime keeping memory for every new input shape. Encoding one fixed-length input at a time brought the peak under 400 MB with identical vectors.
- **Re-ingesting crashed.** The chunk-replacement query produced one row per old chunk, creating every new chunk several times. Splitting it into separate delete and create statements fixed it.

## Running it

See **[USAGE.md](USAGE.md)** for setup, configuration, the API and the graph schema.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn api.main:app --reload          # API docs at http://localhost:8000/docs
```

# Checkout
https://extraordinary-axolotl-c63e93.netlify.app 
