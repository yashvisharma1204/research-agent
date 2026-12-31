"""
rag/retriever.py
Two retrieval strategies, fused into a single context bundle:
  1. Graph traversal — Multi-hop Cypher reasoning over Neo4j (Day 10) with Layer 3 Predicate Weighting
  2. Vector search   — Native Neo4j Vector index similarity
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import NamedTuple
from neo4j import Driver
from google.genai import types

from config import cfg, get_predicate_weight
from graph.merger import STUB_PREDICATE, extract_arxiv_id
from rag.router import route_query
from utils.embedder import encode as _encode, chunk_text as _chunk_text
from utils.gemini import get_client, generate_content as _gen

logger = logging.getLogger(__name__)

# ── Data types ─────────────────────────────────────────────────────────────────

class GraphTriple(NamedTuple):
    subject: str
    predicate: str
    obj: str
    confidence: float
    mention_count: int
    retrieval_score: float = 0.0


class VectorResult(NamedTuple):
    text: str
    score: float
    doc_id: str


class RetrievalContext(NamedTuple):
    graph_triples: list[GraphTriple]
    vector_results: list[VectorResult]
    entity_names: list[str]
    paper_abstracts: tuple[str, ...] = ()
    route: str = "hybrid"
    # Ranked starting nodes actually used (best first), as plain dicts.
    seeds: tuple[dict, ...] = ()
    # Set instead of an answer when several papers match about equally well.
    needs_disambiguation: bool = False
    candidates: tuple[dict, ...] = ()


@dataclass
class SeedCandidate:
    """One possible starting point for traversal.

    Concepts that have a known origin paper are folded into that paper
    (`key` is the paper title, the concept goes in `via_concepts`), so "LoRA"
    and the LoRA paper compete as one candidate and the origin paper wins over
    papers that merely mention LoRA.
    """
    key: str
    type: str = "Unknown"
    citations: int = 0
    mentions: int = 1
    year: int | None = None
    exact: bool = False
    via_concepts: set[str] = field(default_factory=set)
    score: float = 0.0

    @property
    def is_paper(self) -> bool:
        return self.type in ("Paper", "Document")

    @property
    def start_nodes(self) -> list[str]:
        return [self.key, *sorted(self.via_concepts - {self.key})]

    def as_dict(self) -> dict:
        return {
            "name": self.key,
            "type": self.type,
            "year": self.year,
            "citations": self.citations,
            "score": round(self.score, 3),
        }


def _year_of(published_date, year) -> int | None:
    """Best-effort 4-digit year from a published_date ('2021-06-17') or year."""
    for val in (published_date, year):
        m = re.match(r"\s*(\d{4})", str(val or ""))
        if m:
            return int(m.group(1))
    return None


def _is_acronym_of(name: str, term: str) -> bool:
    """True when *name* is "Long Form (TERM)" and TERM abbreviates the long
    form: "Low-Rank Adaptation (LoRA)" yes, "GPT-2 M (LoRA)" no.
    The capital letters of the abbreviation must equal the initials of the
    words before the bracket (words split on spaces and hyphens)."""
    m = re.match(r"^(.*?)\s*\(([^()]+)\)\s*$", name or "")
    if not m or m.group(2).strip().lower() != (term or "").strip().lower():
        return False
    caps = "".join(ch for ch in m.group(2) if ch.isupper()).lower()
    initials = "".join(w[0] for w in re.split(r"[\s\-]+", m.group(1)) if w).lower()
    return len(caps) >= 2 and caps == initials


def _matches_by_id(row: dict, arxiv_id: str) -> bool:
    return bool(arxiv_id) and row.get("arxiv_id") == arxiv_id or bool(
        arxiv_id and arxiv_id in (row.get("url") or "")
    )


def _norm_query(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().strip("\"'`\u201c\u201d\u2018\u2019 .?!")).lower()


# Shared Cypher: candidate nodes plus the best origin paper (earliest, then
# most cited) that INTRODUCES each one.
_CANDIDATE_RETURN = """
OPTIONAL MATCH (o:Entity)-[:INTRODUCES]->(n)
WITH n, o ORDER BY coalesce(toInteger(left(o.published_date, 4)), toInteger(o.year), 9999) ASC,
                   coalesce(o.citations, 0) DESC
WITH n, collect(o)[0] AS o
RETURN n.name AS name, n.type AS type, n.citations AS citations,
       """ + STUB_PREDICATE.format(v="n") + """ AS stub,
       n.arxiv_id AS arxiv_id, n.url AS url,
       n.mention_count AS mentions, n.published_date AS pd, n.year AS year,
       o.name AS o_name, o.type AS o_type, o.citations AS o_citations,
       o.mention_count AS o_mentions, o.published_date AS o_pd, o.year AS o_year
LIMIT 100
"""


# ── Unified Graph & Vector Retriever ──────────────────────────────────────────

class GraphRetriever:
    _EXTRACTOR_SYSTEM = (
        "You are an entity extractor for a knowledge graph. Extract the core "
        "technical concepts, AI models, or frameworks from the query. Return "
        "ONLY a comma-separated list of terms. Do not include markdown, "
        "explanations, or quotes."
    )

    def __init__(self, driver: Driver):
        self.driver = driver
        self._client = get_client()

    def extract_entities_from_query(self, query: str) -> list[str]:
        """Uses Gemini to intelligently extract entities instead of regex."""
        try:
            response = _gen(self._client, what="query entities", retries=1,
                model=cfg.LLM_MODEL,
                contents=query,
                config=types.GenerateContentConfig(
                    system_instruction=self._EXTRACTOR_SYSTEM,
                ),
            )
            if response.text:
                entities = [e.strip() for e in response.text.split(",") if e.strip()]
                logger.debug("Gemini extracted entities: %s", entities)
                return entities
            return []
        except Exception as exc:
            logger.warning("Gemini entity extraction failed: %s", exc)
            return []

    def resolve_seed_entities(self, seeds: list[str]) -> list[str]:
        """Resolve raw query seed terms to canonical node names using the
        `entity_name_embedding` vector index.

        This is the retrieval-side counterpart to the ingest-time entity
        resolution in KGMerger._resolve_entity. Substring matching alone misses
        synonym/abbreviation pairs ("LLM" vs "Large Language Model") because they
        share no common substring. Embedding each seed and querying the name
        vector index bridges that gap, finally exercising the index the README
        advertises for dedup.

        Returns the union of the original seeds and every canonical name whose
        name-embedding similarity to a seed is >= SEED_RESOLUTION_THRESHOLD
        (loose, recall-oriented). The originals are kept so the downstream
        substring match still works and nothing that resolved before regresses.
        Best-effort: on any embedding/index failure the originals pass through.
        """
        if not seeds:
            return []

        resolved: dict[str, None] = {s: None for s in seeds}  # ordered set

        try:
            embeddings = _encode(seeds)
        except Exception as exc:
            logger.debug("Seed embedding unavailable, using raw seeds: %s", exc)
            return list(resolved.keys())

        cypher = """
        CALL db.index.vector.queryNodes('entity_name_embedding', $k, $embedding)
        YIELD node, score
        WHERE score >= $threshold
        RETURN node.name AS name, score
        ORDER BY score DESC
        """
        try:
            with self.driver.session() as session:
                for i, seed in enumerate(seeds):
                    records = session.run(
                        cypher,
                        k=cfg.SEED_RESOLUTION_TOP_K,
                        embedding=embeddings[i].tolist(),
                        threshold=cfg.SEED_RESOLUTION_THRESHOLD,
                    ).data()
                    for rec in records:
                        name = rec["name"]
                        if name not in resolved:
                            logger.debug(
                                "Seed resolution (vector): '%s' -> '%s' (sim=%.3f)",
                                seed, name, rec["score"],
                            )
                            resolved[name] = None
        except Exception as exc:
            logger.warning("Vector seed resolution unavailable (%s); using raw seeds", exc)

        return list(resolved.keys())

    # ── Seed lookup & ranking ─────────────────────────────────────────────────

    def _rows_to_candidates(self, rows: list[dict], exact: bool) -> list[SeedCandidate]:
        merged: dict[str, SeedCandidate] = {}
        for r in rows:
            if r.get("type") == "Contribution":
                continue
            # Citation stubs (title-only papers from reference lists) carry no
            # content; only use one when the user named it exactly.
            if r.get("stub") and not exact:
                continue
            if r.get("o_name"):
                # Concept with a known origin: the origin paper is the candidate.
                key, ctype = r["o_name"], r.get("o_type") or "Paper"
                cit, ment = r.get("o_citations"), r.get("o_mentions")
                year = _year_of(r.get("o_pd"), r.get("o_year"))
                via = {r["name"]}
            else:
                key, ctype = r["name"], r.get("type") or "Unknown"
                cit, ment = r.get("citations"), r.get("mentions")
                year = _year_of(r.get("pd"), r.get("year"))
                via = set()
            cand = merged.get(key)
            if cand is None:
                cand = merged[key] = SeedCandidate(
                    key=key, type=ctype, citations=int(cit or 0),
                    mentions=int(ment or 1), year=year,
                )
            cand.exact = cand.exact or exact
            cand.via_concepts |= via
        return list(merged.values())

    def find_exact(self, query: str, terms: list[str] | None = None) -> list[SeedCandidate]:
        """Exact lookup before any semantic search: arXiv id, then a
        case-insensitive full-name match on the query and on *terms*."""
        names = [_norm_query(x) for x in [query, *(terms or [])] if _norm_query(x)]
        arxiv_id = extract_arxiv_id(query)
        if not names and not arxiv_id:
            return []
        url_re = (
            r"(?i).*arxiv\.org/(abs|pdf)/" + re.escape(arxiv_id) + r"(v\d+)?(\.pdf)?/?$"
            if arxiv_id else "$^"
        )
        cypher = """
        MATCH (n:Entity)
        WHERE toLower(n.name) IN $names
           // Parenthesised abbreviation: "lora" -> "Low-Rank Adaptation (LoRA)"
           OR ANY(x IN $names WHERE size(x) >= 2 AND toLower(n.name) CONTAINS '(' + x + ')')
           OR ($aid <> '' AND (n.arxiv_id = $aid OR n.url =~ $url_re))
        """ + _CANDIDATE_RETURN
        try:
            with self.driver.session() as s:
                rows = s.run(cypher, names=names, aid=arxiv_id, url_re=url_re).data()
        except Exception as exc:
            logger.warning("Exact lookup failed: %s", exc)
            return []
        rows = [
            r for r in rows
            if r["name"].lower() in names or _matches_by_id(r, arxiv_id)
            or any(_is_acronym_of(r["name"], x) for x in names)
        ]
        return self._rows_to_candidates(rows, exact=True)

    def find_fuzzy(self, seeds: list[str]) -> list[SeedCandidate]:
        """Loose candidates: case-insensitive substring match plus names found
        through the name-embedding vector index."""
        if not seeds:
            return []
        resolved = self.resolve_seed_entities(seeds)
        cypher = """
        MATCH (n:Entity)
        WHERE n.name IN $resolved
           OR ANY(s IN $seeds WHERE toLower(n.name) CONTAINS toLower(s))
        """ + _CANDIDATE_RETURN
        try:
            with self.driver.session() as s:
                rows = s.run(cypher, seeds=seeds, resolved=resolved).data()
        except Exception as exc:
            logger.warning("Fuzzy seed lookup failed: %s", exc)
            return []
        return self._rows_to_candidates(rows, exact=False)

    @staticmethod
    def rank_seeds(cands: list[SeedCandidate]) -> list[SeedCandidate]:
        """Score and sort candidates (best first): exact match, origin-paper
        status, citation count, mention count and earliest year."""
        if not cands:
            return []
        max_cit = max(c.citations for c in cands)
        max_men = max(c.mentions for c in cands)
        years = [c.year for c in cands if c.year]
        lo, hi = (min(years), max(years)) if years else (0, 0)
        for c in cands:
            cit = math.log1p(c.citations) / math.log1p(max_cit) if max_cit else 0.0
            men = math.log1p(c.mentions) / math.log1p(max_men) if max_men else 0.0
            early = (hi - c.year) / (hi - lo) if c.year and hi > lo else (1.0 if c.year else 0.0)
            c.score = (
                cfg.SEED_W_EXACT * c.exact
                + cfg.SEED_W_ORIGIN * bool(c.via_concepts)
                + cfg.SEED_W_CITATIONS * cit
                + cfg.SEED_W_MENTIONS * men
                + cfg.SEED_W_EARLIEST * early
            )
        return sorted(cands, key=lambda c: c.score, reverse=True)

    def multi_hop_traverse(
        self,
        entity_names: list[str],
        limit: int | None = None,
        seed_nodes: list[str] | None = None,
    ) -> list[GraphTriple]:
        """
        Traverses up to 2 hops across the graph to extract contextual paths,
        incorporating Layer 3 high-signal semantic predicate weighting.
        """
        limit = limit or cfg.GRAPH_TRIPLE_LIMIT
        if not entity_names and not seed_nodes:
            return []

        # Ranked start nodes (exact node names) bypass the loose matching below.
        resolved_seeds = seed_nodes if seed_nodes else self.resolve_seed_entities(entity_names)
        if seed_nodes:
            entity_names = []

        # Resolve raw seeds to canonical node names via the name-embedding vector
        # index so abbreviations/synonyms reach the right node. Resolved names
        # are exact node names, so they can be matched exactly (index-backed) in
        # addition to the original loose substring match.

        # Variable length multi-hop matching (1 to 2 hops deep) targeting the custom :RELATION edge type.
        # A node seeds the traversal if it matches a resolved name EXACTLY, or if
        # any raw term is a case-insensitive substring of its name (legacy path).
        cypher = """
        MATCH (seed:Entity)
        WHERE seed.name IN $resolved
           OR ANY(s IN $seeds WHERE toLower(seed.name) CONTAINS toLower(s))
        MATCH path = (seed)-[r*1..2]-(neighbor:Entity)
        WHERE seed <> neighbor
        UNWIND relationships(path) AS rel
        WITH startNode(rel) AS s_node, endNode(rel) AS t_node, rel
        RETURN DISTINCT 
            CASE WHEN s_node.type = 'Contribution' AND s_node.statement IS NOT NULL
                 THEN 'Contribution: ' + s_node.statement ELSE s_node.name END AS subject,
            coalesce(rel.type, 'related_to') AS predicate,
            CASE WHEN t_node.type = 'Contribution' AND t_node.statement IS NOT NULL
                 THEN 'Contribution: ' + t_node.statement ELSE t_node.name END AS obj,
            coalesce(rel.confidence, 1.0) AS confidence,
            coalesce(rel.mention_count, 1) AS mention_count
        """
        
        with self.driver.session() as session:
            records = session.run(cypher, seeds=entity_names, resolved=resolved_seeds).data()

        processed_triples = []
        for r in records:
            conf = float(r["confidence"])
            mentions = int(r["mention_count"])
            predicate = r["predicate"]
            
            # Layer 3 Scoring Optimization: Confidence * Logarithmic Mentions * High-Signal Predicate Weight
            pred_weight = get_predicate_weight(predicate)
            score = conf * math.log(mentions + 1) * pred_weight
            
            processed_triples.append(
                GraphTriple(
                    subject=r["subject"],
                    predicate=predicate,
                    obj=r["obj"],
                    confidence=conf,
                    mention_count=mentions,
                    retrieval_score=score
                )
            )

        # Rank all compiled multi-hop paths based on their structural scores
        processed_triples.sort(key=lambda x: x.retrieval_score, reverse=True)
        return processed_triples[:limit]
    
    def get_abstracts_for_entities(self, entity_names: list[str]) -> list[str]:
        """Fetches raw text/abstracts for nodes involved in the multi-hop paths."""
        if not entity_names:
            return []
            
        cypher = """
        MATCH (n:Entity)
        WHERE n.name IN $names AND n.text IS NOT NULL
        RETURN n.name AS name, n.text AS text
        """
        
        try:
            with self.driver.session() as session:
                records = session.run(cypher, names=entity_names).data()
            return [f"[{r['name']} Abstract]: {r['text']}" for r in records]
        except Exception as exc:
            logger.warning("Failed to fetch paper abstracts: %s", exc)
            return []

    def fulltext_entity_search(self, query: str, limit: int = 10) -> list[str]:
        cypher = """
        CALL db.index.fulltext.queryNodes('entity_fulltext', $query)
        YIELD node, score
        RETURN node.name AS name
        ORDER BY score DESC
        LIMIT $limit
        """
        try:
            with self.driver.session() as s:
                return [r["name"] for r in s.run(cypher, query=query, limit=limit).data()]
        except Exception as exc:
            logger.warning("Fulltext search failed: %s", exc)
            return []

    def vector_search(self, query: str, k: int = 5) -> list[VectorResult]:
        """Queries the native Neo4j chunk vector index for passage-level matches."""
        q_emb = _encode([query])[0].tolist()
        cypher = """
        CALL db.index.vector.queryNodes('chunk_embedding', $k, $embedding)
        YIELD node, score
        OPTIONAL MATCH (node)-[:FROM_DOC]->(doc:Entity)
        RETURN node.text AS text, score, coalesce(doc.name, node.doc_id) AS doc_id
        """
        try:
            with self.driver.session() as s:
                records = s.run(cypher, k=k, embedding=q_emb).data()
            return [
                VectorResult(text=r["text"], score=r["score"], doc_id=r["doc_id"])
                for r in records if r.get("text")
            ]
        except Exception as exc:
            logger.warning("Neo4j chunk vector search failed (is the index built?): %s", exc)
            return []


# ── Retriever orchestrator ────────────────────────────────────────────────────

class Retriever:
    def __init__(self, driver: Driver):
        self.driver = driver
        self.graph = GraphRetriever(driver)

    def retrieve(self, query: str, center: str | None = None) -> RetrievalContext:
        """Retrieve context for *query*.

        Order of preference for the starting node(s):
          1. `center` (a node the user picked in the "Did you mean?" list).
          2. Exact match: arXiv id or full title/name, on the query itself or on
             an entity extracted from it. Vector search is not used for seeding.
          3. Otherwise loose matching (substring + name-embedding index), ranked
             by `rank_seeds`. If several papers score about the same, return a
             disambiguation request instead of guessing.
        The top `SEED_TOP_N` ranked seeds are traversed.
        """
        entity_names: list[str] = []
        ranked: list[SeedCandidate] = []
        exact_hit = False

        if center:
            ranked = self.graph.find_exact(center)
            exact_hit = bool(ranked)
            entity_names = [center]
        else:
            ranked = self.graph.find_exact(query)
            exact_hit = bool(ranked)

        route = "cypher" if exact_hit else route_query(query)

        if not exact_hit:
            # Gemini entity extraction, with fulltext as a fallback.
            entity_names = self.graph.extract_entities_from_query(query)
            if not entity_names and route in ("cypher", "hybrid"):
                entity_names = self.graph.fulltext_entity_search(query)

            # Look the entities up in the graph whatever the route. The router
            # only sees the wording ("how does X work?" reads as conceptual),
            # not whether X is in the graph; if it is, its relations are the
            # best context we have, so a "vector" route is upgraded to hybrid.
            if entity_names:
                ranked = self.graph.find_exact(query, entity_names)
                exact_hit = bool(ranked)
                if not exact_hit:
                    ranked = self.graph.find_fuzzy(entity_names)
                if ranked and route == "vector":
                    logger.info("Query names graph entities %s; upgrading route vector -> hybrid", entity_names)
                    route = "hybrid"

        ranked = self.graph.rank_seeds(ranked)

        # Ambiguity check: only for lookup-style queries (at most one extracted
        # entity) matched loosely, so multi-concept questions are not interrupted.
        if not exact_hit and not center and len(entity_names) <= 1:
            papers = [c for c in ranked if c.is_paper][: cfg.DISAMBIGUATION_MAX]
            if len(papers) >= 2 and papers[0].score - papers[1].score < cfg.DISAMBIGUATION_MARGIN:
                logger.info("Ambiguous query %r: %d close candidates", query, len(papers))
                return RetrievalContext(
                    graph_triples=[], vector_results=[], entity_names=entity_names,
                    route=route, needs_disambiguation=True,
                    candidates=tuple(c.as_dict() for c in papers),
                )

        seeds = ranked[: max(1, cfg.SEED_TOP_N)] if ranked else []
        start_nodes = [n for c in seeds for n in c.start_nodes]

        graph_triples: list[GraphTriple] = []
        if route in ("cypher", "hybrid"):
            if start_nodes:
                graph_triples = self.graph.multi_hop_traverse(
                    entity_names, seed_nodes=start_nodes
                )
            elif entity_names:
                graph_triples = self.graph.multi_hop_traverse(entity_names)

        # Cypher fallback: with an empty graph result, use vector search too.
        if route == "cypher" and len(graph_triples) == 0:
            logger.info("Cypher returned 0 triples, falling back to hybrid vector search")
            route = "hybrid"

        # Exact matches decide where the graph traversal starts; they don't
        # replace passages. Hybrid/vector routes always add passage search
        # ("how does X work?" is answered by the paper's text, not its triples).
        # A pure exact-title query (route "cypher") only falls back to
        # passages when the graph returned nothing.
        vector_results: list[VectorResult] = []
        if route in ("vector", "hybrid"):
            vector_results = self.graph.vector_search(query, k=cfg.VECTOR_TOP_K)

        paper_abstracts = []
        if graph_triples:
            unique_nodes = {t.subject for t in graph_triples}.union({t.obj for t in graph_triples})
            paper_abstracts = self.graph.get_abstracts_for_entities(list(unique_nodes))

        logger.info(
            "Retrieval [%s]%s: seeds=%s, %d triples, %d abstracts, %d vectors",
            route, " exact" if exact_hit else "", [c.key for c in seeds],
            len(graph_triples), len(paper_abstracts), len(vector_results),
        )

        return RetrievalContext(
            graph_triples=graph_triples,
            vector_results=vector_results,
            entity_names=[c.key for c in seeds] or entity_names,
            paper_abstracts=tuple(paper_abstracts),
            route=route,
            seeds=tuple(c.as_dict() for c in seeds),
        )

    def index_document(self, doc: dict, extra_chunk_text: str = ""):
        """Chunk the document, embed each passage, and store :Chunk nodes linked
        to the source :Entity for passage-level semantic retrieval.

        The parent entity keeps its raw `text` (used by summaries and abstract
        fetching), but the retrieval vectors now live on :Chunk nodes — the
        entity's own vector space is reserved for name-based resolution.
        Re-ingesting a document replaces its chunks idempotently.

        Cache invalidation: the cached Gemini `summary` is removed on every
        re-ingest. The summary is derived from the node's text + connected
        relations, both of which can change when a document is re-ingested with
        new content; dropping it forces /api/paper/summary to lazily regenerate
        on next request instead of serving a stale summary forever.
        """
        doc_id = doc.get("title") or doc.get("id", "")
        if not doc_id:
            logger.warning("Cannot index document without a title or ID.")
            return
        abstract_or_text = doc.get("abstract") or doc.get("text", "")
        full_text = f"{doc.get('title', '')}. {abstract_or_text}".strip()
        pub_date = doc.get("published_date") or "Unknown"

        # Persist raw text + publish date on the parent entity (no vector here).
        meta_cypher = """
        MATCH (e:Entity {name: $name})
        SET e.text = $text,
            e.published_date = CASE WHEN $pub_date <> 'Unknown' THEN $pub_date ELSE COALESCE(e.published_date, 'Unknown') END
        REMOVE e.summary
        RETURN count(e) AS matched_count
        """
        with self.driver.session() as s:
            record = s.run(
                meta_cypher, name=doc_id, text=full_text, pub_date=pub_date
            ).single()
            matched = record["matched_count"] if record else 0

        if matched == 0:
            logger.warning("No Neo4j entity found with name '%s' to attach chunks.", doc_id)
            return

        # Build passage chunks and their embeddings. `extra_chunk_text` (the
        # paper body from full-text enrichment) is chunked too, but is NOT
        # stored as the entity's `text`, which stays short because it is fed
        # into answer prompts and summaries.
        chunk_source = f"{full_text}\n\n{extra_chunk_text}".strip() if extra_chunk_text else full_text
        chunks = _chunk_text(chunk_source)
        if not chunks:
            logger.warning("Document '%s' produced no chunks to index.", doc_id)
            return

        # Encode in batches to bound memory on small instances.
        try:
            embeddings = []
            for i in range(0, len(chunks), 32):
                embeddings.extend(_encode(chunks[i:i + 32]))
        except Exception as exc:
            logger.warning("Chunk embedding failed for '%s': %s", doc_id, exc)
            return

        chunk_rows = [
            {
                "id": f"{doc_id}::chunk::{i}",
                "text": chunk,
                "seq": i,
                "embedding": embeddings[i].tolist(),
            }
            for i, chunk in enumerate(chunks)
        ]

        # Replace any prior chunks for this doc, then recreate — keeps re-ingest idempotent.
        # Delete and create in separate statements. Combined as
        # "OPTIONAL MATCH old ... DETACH DELETE old WITH e UNWIND ...", the
        # query keeps one row per OLD chunk, so every new chunk was created
        # once per old chunk and re-ingesting hit the Chunk.id constraint.
        delete_cypher = """
        MATCH (c:Chunk)
        WHERE c.doc_id = $name OR (c)-[:FROM_DOC]->(:Entity {name: $name})
        DETACH DELETE c
        """
        write_cypher = """
        MATCH (e:Entity {name: $name})
        UNWIND $chunks AS chunk
        CREATE (c:Chunk {
            id: chunk.id,
            text: chunk.text,
            seq: chunk.seq,
            doc_id: $name,
            embedding: chunk.embedding
        })
        MERGE (c)-[:FROM_DOC]->(e)
        RETURN count(c) AS created
        """
        with self.driver.session() as s:
            s.run(delete_cypher, name=doc_id).consume()
            result = s.run(write_cypher, name=doc_id, chunks=chunk_rows).single()
            created = result["created"] if result else 0
        logger.info("Indexed %d chunk(s) for node: %s", created, doc_id)