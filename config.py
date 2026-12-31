"""
config.py — central config loaded from environment variables.
All modules import from here; nothing reads os.environ directly.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # Gemini
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    LLM_MODEL: str = "gemini-2.5-flash"                 # free-tier friendly
    # Retries for transient Gemini errors (429 / 503 "high demand"). Backoff
    # doubles each time: 2s, 4s, 8s, 16s with the defaults.
    GEMINI_MAX_RETRIES: int = int(os.getenv("GEMINI_MAX_RETRIES", "4"))
    GEMINI_RETRY_BASE_SECONDS: float = float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "2"))

    # Semantic Scholar. Optional API key raises the shared rate limit.
    SEMANTIC_SCHOLAR_API_KEY: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
    # OpenAlex (free, no key): citation-ranked fallback when Semantic Scholar
    # rate-limits. An email puts requests in OpenAlex's faster "polite pool".
    OPENALEX_EMAIL: str = os.getenv("OPENALEX_EMAIL", "")
    SEMANTIC_SCHOLAR_MAX_RETRIES: int = int(os.getenv("SEMANTIC_SCHOLAR_MAX_RETRIES", "3"))

    # Neo4j
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")
    # Aura API key (console → Account → API keys). Optional: lets the backend
    # resume an Aura Free instance that paused itself after inactivity.
    AURA_CLIENT_ID: str = os.getenv("AURA_CLIENT_ID", "")
    AURA_CLIENT_SECRET: str = os.getenv("AURA_CLIENT_SECRET", "")
    # Defaults to the id in NEO4J_URI (neo4j+s://<id>.databases.neo4j.io).
    AURA_INSTANCE_ID: str = os.getenv("AURA_INSTANCE_ID", "")

    # MongoDB Atlas: permanent chat message log. Leave MONGODB_URI empty to
    # disable logging; the app then works exactly as before.
    MONGODB_URI: str = os.getenv("MONGODB_URI", "")
    # Only used when the URI itself carries no credentials.
    MONGODB_USERNAME: str = os.getenv("MONGODB_USERNAME", "")
    MONGODB_PASSWORD: str = os.getenv("MONGODB_PASSWORD", "")
    MONGODB_DB: str = os.getenv("MONGODB_DB", "research_agent")
    MONGODB_MESSAGES_COLLECTION: str = os.getenv("MONGODB_MESSAGES_COLLECTION", "messages")

    # Ingestion
    RESEARCH_TOPICS: list[str] = [
        t.strip()
        for t in os.getenv(
            "RESEARCH_TOPICS",
            "large language models,retrieval augmented generation,knowledge graphs",
        ).split(",")
    ]
    FETCH_INTERVAL_HOURS: int = int(os.getenv("FETCH_INTERVAL_HOURS", "24"))
    MAX_PAPERS_PER_TOPIC: int = int(os.getenv("MAX_PAPERS_PER_TOPIC", "20"))

    # Triple extraction backend: "llm" | "rebel" | "gliner"
    TRIPLE_EXTRACTION_METHOD: str = os.getenv("TRIPLE_EXTRACTION_METHOD", "llm")

    # Author handling. Authors are provenance metadata, not research content:
    # as embedded :Author entities they flood the graph + vector index and
    # crowd out concepts/models/results. When False (default) authors are stored
    # as a plain `authors` list property on the Paper node — no :Author nodes,
    # no name embeddings, no AUTHORED edges. Set EXTRACT_AUTHORS=true to restore
    # the full author/citation subgraph (still without name embeddings).
    EXTRACT_AUTHORS: bool = os.getenv("EXTRACT_AUTHORS", "false").lower() == "true"

    # Full-text enrichment: after the abstract is ingested, download the PDF
    # (arXiv or open-access) and extract concepts from the body in a background
    # task. Each window is one Gemini call, so MAX_WINDOWS bounds the cost.
    FULLTEXT_ENABLED: bool = os.getenv("FULLTEXT_ENABLED", "true").lower() == "true"
    FULLTEXT_MAX_WINDOWS: int = int(os.getenv("FULLTEXT_MAX_WINDOWS", "4"))
    FULLTEXT_WINDOW_CHARS: int = int(os.getenv("FULLTEXT_WINDOW_CHARS", "12000"))
    FULLTEXT_MAX_CHARS: int = int(os.getenv("FULLTEXT_MAX_CHARS", "120000"))

    # Similarity threshold for entity resolution fuzzy merge
    ENTITY_MERGE_THRESHOLD: float = float(os.getenv("ENTITY_MERGE_THRESHOLD", "0.92"))

    # RAG retrieval
    GRAPH_HOP_LIMIT: int = int(os.getenv("GRAPH_HOP_LIMIT", "2"))
    VECTOR_TOP_K: int = int(os.getenv("VECTOR_TOP_K", "5"))
    GRAPH_TRIPLE_LIMIT: int = int(os.getenv("GRAPH_TRIPLE_LIMIT", "40"))

    # Seed entity resolution (query-time). When a query term like "LLM" doesn't
    # substring-match a node, resolve it against the entity_name_embedding vector
    # index so it still reaches "Large Language Model". This threshold is
    # intentionally LOOSER than ENTITY_MERGE_THRESHOLD (which governs destructive
    # ingest-time node merging): retrieval favours recall, so near-synonyms are
    # acceptable seeds, whereas merging two nodes must be near-certain.
    SEED_RESOLUTION_THRESHOLD: float = float(os.getenv("SEED_RESOLUTION_THRESHOLD", "0.55"))
    SEED_RESOLUTION_TOP_K: int = int(os.getenv("SEED_RESOLUTION_TOP_K", "3"))

    # Seed ranking (retrieval). Each candidate starting node is scored as
    #   exact*W_EXACT + origin*W_ORIGIN + citations*W_CITATIONS
    #   + mentions*W_MENTIONS + earliness*W_EARLIEST
    # where the last three are normalised to 0..1 across the candidates.
    SEED_TOP_N: int = int(os.getenv("SEED_TOP_N", "2"))
    SEED_W_EXACT: float = float(os.getenv("SEED_W_EXACT", "5.0"))
    SEED_W_ORIGIN: float = float(os.getenv("SEED_W_ORIGIN", "3.0"))
    SEED_W_CITATIONS: float = float(os.getenv("SEED_W_CITATIONS", "2.0"))
    SEED_W_MENTIONS: float = float(os.getenv("SEED_W_MENTIONS", "1.0"))
    SEED_W_EARLIEST: float = float(os.getenv("SEED_W_EARLIEST", "0.5"))

    # Disambiguation: ask "Did you mean...?" when the two best papers score
    # within this margin of each other.
    DISAMBIGUATION_MARGIN: float = float(os.getenv("DISAMBIGUATION_MARGIN", "0.75"))
    DISAMBIGUATION_MAX: int = int(os.getenv("DISAMBIGUATION_MAX", "5"))


cfg = Config()

if not cfg.GEMINI_API_KEY:
    import logging as _logging

    _logging.getLogger(__name__).warning(
        "GEMINI_API_KEY is not set. LLM-backed features (routing, extraction, "
        "synthesis, summaries) will fail until it is configured in the environment "
        "or .env file."
    )

# High-signal semantic predicates & weighting for Layer 3 Graph Traversal
HIGH_SIGNAL_PREDICATES = {
    "replaces_component_with": 1.0,
    "introduces_training_objective": 0.95,
    # Reified contribution edges — the paper's actual content. Weighted high so
    # contribution paths dominate traversal over vague related_to co-occurrence.
    "makes_claim": 0.95,
    "addresses": 0.90,
    "via": 0.90,
    "ameliorates_limitation_of": 0.90,
    "benchmarked_superior_to": 0.85,
    "proposes": 0.80,
    "uses_dataset": 0.60,
    "achieves_score_on": 0.60,
    "related_to": 0.30,
}


def get_predicate_weight(predicate: str) -> float:
    """Return the traversal weight for a given semantic predicate."""
    return HIGH_SIGNAL_PREDICATES.get(predicate, 0.40)