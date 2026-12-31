"""
ingestion/fetchers.py
Pulls research papers from arXiv, Semantic Scholar, and RSS feeds.

Fetch strategy:
  1. Curated list     — known seminal paper IDs for popular topics
  2. Semantic Scholar — citation-sorted search for any topic (foundational first)
  3. arXiv relevance  — fallback
  4. RSS              — for live feeds
"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
import time
import arxiv
import feedparser
import httpx

from config import cfg

logger = logging.getLogger(__name__)


_S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"


def _s2_search(params: dict) -> dict:
    """GET the Semantic Scholar search API, retrying 429 and 5xx with backoff.

    Honours a numeric Retry-After header when present; otherwise waits
    2s, 4s, 8s... Sends SEMANTIC_SCHOLAR_API_KEY when configured (the keyless
    pool is shared and rate-limits often). Raises on final failure.
    """
    headers = {"x-api-key": cfg.SEMANTIC_SCHOLAR_API_KEY} if cfg.SEMANTIC_SCHOLAR_API_KEY else {}
    retries = max(0, cfg.SEMANTIC_SCHOLAR_MAX_RETRIES)
    delay = 2.0
    with httpx.Client(timeout=15) as client:
        for attempt in range(retries + 1):
            r = client.get(_S2_SEARCH_URL, params=params, headers=headers)
            transient = r.status_code == 429 or r.status_code >= 500
            if not transient or attempt >= retries:
                r.raise_for_status()
                return r.json()
            retry_after = r.headers.get("Retry-After", "")
            wait = float(retry_after) if retry_after.isdigit() else delay
            wait = min(wait, 30.0)
            logger.warning(
                "Semantic Scholar %d (attempt %d/%d), retrying in %.0fs",
                r.status_code, attempt + 1, retries + 1, wait,
            )
            time.sleep(wait)
            delay *= 2
    return {}


# ── Shared document schema ────────────────────────────────────────────────────

def _doc(
    doc_id: str,
    title: str,
    abstract: str,
    authors: list[str],
    source: str,
    url: str = "",
    published_date: str = "",
    citations: int | None = None,
    venue: str = "",
    year: str = "",
    references: list[str] | None = None,
    arxiv_id: str = "",
    pdf_url: str = "",
) -> dict:
    return {
        "id": doc_id,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "source": source,
        "url": url,
        "published_date": published_date,
        "citations": citations,
        "venue": venue,
        "year": year,
        "references": references or [],
        "arxiv_id": arxiv_id,
        "pdf_url": pdf_url,
    }


# ── Curated foundational papers by topic (arXiv IDs) ─────────────────────────

FOUNDATIONAL_PAPERS: dict[str, list[str]] = {
    "rag": [
        "2005.11401",   # Original RAG — Lewis et al. 2020
        "2312.10997",   # RAG Survey 2023
        "2301.12652",   # REPLUG
        "2208.09257",   # Atlas
        "2302.00083",   # Self-RAG
        "2305.14283",   # FLARE
    ],
    "llm": [
        "2303.08774",   # GPT-4 technical report
        "2302.13971",   # LLaMA
        "2307.09288",   # LLaMA 2
        "1706.03762",   # Attention is All You Need
        "1810.04805",   # BERT
        "2005.14165",   # GPT-3
    ],
    "transformer": [
        "1706.03762",   # Attention is All You Need
        "1810.04805",   # BERT
        "2005.14165",   # GPT-3
        "2010.11929",   # Vision Transformer (ViT)
        "1910.10683",   # T5
    ],
    "knowledge graph": [
        "2306.08302",   # KG + LLM survey
        "2304.11116",   # Think on Graphs
        "2305.04757",   # GraphRAG
        "2308.06374",   # KnowledGPT
    ],
    "diffusion": [
        "2006.11239",   # DDPM — Ho et al.
        "2010.02502",   # Score-based generative models
        "2112.10752",   # Latent Diffusion / Stable Diffusion
        "2204.05862",   # DALL-E 2
    ],
    "reinforcement learning": [
        "1509.02971",   # DDPG
        "1707.06347",   # PPO
        "1312.5602",    # DQN — Mnih et al.
        "2005.12729",   # Decision Transformer
    ],
    "mixture of experts": [
        "2101.03961",   # Switch Transformer
        "2112.06905",   # GLaM
        "2401.04088",   # Mixtral
    ],
    "cnn": [
        "1409.1556",    # VGG
        "1512.03385",   # ResNet
        "1608.06993",   # DenseNet
        "1409.4842",    # GoogLeNet / Inception
    ],
    "rnn": [
        "1409.3215",    # Seq2Seq — Sutskever et al.
        "1508.04025",   # Attention + RNN — Bahdanau
        "1506.02078",   # LSTM language model
    ],
    "agent": [
        "2210.03629",   # ReAct
        "2303.11366",   # Reflexion
        "2308.11432",   # AutoGen
        "2304.03442",   # Generative Agents
    ],
    "fine tuning": [
        "2106.09685",   # LoRA
        "2110.07602",   # Prefix Tuning
        "2104.08691",   # Prompt Tuning
        "2312.12148",   # QLoRA
    ],
    "multimodal": [
        "2204.05862",   # DALL-E 2
        "2304.08485",   # LLaVA
        "2301.13688",   # BLIP-2
        "2309.17421",   # LLaVA 1.5
    ],
}


# ── Fetch by exact arXiv IDs ──────────────────────────────────────────────────

# ── OpenAlex (citation-ranked, no API key) ────────────────────────────────────

_OPENALEX_URL = "https://api.openalex.org/works"
_OPENALEX_ARXIV_RE = re.compile(r"arxiv[./:](?:abs/)?(\d{4}\.\d{4,5})", re.IGNORECASE)


def _openalex_abstract(inverted: dict | None) -> str:
    """OpenAlex stores abstracts as {word: [positions]}; rebuild the text."""
    if not inverted:
        return ""
    words = sorted((pos, w) for w, positions in inverted.items() for pos in positions)
    return " ".join(w for _, w in words)


def _openalex_doc(work: dict) -> dict:
    ids = work.get("ids") or {}
    arxiv_id = ""
    for val in (ids.get("arxiv", ""), ids.get("doi", ""), work.get("doi", "")):
        m = _OPENALEX_ARXIV_RE.search(val or "")
        if m:
            arxiv_id = m.group(1)
            break
    oa = work.get("best_oa_location") or {}
    return _doc(
        doc_id=work.get("id", ""),
        title=work.get("display_name") or work.get("title") or "",
        abstract=_openalex_abstract(work.get("abstract_inverted_index")),
        authors=[
            (a.get("author") or {}).get("display_name", "")
            for a in (work.get("authorships") or [])
            if (a.get("author") or {}).get("display_name")
        ],
        source="openalex",
        url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else (work.get("doi") or work.get("id", "")),
        published_date=work.get("publication_date") or str(work.get("publication_year") or ""),
        citations=work.get("cited_by_count") or 0,
        venue=((work.get("primary_location") or {}).get("source") or {}).get("display_name", "") or "",
        year=str(work.get("publication_year") or ""),
        arxiv_id=arxiv_id,
        pdf_url=oa.get("pdf_url") or "",
    )


def fetch_openalex(query: str, max_results: int = 5, title_only: bool = True) -> list[dict]:
    """Most-cited works whose TITLE matches *query* (or full-text match when
    title_only=False). Title search keeps "lora" from returning LLaMA just
    because LLaMA's text mentions LoRA. Returns [] on any failure."""
    params = {
        "sort": "cited_by_count:desc",
        "per_page": max(10, max_results),
        "select": "id,display_name,title,doi,ids,publication_year,publication_date,cited_by_count,"
                  "authorships,abstract_inverted_index,best_oa_location,primary_location",
    }
    if title_only:
        params["filter"] = f"title.search:{query}"
    else:
        params["search"] = query
    if cfg.OPENALEX_EMAIL:
        params["mailto"] = cfg.OPENALEX_EMAIL
    try:
        with httpx.Client(timeout=20) as client:
            r = client.get(_OPENALEX_URL, params=params)
            r.raise_for_status()
            works = r.json().get("results", [])
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenAlex search failed for '%s': %s", query, exc)
        return []
    docs = [_openalex_doc(w) for w in works]
    # Need an abstract for extraction; keep order (already citation-sorted).
    return [d for d in docs if d["title"] and d["abstract"]][: max(10, max_results)]


def fetch_by_arxiv_ids(paper_ids: list[str]) -> list[dict]:
    """Fetch specific papers by their arXiv IDs with built-in rate-limit handling."""
    logger.info("Fetching %d curated papers by arXiv ID", len(paper_ids))
    
    client = arxiv.Client(page_size=min(len(paper_ids), 10), delay_seconds=4)
    search = arxiv.Search(id_list=paper_ids)
    results: list[dict] = []
    
    for attempt in range(3):
        try:
            results = []
            for r in client.results(search):
                results.append(_doc(
                    doc_id=r.entry_id,
                    title=r.title,
                    abstract=r.summary,
                    authors=[a.name for a in r.authors],
                    source="arxiv_curated",
                    url=r.entry_id,
                    published_date=r.published.isoformat() if r.published else "",
                ))
            break
        except arxiv.HTTPError as e:
            if e.status == 429:
                wait = 12 * (attempt + 1)
                logger.warning("arXiv ID fetch hit 429 — backing off for %ds", wait)
                time.sleep(wait)
            else:
                raise
                
    return results

def _normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _title_similarity(query: str, title: str) -> float:
    query_tokens = set(_normalize_text(query).split())
    title_tokens = set(_normalize_text(title).split())
    if not query_tokens or not title_tokens:
        return 0.0
    overlap = len(query_tokens & title_tokens)
    union = len(query_tokens | title_tokens)
    return overlap / union if union else 0.0


def _title_match(query: str, title: str) -> tuple[bool, bool, float]:
    """Return (accepted, exact, score) for a candidate title.

    Comparison ignores case and punctuation. A candidate is accepted when it is
    the same title, or a close one: word overlap (Jaccard) >= 0.8, or every
    query word appears in the title and they share at least half their words
    (covers a slightly shortened title). Loose overlaps are rejected so a
    near-miss is never ingested in place of the paper asked for.
    """
    q, t = _normalize_text(query), _normalize_text(title)
    if not q or not t:
        return False, False, 0.0
    if q == t:
        return True, True, 1.0
    score = _title_similarity(query, title)
    q_tokens, t_tokens = set(q.split()), set(t.split())
    covered = len(q_tokens) >= 3 and q_tokens <= t_tokens and score >= 0.5
    return (score >= 0.8 or covered), False, score


def _pick_title_matches(query: str, docs: list[dict], max_results: int) -> list[dict]:
    """Keep accepted matches only. If any candidate is the exact title, return
    only exact ones (so "Attention Is All You Need" doesn't also ingest
    "Attention Is All You Need In Speech Separation"). Otherwise order by match
    score, then citations."""
    scored = []
    for d in docs:
        ok, exact, score = _title_match(query, d.get("title", ""))
        if ok:
            scored.append((exact, score, d.get("citations") or 0, d))
    if any(exact for exact, *_ in scored):
        scored = [x for x in scored if x[0]]
    scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
    return [x[3] for x in scored[:max_results]]


def _looks_like_paper_title(query: str) -> bool:
    text = (query or "").strip()
    if len(text.split()) < 2:
        return False
    # Three or more words: always worth an exact-title lookup. Capitalisation
    # is not a signal ("attention is all you need" is a title too); the
    # lookup itself only accepts close matches.
    if len(text.split()) >= 3:
        return True
    if any(ch in text for ch in ['"', '(', ')', ':', '-']):
        return True
    if re.search(r"[A-Z]", text):
        return True
    lower = text.lower()
    return any(token in lower for token in ["paper", "article", "study", "survey", "report", "model", "method", "approach", "benchmark", "system"])


def fetch_by_title(title: str, max_results: int = 5) -> list[dict]:
    """Try to resolve a paper title directly, preferring exact or near-exact matches."""
    query = (title or "").strip()
    if not query:
        return []

    logger.info("Trying title-based lookup for '%s'", query)

    results: list[dict] = []

    # Semantic Scholar title search
    params = {
        "query": f'"{query}"',
        "limit": max(10, max_results),
        "fields": "title,abstract,authors,year,publicationDate,citationCount,externalIds,venue,openAccessPdf,references.title",
    }
    try:
        data = _s2_search(params)
    except Exception as exc:
        logger.warning("Semantic Scholar title lookup failed: %s", exc)
        data = {}

    for paper in data.get("data", []):
        paper_title = paper.get("title", "")
        results.append(_doc(
            doc_id=paper.get("paperId", ""),
            title=paper_title,
            abstract=paper.get("abstract", ""),
            authors=[a["name"] for a in paper.get("authors", [])],
            source="semantic_scholar_title",
            url=f"https://semanticscholar.org/paper/{paper.get('paperId', '')}",
            # Prefer publicationDate (YYYY-MM-DD), fallback to year
            published_date=paper.get("publicationDate") or str(paper.get("year", "")),
            citations=paper.get("citationCount", 0),
            venue=paper.get("venue", "") or "",
            year=str(paper.get("year", "") or ""),
            references=[
                ref.get("title", "") for ref in (paper.get("references") or [])
                if ref.get("title")
            ],
            arxiv_id=(paper.get("externalIds") or {}).get("ArXiv", "") or "",
            pdf_url=(paper.get("openAccessPdf") or {}).get("url", "") or "",
        ))

    results = _pick_title_matches(query, results, max_results)
    if results:
        return results

    # OpenAlex title search (has citation counts, unlike arXiv).
    results = _pick_title_matches(query, fetch_openalex(query, max_results), max_results)
    if results:
        return results

    # Fallback: arXiv title search
    try:
        client = arxiv.Client(delay_seconds=2)
        search = arxiv.Search(query=f'ti:"{query}"', max_results=max_results)
        arxiv_results = []
        for r in client.results(search):
            arxiv_results.append(_doc(
                doc_id=r.entry_id,
                title=r.title,
                abstract=r.summary,
                authors=[a.name for a in r.authors],
                source="arxiv_title",
                url=r.entry_id,
                published_date=r.published.isoformat() if r.published else "",
            ))
        arxiv_results = _pick_title_matches(query, arxiv_results, max_results)
        if arxiv_results:
            return arxiv_results
    except Exception as exc:
        logger.warning("arXiv title lookup failed: %s", exc)

    return []


# ── Fetch by citation count via Semantic Scholar ──────────────────────────────

def fetch_by_citations(topic: str, max_results: int = 10) -> list[dict]:
    """
    Fetch most-cited papers on any topic using Semantic Scholar API.
    No API key needed. Returns foundational papers first.
    """
    logger.info("Fetching top cited papers for '%s' via Semantic Scholar", topic)
    params = {
        "query": topic,
        "limit": max_results,
        "fields": "title,abstract,authors,year,publicationDate,citationCount,externalIds,venue,openAccessPdf,references.title",
    }
    try:
        data = _s2_search(params)
    except Exception as exc:
        # No arXiv fallback here: fetch_foundational decides whether a keyword
        # search is acceptable for this query.
        logger.warning("Semantic Scholar topic search failed: %s", exc)
        return []

    results = []
    for paper in data.get("data", []):
        if not paper.get("abstract"):
            continue
        results.append(_doc(
            doc_id=paper.get("paperId", ""),
            title=paper["title"],
            abstract=paper["abstract"],
            authors=[a["name"] for a in paper.get("authors", [])],
            source="semantic_scholar",
            url=f"https://semanticscholar.org/paper/{paper.get('paperId', '')}",
            published_date=paper.get("publicationDate") or str(paper.get("year", "")),
            citations=paper.get("citationCount", 0),
            venue=paper.get("venue", "") or "",
            year=str(paper.get("year", "") or ""),
            references=[
                ref.get("title", "") for ref in (paper.get("references") or [])
                if ref.get("title")
            ],
            arxiv_id=(paper.get("externalIds") or {}).get("ArXiv", "") or "",
            pdf_url=(paper.get("openAccessPdf") or {}).get("url", "") or "",
        ))

    results.sort(key=lambda x: x.get("citations") or 0, reverse=True)
    logger.info(
        "Semantic Scholar: %d papers for '%s', top citations: %s",
        len(results), topic,
        results[0]["citations"] if results else 0,
    )
    return results


# ── Fetch by search query (Fallback) ─────────────────────────────────────────

def fetch_arxiv(query: str, max_results: int = 5) -> list[dict]:
    """Fetch papers based on a text search query with built-in rate-limit handling."""
    logger.info("Fetching top %d papers for query: '%s'", max_results, query)
    
    client = arxiv.Client(delay_seconds=4)
    search = arxiv.Search(query=query, max_results=max_results)
    results: list[dict] = []
    
    for attempt in range(3):
        try:
            results = []
            for r in client.results(search):
                results.append(_doc(
                    doc_id=r.entry_id,
                    title=r.title,
                    abstract=r.summary,
                    authors=[a.name for a in r.authors],
                    source="arxiv_search",
                    url=r.entry_id,
                    published_date=r.published.isoformat() if r.published else "",
                ))
            break
        except arxiv.HTTPError as e:
            if e.status == 429:
                wait = 12 * (attempt + 1)
                logger.warning("arXiv search hit 429 — backing off for %ds (attempt %d/3)", wait, attempt + 1)
                time.sleep(wait)
            else:
                raise
                
    return results

# ── RSS / Web feeds ───────────────────────────────────────────────────────────

DEFAULT_RSS_FEEDS = [
    "https://rss.arxiv.org/rss/cs.AI",
    "https://rss.arxiv.org/rss/cs.LG",
    "https://rss.arxiv.org/rss/cs.CL",
]


def fetch_rss(feed_urls: list[str] | None = None, max_per_feed: int = 10) -> list[dict]:
    """Fetch entries from RSS feeds."""
    feed_urls = feed_urls or DEFAULT_RSS_FEEDS
    results = []
    for url in feed_urls:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:max_per_feed]:
                doc_id = hashlib.sha256(
                    entry.get("link", entry.title).encode()
                ).hexdigest()[:32]

                pub_date = entry.get("published", "")
                if entry.get("published_parsed"):
                    pub_date = time.strftime("%Y-%m-%dT%H:%M:%SZ", entry.published_parsed)

                results.append(_doc(
                    doc_id=doc_id,
                    title=entry.get("title", ""),
                    abstract=entry.get("summary", ""),
                    authors=[],
                    source="rss",
                    url=entry.get("link", ""),
                    published_date=pub_date,
                ))
        except Exception as exc:
            logger.warning("RSS fetch failed for %s: %s", url, exc)
    logger.info("RSS fetched %d entries", len(results))
    return results


# ── Main entry point ──────────────────────────────────────────────────────────
_cache: dict[str, list[dict]] = {}

TOPIC_ALIASES = {
    "retrieval augmented generation": "rag",
    "retrieval-augmented generation": "rag",
    "large language model": "llm",
    "large language models": "llm",
    "transformers": "transformer",
    "knowledge graph": "knowledge graph",
    "graph rag": "knowledge graph",
    "mixture of experts": "mixture of experts",
    "reinforcement learning": "reinforcement learning",
    "convolutional neural network": "cnn",
    "recurrent neural network": "rnn",
    "fine tuning": "fine tuning",
    "multimodal": "multimodal",
}


def _is_exact_paper_query(query: str) -> bool:
    """
    Returns True ONLY if the query is an explicit exact paper identifier:
    - Wrapped in quotation marks (e.g., "Attention Is All You Need")
    - A direct arXiv ID (e.g., 1706.03762)
    """
    text = (query or "").strip()
    if text.startswith('"') and text.endswith('"'):
        return True
    if re.match(r'^\d{4}\.\d{4,5}(v\d+)?$', text):
        return True
    return False


def fetch_foundational(topic: str, max_results: int = 10) -> list[dict]:
    """Resolve an ingest query to papers.

    Order: arXiv ID -> exact/close title -> curated list for known concepts ->
    Semantic Scholar topic search (citation-ranked) -> arXiv keyword search.
    The last step is skipped for title-like queries: an arXiv keyword hit for
    a title that didn't match is usually an unrelated paper, so returning
    nothing is better than ingesting it. Only reliable results are cached.
    """
    cache_key = f"{(topic or '').strip().lower()}:{max_results}"
    if cache_key in _cache:
        logger.info("Cache hit for '%s'", topic)
        return _cache[cache_key]

    original_topic = (topic or "").strip()
    topic_clean = original_topic.lower().strip()
    results: list[dict] = []

    # 0. Bare arXiv ID -> fetch exactly that paper.
    arxiv_id = re.match(r'^(?:arxiv:)?(\d{4}\.\d{4,5})(v\d+)?$', topic_clean)
    if arxiv_id:
        results = fetch_by_arxiv_ids([arxiv_id.group(1)])
        if results:
            _cache[cache_key] = results
        return results

    # 1. Title-first routing for quoted queries and anything title-like.
    title_like = _is_exact_paper_query(original_topic) or _looks_like_paper_title(original_topic)
    if title_like:
        clean_title = original_topic.strip('"')
        logger.info("Treating '%s' as a paper title or ID", clean_title)
        results = fetch_by_title(clean_title, max_results)
        if results:
            _cache[cache_key] = results
            return results

    # 2. Known concept aliases resolve to curated foundational reading lists.
    alias_key = TOPIC_ALIASES.get(topic_clean)
    for key in list(FOUNDATIONAL_PAPERS.keys()):
        if alias_key and key == alias_key:
            logger.info("Using curated paper list for concept: '%s'", topic_clean)
            results = fetch_by_arxiv_ids(FOUNDATIONAL_PAPERS[key])
            break
        if key in topic_clean or topic_clean in key:
            logger.info("Using curated paper list for concept: '%s'", topic_clean)
            results = fetch_by_arxiv_ids(FOUNDATIONAL_PAPERS[key])
            break

    # 3. Citation-ranked topic search: Semantic Scholar, then OpenAlex (title
    #    match, most cited first), which usually puts the paper that
    #    introduced a concept ("lora" -> Hu et al. 2021) on top.
    if not results:
        results = fetch_by_citations(topic_clean, max_results)
    if not results:
        results = fetch_openalex(topic_clean, max_results)[:max_results]

    if results:
        _cache[cache_key] = results
        return results

    # 4. arXiv keyword search: topics only, never cached.
    if _is_exact_paper_query(original_topic) or len(original_topic.split()) >= 3:
        logger.warning("No paper matched '%s' closely; not falling back to keyword search", original_topic)
        return []
    return fetch_arxiv(topic_clean, max_results)
