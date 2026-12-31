import ingestion.fetchers as fetchers


def test_fetch_foundational_prefers_title_lookup_for_paper_names(monkeypatch):
    calls = []

    def fake_fetch_by_title(title, max_results=5):
        calls.append(("title", title, max_results))
        return [{"id": "paper-1", "title": title}]

    def fake_fetch_by_citations(topic, max_results=10):
        calls.append(("citations", topic, max_results))
        return [{"id": "paper-2", "title": topic}]

    monkeypatch.setattr(fetchers, "fetch_by_title", fake_fetch_by_title)
    monkeypatch.setattr(fetchers, "fetch_by_citations", fake_fetch_by_citations)

    results = fetchers.fetch_foundational("Attention Is All You Need", max_results=3)

    assert results[0]["title"] == "Attention Is All You Need"
    assert calls[0][0] == "title"


def test_fetch_foundational_uses_curated_list_for_known_concepts(monkeypatch):
    """Path A: known concepts (via TOPIC_ALIASES / FOUNDATIONAL_PAPERS) resolve to
    the curated foundational reading list, not a live citation search."""
    calls = []

    def fake_fetch_by_title(title, max_results=5):
        calls.append(("title", title, max_results))
        return []

    def fake_fetch_by_arxiv_ids(paper_ids):
        calls.append(("curated", tuple(paper_ids)))
        return [{"id": pid, "title": f"Curated {pid}"} for pid in paper_ids]

    def fake_fetch_by_citations(topic, max_results=10):
        calls.append(("citations", topic, max_results))
        return [{"id": "paper-3", "title": "Popular concept paper"}]

    monkeypatch.setattr(fetchers, "fetch_by_title", fake_fetch_by_title)
    monkeypatch.setattr(fetchers, "fetch_by_arxiv_ids", fake_fetch_by_arxiv_ids)
    monkeypatch.setattr(fetchers, "fetch_by_citations", fake_fetch_by_citations)

    results = fetchers.fetch_foundational("retrieval augmented generation", max_results=3)

    # Curated list wins for a known concept; citations is never consulted.
    assert results, "expected curated papers to be returned"
    assert all(r["title"].startswith("Curated ") for r in results)
    assert any(c[0] == "curated" for c in calls)
    assert not any(c[0] == "citations" for c in calls)


def test_fetch_foundational_uses_citations_for_unknown_concepts(monkeypatch):
    """An unknown concept (no curated list, not title-like) falls back to
    a live citation search."""
    calls = []

    def fake_fetch_by_title(title, max_results=5):
        calls.append(("title", title, max_results))
        return []

    def fake_fetch_by_citations(topic, max_results=10):
        calls.append(("citations", topic, max_results))
        return [{"id": "paper-3", "title": "Popular concept paper"}]

    monkeypatch.setattr(fetchers, "fetch_by_title", fake_fetch_by_title)
    monkeypatch.setattr(fetchers, "fetch_by_citations", fake_fetch_by_citations)

    # "quantum annealing" is not in FOUNDATIONAL_PAPERS/TOPIC_ALIASES and is not
    # title-like (lowercase, no title keywords).
    results = fetchers.fetch_foundational("quantum annealing", max_results=3)

    assert results[0]["title"] == "Popular concept paper"
    assert any(c[0] == "citations" for c in calls)


def test_lowercase_title_still_uses_title_lookup():
    assert fetchers._looks_like_paper_title("attention is all you need")


def test_title_match_rules():
    m = fetchers._title_match
    assert m("attention is all you need", "Attention Is All You Need")[:2] == (True, True)
    assert m("attention is all you need",
             "Quit When You Can: Efficient Evaluation of Ensembles with Ordering Optimization")[0] is False
    # shortened title: all query words present, half the title's words shared
    assert m("LoRA low-rank adaptation of large language models",
             "LoRA: Low-Rank Adaptation of Large Language Models")[0]
    assert m("low rank adaptation", "LoRA: Low-Rank Adaptation of Large Language Models")[0] is False


def test_exact_title_excludes_longer_lookalikes():
    docs = [
        {"title": "Attention Is All You Need In Speech Separation", "citations": 500},
        {"title": "Attention Is All You Need", "citations": 100000},
    ]
    picked = fetchers._pick_title_matches("attention is all you need", docs, 5)
    assert [d["title"] for d in picked] == ["Attention Is All You Need"]


def test_title_like_query_never_falls_back_to_keyword_search(monkeypatch):
    fetchers._cache.clear()
    monkeypatch.setattr(fetchers, "fetch_by_title", lambda t, max_results=5: [])
    monkeypatch.setattr(fetchers, "fetch_by_citations", lambda t, max_results=10: [])
    monkeypatch.setattr(fetchers, "fetch_openalex", lambda *a, **k: [])
    monkeypatch.setattr(fetchers, "fetch_arxiv",
                        lambda q, max_results=5: [{"id": "x", "title": "Quit When You Can"}])
    assert fetchers.fetch_foundational("attention is all you need", max_results=1) == []
    assert fetchers._cache == {}


def test_arxiv_id_query_fetches_that_paper(monkeypatch):
    fetchers._cache.clear()
    monkeypatch.setattr(fetchers, "fetch_by_arxiv_ids",
                        lambda ids: [{"id": ids[0], "title": "Attention Is All You Need"}])
    assert fetchers.fetch_foundational("1706.03762", max_results=1)[0]["id"] == "1706.03762"


def test_openalex_doc_parsing():
    work = {
        "id": "https://openalex.org/W3168867926",
        "display_name": "LoRA: Low-Rank Adaptation of Large Language Models",
        "ids": {"doi": "https://doi.org/10.48550/arxiv.2106.09685"},
        "publication_year": 2021, "publication_date": "2021-06-17", "cited_by_count": 44777,
        "authorships": [{"author": {"display_name": "Edward J. Hu"}}],
        "abstract_inverted_index": {"We": [0], "propose": [1], "LoRA.": [2]},
    }
    d = fetchers._openalex_doc(work)
    assert d["arxiv_id"] == "2106.09685" and d["citations"] == 44777
    assert d["abstract"] == "We propose LoRA." and d["authors"] == ["Edward J. Hu"]
    assert d["url"] == "https://arxiv.org/abs/2106.09685"
