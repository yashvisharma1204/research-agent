from graph.merger import extract_arxiv_id
from rag.retriever import GraphRetriever, SeedCandidate, _norm_query, _year_of


def _rows():
    # "LoRA" concept (origin: Hu 2021), the origin paper itself, and a later paper
    # that only uses LoRA in its title.
    return [
        {"name": "LoRA", "type": "Model", "mentions": 9,
         "o_name": "LoRA: Low-Rank Adaptation", "o_type": "Paper",
         "o_citations": 9000, "o_mentions": 3, "o_pd": "2021-06-17"},
        {"name": "QLoRA", "type": "Paper", "citations": 1500, "mentions": 2,
         "pd": "2023-05-23"},
        {"name": "LoRA: Low-Rank Adaptation", "type": "Paper", "citations": 9000,
         "mentions": 3, "pd": "2021-06-17"},
    ]


def test_concept_folds_into_origin_paper_and_wins():
    cands = GraphRetriever._rows_to_candidates(None, _rows(), exact=False)
    assert {c.key for c in cands} == {"LoRA: Low-Rank Adaptation", "QLoRA"}
    ranked = GraphRetriever.rank_seeds(cands)
    assert ranked[0].key == "LoRA: Low-Rank Adaptation"
    assert ranked[0].via_concepts == {"LoRA"}
    assert ranked[0].start_nodes == ["LoRA: Low-Rank Adaptation", "LoRA"]


def test_exact_match_outranks_citations():
    popular = SeedCandidate(key="Big", type="Paper", citations=100000, year=2015)
    exact = SeedCandidate(key="Small", type="Paper", citations=1, year=2024, exact=True)
    assert GraphRetriever.rank_seeds([popular, exact])[0].key == "Small"


def test_close_papers_have_close_scores():
    a = SeedCandidate(key="A", type="Paper", citations=100, mentions=2, year=2020)
    b = SeedCandidate(key="B", type="Paper", citations=100, mentions=2, year=2020)
    ranked = GraphRetriever.rank_seeds([a, b])
    assert ranked[0].score - ranked[1].score == 0


def test_helpers():
    assert extract_arxiv_id("https://arxiv.org/abs/2005.11401v3") == "2005.11401"
    assert extract_arxiv_id("arXiv:1706.03762") == "1706.03762"
    assert extract_arxiv_id("version 3.14159") == ""
    assert _norm_query('  "Attention Is All You Need"? ') == "attention is all you need"
    assert _year_of("2021-06-17", None) == 2021
    assert _year_of("Unknown", "2019") == 2019


def test_stub_papers_only_used_on_exact_match():
    rows = [{"name": "Attention is All you Need", "type": "Paper", "stub": True}]
    assert GraphRetriever._rows_to_candidates(None, rows, exact=False) == []
    assert [c.key for c in GraphRetriever._rows_to_candidates(None, rows, exact=True)] == [
        "Attention is All you Need"
    ]


def test_acronym_match():
    from rag.retriever import _is_acronym_of
    assert _is_acronym_of("Low-Rank Adaptation (LoRA)", "lora")
    assert not _is_acronym_of("GPT-2 M (LoRA)", "lora")
    assert not _is_acronym_of("RoBbase (LoRA)", "lora")
    assert _is_acronym_of("Retrieval-Augmented Generation (RAG)", "rag")


def test_source_links_only_cited(monkeypatch):
    import api.main as m

    class _S:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def run(self, *a, **k):
            return type("R", (), {"data": lambda self: [{"name": "A", "aid": "2106.09685", "url": ""}]})()

    monkeypatch.setattr(m, "get_driver", lambda: type("D", (), {"session": lambda self: _S()})())
    out = m._source_links(["A", "B", "C"], "x [1]. y [1, 3].")
    assert [(s["n"], s["title"]) for s in out] == [(1, "A"), (3, "C")]
    assert out[0]["url"] == "https://arxiv.org/abs/2106.09685"
