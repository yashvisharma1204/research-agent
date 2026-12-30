"""Retries for transient Gemini / Semantic Scholar errors, explicit extraction
failures, and upsert_paper not wiping metadata with a sparser source."""
import httpx
import pytest

import ingestion.extractors as ex
import ingestion.fetchers as fetchers
import utils.gemini as gemini
from config import cfg
from graph.merger import KGMerger


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)


class _Flaky:
    """Fake genai client: fails `fail_times` times, then returns 'ok'."""

    def __init__(self, fail_times, exc):
        self.calls = 0
        self.fail_times, self.exc = fail_times, exc
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc
        return "ok"


def test_gemini_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setattr(cfg, "GEMINI_MAX_RETRIES", 4)
    client = _Flaky(2, RuntimeError("503 UNAVAILABLE. high demand"))
    assert gemini.generate_content(client, model="m", contents="x") == "ok"
    assert client.calls == 3


def test_gemini_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(cfg, "GEMINI_MAX_RETRIES", 2)
    client = _Flaky(10, RuntimeError("429 RESOURCE_EXHAUSTED"))
    with pytest.raises(RuntimeError):
        gemini.generate_content(client, model="m", contents="x")
    assert client.calls == 3


def test_gemini_does_not_retry_permanent_errors():
    client = _Flaky(10, ValueError("400 INVALID_ARGUMENT"))
    with pytest.raises(ValueError):
        gemini.generate_content(client, model="m", contents="x")
    assert client.calls == 1


def test_failed_llm_call_raises_extraction_error(monkeypatch):
    class Boom:
        def generate(self, prompt):
            raise RuntimeError("503 UNAVAILABLE")

    monkeypatch.setattr(ex, "get_extractor", lambda method=None: ex.LLMExtractor(llm_client=Boom()))
    with pytest.raises(ex.ExtractionError):
        ex.extract_triples_results_contributions("text", source_id="doc1", paper_title="P")


def test_empty_but_successful_extraction_does_not_raise(monkeypatch):
    class Empty:
        def generate(self, prompt):
            return "[]"

    monkeypatch.setattr(ex, "get_extractor", lambda method=None: ex.LLMExtractor(llm_client=Empty()))
    triples, results, contribs = ex.extract_triples_results_contributions("text", "doc1")
    assert triples == [] and results == [] and contribs == []


def test_s2_search_retries_429(monkeypatch):
    responses = [429, 429, 200]
    req = httpx.Request("GET", fetchers._S2_SEARCH_URL)

    class FakeClient:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get(self, url, params=None, headers=None):
            code = responses.pop(0)
            return httpx.Response(code, json={"data": [{"title": "T"}]} if code == 200 else {}, request=req)

    monkeypatch.setattr(fetchers.httpx, "Client", FakeClient)
    monkeypatch.setattr(cfg, "SEMANTIC_SCHOLAR_MAX_RETRIES", 3)
    assert fetchers._s2_search({"query": "x"}) == {"data": [{"title": "T"}]}
    assert responses == []


def test_upsert_paper_keeps_existing_metadata_when_source_is_sparse(monkeypatch):
    merger = KGMerger(driver=None)
    captured = {}

    def fake_upsert_entity(name, etype, props=None, embedding=None):
        captured.update(props or {})
        return name

    monkeypatch.setattr(merger, "upsert_entity", fake_upsert_entity)
    monkeypatch.setattr(merger, "upsert_citations", lambda *a, **k: 0)
    merger.upsert_paper({
        "id": "http://arxiv.org/abs/1706.03762v7", "title": "Attention Is All You Need",
        "abstract": "We propose the Transformer.", "url": "http://arxiv.org/abs/1706.03762v7",
        "source": "arxiv_title", "citations": None, "venue": "", "year": "",
        "published_date": "2017-06-12T17:57:34+00:00", "authors": ["Vaswani"],
    })
    assert "citations" not in captured and "venue" not in captured
    assert captured["year"] == "2017"
    assert captured["arxiv_id"] == "1706.03762"
