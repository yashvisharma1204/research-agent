import ingestion.fulltext as ft
from ingestion.extractors import ExtractionError


BODY = "\n".join(
    ["Title of Paper", "Abstract", "We study things.", "1 Introduction"]
    + [f"Body line {i} about the method and experiments." for i in range(400)]
    + ["References", "[1] Some cited paper. 2019.", "[2] Another one. 2020."]
)


def test_clean_body_starts_at_intro_and_drops_references():
    body = ft.clean_body(BODY)
    assert body.startswith("1 Introduction")
    assert "References" not in body and "Some cited paper" not in body
    assert "Body line 399" in body


def test_clean_body_dehyphenates():
    assert "representation" in ft.clean_body("x" * 50 + "\nrepresen-\ntation " + "y" * 50)


def test_split_windows_respects_size_and_cap():
    text = "\n".join("z" * 99 for _ in range(100))  # 100 lines x 100 chars
    windows = ft.split_windows(text, window_chars=1000, max_windows=3)
    assert len(windows) == 3
    assert all(len(w) <= 1000 for w in windows)


class _Merger:
    def __init__(self):
        self.driver = None
        self.status = {}
        self.triples_written = 0

    def upsert_document_triples(self, triples, source_id, paper_name=None):
        self.triples_written += len(triples)

    def upsert_results(self, results, source_id):
        pass


class _Retriever:
    def __init__(self):
        self.calls = []

    def index_document(self, doc, extra_chunk_text=""):
        self.calls.append((doc["title"], len(extra_chunk_text)))


def _run(monkeypatch, extract):
    merger, retriever = _Merger(), _Retriever()
    monkeypatch.setattr(ft, "download_pdf_text", lambda url: BODY * 3)
    monkeypatch.setattr(ft, "_set_status", lambda m, n, st, **kw: merger.status.update({"status": st, **kw}))
    monkeypatch.setattr(ft, "extract_triples_results_contributions", extract)
    monkeypatch.setattr(ft.cfg, "FULLTEXT_WINDOW_CHARS", 5000)
    monkeypatch.setattr(ft.cfg, "FULLTEXT_MAX_WINDOWS", 3)
    job = {"paper_name": "P", "source_id": "s", "arxiv_id": "1706.03762", "abstract": "a"}
    return ft.enrich_paper(job, merger, retriever), merger, retriever


def test_enrich_paper_done(monkeypatch):
    status, merger, retriever = _run(monkeypatch, lambda *a, **k: (["t1", "t2"], [], ["c"]))
    assert status == "done"
    assert merger.triples_written == 6           # 3 windows x 2 triples
    assert merger.status["fulltext_windows"] == 3
    assert retriever.calls and retriever.calls[0][1] > 0   # body chunked


def test_enrich_paper_partial_when_some_windows_fail(monkeypatch):
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ExtractionError("503")
        return (["t"], [], [])

    status, merger, _ = _run(monkeypatch, flaky)
    assert status == "partial" and merger.triples_written == 2


def test_enrich_paper_unavailable_without_pdf(monkeypatch):
    merger = _Merger()
    monkeypatch.setattr(ft, "_set_status", lambda m, n, st, **kw: merger.status.update({"status": st}))
    assert ft.enrich_paper({"paper_name": "P", "source_id": "s"}, merger, _Retriever()) == "unavailable"
