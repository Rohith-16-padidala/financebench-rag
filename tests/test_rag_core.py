"""Fast tests for rag_core. They need no model download, no database and no API key."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag_core


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert rag_core._tokenize("Capital Expenditure, FY2018!") == ["capital", "expenditure", "fy2018"]


def test_load_pages_and_list_filings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pages = Path("cache", "ACME_2020_10K", "pages")
    pages.mkdir(parents=True)
    (pages / "page_002.txt").write_text("second page", encoding="utf-8")
    (pages / "page_001.txt").write_text("first page", encoding="utf-8")
    Path("cache", "ACME_2020_10K", "complete.txt").write_text("", encoding="utf-8")
    Path("cache", "UNFINISHED_10K").mkdir()                      # no complete.txt, so ignored

    assert rag_core.list_filings() == ["ACME_2020_10K"]
    assert rag_core.load_pages("ACME_2020_10K") == [
        {"page": 1, "text": "first page"},
        {"page": 2, "text": "second page"},
    ]


def test_build_context_stops_at_the_size_limit(monkeypatch):
    monkeypatch.setattr(rag_core, "MAX_CONTEXT_CHARS", 100)
    chunks = [{"page": n, "text": "x" * 60} for n in (1, 2, 3)]
    context, used = rag_core.build_context(chunks)
    assert [c["page"] for c in used] == [1]                      # the 2nd would pass the limit
    assert "[page 1]" in context and "[page 2]" not in context


def test_build_context_always_keeps_the_best_chunk(monkeypatch):
    monkeypatch.setattr(rag_core, "MAX_CONTEXT_CHARS", 50)
    context, used = rag_core.build_context([{"page": 7, "text": "y" * 500}])
    assert len(used) == 1 and len(context) <= 50


def test_bm25_ranks_the_chunk_with_the_matching_words_first():
    chunks = {
        "a": {"page": 1, "text": "dividends paid to shareholders"},
        "b": {"page": 2, "text": "purchases of property, plant and equipment capital expenditure"},
        "c": {"page": 3, "text": "income tax provision"},
    }
    assert rag_core.bm25_ids(chunks, "capital expenditure", 3)[0] == "b"


def _patch_search(monkeypatch, vector_order, bm25_order=("c", "b", "a", "d")):
    chunks = {i: {"page": n, "text": i} for n, i in enumerate("abcd", 1)}
    monkeypatch.setattr(rag_core, "_all_chunks", lambda doc: chunks)
    monkeypatch.setattr(rag_core, "vector_ids", lambda doc, q, n: vector_order)
    monkeypatch.setattr(rag_core, "bm25_ids", lambda ch, q, n: list(bm25_order))


def test_vector_search_keeps_the_vector_order(monkeypatch):
    _patch_search(monkeypatch, ["d", "a", "b", "c"])
    assert [c["text"] for c in rag_core.search("doc", "q", "vector", k=2)] == ["d", "a"]


def test_hybrid_fusion_rewards_agreement_between_rankings(monkeypatch):
    # b is 2nd in vector and 1st in BM25, so it beats a, which only wins the vector list.
    _patch_search(monkeypatch, ["a", "b", "c", "d"], ["b", "c", "a", "d"])
    top = [c["text"] for c in rag_core.search("doc", "q", "hybrid", k=4)]
    assert top == ["b", "a", "c", "d"]


def test_search_fails_clearly_when_the_filing_is_not_indexed(monkeypatch):
    monkeypatch.setattr(rag_core, "_all_chunks", lambda doc: {})
    try:
        rag_core.search("missing", "q")
    except ValueError as err:
        assert "not indexed" in str(err)
    else:
        raise AssertionError("expected ValueError")
