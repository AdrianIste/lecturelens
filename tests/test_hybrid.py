import pytest

from lecturelens.bm25 import BM25Index
from lecturelens.hybrid import bm25_search, hybrid_search, rrf_fuse

CHUNKS = [
    {"lecture": 1, "start": 0.0, "end": 60.0, "text": "The prisoner's dilemma."},
    {"lecture": 6, "start": 3859.0, "end": 3920.0, "text": "Cournot quantity, Cournot model."},
    {"lecture": 6, "start": 3986.0, "end": 4046.0, "text": "A Cournot game."},
]


def test_bm25_search_returns_full_chunks_by_decreasing_score():
    index = BM25Index([chunk["text"] for chunk in CHUNKS])

    results = bm25_search(index, CHUNKS, "Cournot quantity", k=5)

    assert [(chunk["lecture"], chunk["start"]) for chunk in results] == [(6, 3859.0), (6, 3986.0)]
    assert results[0]["bm25_score"] > results[1]["bm25_score"]


def test_bm25_search_does_not_modify_the_chunks():
    index = BM25Index([chunk["text"] for chunk in CHUNKS])

    bm25_search(index, CHUNKS, "Cournot", k=5)

    assert "bm25_score" not in CHUNKS[1]


def make_chunk(name: str) -> dict:
    """A fake chunk, identified by a letter turned into a start time."""
    return {"lecture": 1, "start": float(ord(name)), "end": 0.0, "text": name}


def test_rrf_fuse_matches_the_theory_example():
    a, b, c, d = (make_chunk(name) for name in "ABCD")
    vector_ranking = [a, c, b, d]
    keyword_ranking = [b, a, d, c]

    fused = rrf_fuse([vector_ranking, keyword_ranking], k=4)

    assert [chunk["text"] for chunk in fused] == ["A", "B", "C", "D"]
    assert fused[0]["rrf_score"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_fuse_counts_a_chunk_found_by_one_ranking_only():
    a, b = make_chunk("A"), make_chunk("B")

    fused = rrf_fuse([[a], [b, a]], k=5)

    assert [chunk["text"] for chunk in fused] == ["A", "B"]
    assert fused[1]["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_fuse_keeps_only_the_k_best():
    a, b, c = (make_chunk(name) for name in "ABC")

    fused = rrf_fuse([[a, b, c]], k=2)

    assert [chunk["text"] for chunk in fused] == ["A", "B"]


def test_hybrid_search_fuses_the_vector_and_keyword_rankings(monkeypatch):
    def fake_search(conn, model, question, k):
        return [CHUNKS[0], CHUNKS[2]]

    monkeypatch.setattr("lecturelens.hybrid.search", fake_search)
    index = BM25Index([chunk["text"] for chunk in CHUNKS])

    results = hybrid_search(None, None, index, CHUNKS, "Cournot quantity", k=3)

    assert results[0]["start"] == 3986.0
    assert {chunk["start"] for chunk in results} == {0.0, 3859.0, 3986.0}
