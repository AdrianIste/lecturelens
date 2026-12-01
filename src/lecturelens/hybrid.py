"""Hybrid search: keyword (BM25) and vector rankings fused with RRF."""

from collections import defaultdict

import psycopg

from lecturelens.bm25 import BM25Index
from lecturelens.search import search

LOAD_CHUNKS = """
    SELECT lecture, start_seconds, end_seconds, text
    FROM chunks
    ORDER BY id
"""
RRF_K = 60

N_PER_RANKING = 50


def load_chunks(conn: psycopg.Connection) -> list[dict]:
    """All chunks of the database, in a fixed order, as dicts like the search results."""
    rows = conn.execute(LOAD_CHUNKS).fetchall()
    return [
        {"lecture": lecture, "start": start, "end": end, "text": text}
        for lecture, start, end, text in rows
    ]


def bm25_search(index: BM25Index, chunks: list[dict], question: str, k: int) -> list[dict]:
    """The k chunks with the highest BM25 score for the question, highest score first."""
    return [{**chunks[number], "bm25_score": score} for number, score in index.top(question, k)]


def chunk_key(chunk: dict) -> tuple[int, float]:
    """Identify a chunk by its lecture and start time."""
    return (chunk["lecture"], chunk["start"])


def rrf_fuse(rankings: list[list[dict]], k: int, rrf_k: int = RRF_K) -> list[dict]:
    """Fuse rankings with Reciprocal Rank Fusion: sum of 1 / (rrf_k + rank), highest first."""
    scores = defaultdict(float)
    chunks = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = chunk_key(chunk)
            scores[key] += 1 / (rrf_k + rank)
            chunks.setdefault(key, chunk)
    order = sorted(scores, key=scores.get, reverse=True)
    return [{**chunks[key], "rrf_score": scores[key]} for key in order[:k]]


def hybrid_search(
    conn: psycopg.Connection,
    model,
    index: BM25Index,
    chunks: list[dict],
    question: str,
    k: int,
    n_per_ranking: int = N_PER_RANKING,
) -> list[dict]:
    """Fuse the vector and BM25 rankings of the question with RRF, and keep the k best."""
    vector_ranking = search(conn, model, question, n_per_ranking)
    keyword_ranking = bm25_search(index, chunks, question, n_per_ranking)
    return rrf_fuse([vector_ranking, keyword_ranking], k)
