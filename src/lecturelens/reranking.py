"""Rerank retrieved passages with a cross-encoder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from lecturelens.search import search

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

RERANKER_NAME = "BAAI/bge-reranker-base"
N_CANDIDATES = 20


def load_reranker() -> CrossEncoder:
    """Load the cross-encoder on the GPU (downloaded on first use)."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(RERANKER_NAME, device="cuda")


def rerank(reranker: CrossEncoder, question: str, passages: list[dict], k: int) -> list[dict]:
    """Score each (question, passage) pair, sort by score (highest first), keep the k best."""
    if not passages:
        return []
    scores = reranker.predict([(question, passage["text"]) for passage in passages])
    scored = [
        {**passage, "rerank_score": float(score)}
        for passage, score in zip(passages, scores, strict=True)
    ]
    scored.sort(key=lambda passage: passage["rerank_score"], reverse=True)
    return scored[:k]


def retrieve(conn, model, reranker: CrossEncoder, question: str, k: int) -> list[dict]:
    """LectureLens search: the N_CANDIDATES closest chunks, reranked, then the k best."""
    candidates = search(conn, model, question, N_CANDIDATES)
    return rerank(reranker, question, candidates, k)
