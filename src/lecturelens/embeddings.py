"""Compute text embeddings with a sentence-transformers model."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def load_model() -> "SentenceTransformer":
    """Load the embedding model on the GPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cuda")


def embed_passages(model: "SentenceTransformer", texts: list[str]) -> np.ndarray:
    """Embed passages as normalized vectors, one row per text."""
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def embed_query(model: "SentenceTransformer", question: str) -> np.ndarray:
    """Embed a search question, with the instruction the model expects for queries."""
    return model.encode(QUERY_INSTRUCTION + question, normalize_embeddings=True)
