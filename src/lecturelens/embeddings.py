"""Compute text embeddings with a sentence-transformers model."""

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "BAAI/bge-m3"
MODEL_NAME = os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL)
BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "
QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": BGE_INSTRUCTION,
    "BAAI/bge-base-en-v1.5": BGE_INSTRUCTION,
}


def query_instruction(model_name: str) -> str:
    """Text the model expects before a search question (empty if it needs none)."""
    return QUERY_INSTRUCTIONS.get(model_name, "")


def load_model() -> "SentenceTransformer":
    """Load the embedding model on the GPU."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cuda")


def embed_passages(model: "SentenceTransformer", texts: list[str]) -> np.ndarray:
    """Embed passages as normalized vectors, one row per text."""
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def embed_query(model: "SentenceTransformer", question: str) -> np.ndarray:
    """Embed a search question, with the instruction the model expects for queries."""
    return model.encode(query_instruction(MODEL_NAME) + question, normalize_embeddings=True)
