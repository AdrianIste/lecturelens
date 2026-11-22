"""Embed the chunks and store them in PostgreSQL."""

import json
from pathlib import Path

import numpy as np

from lecturelens.db import connect
from lecturelens.embeddings import embed_passages, load_model

CHUNKS_PATH = Path("data/chunks.json")

CREATE_TABLE = """
CREATE TABLE chunks (
    id SERIAL PRIMARY KEY,
    lecture INTEGER NOT NULL,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    text TEXT NOT NULL,
    embedding vector({dim}) NOT NULL
)
"""

INSERT_CHUNK = """
INSERT INTO chunks (lecture, start_seconds, end_seconds, text, embedding)
VALUES (%s, %s, %s, %s, %s)
"""


def chunk_rows(chunks: list[dict], embeddings: np.ndarray) -> list[tuple]:
    """Pair each chunk with its embedding, in the column order of the chunks table."""
    return [
        (chunk["lecture"], chunk["start"], chunk["end"], chunk["text"], embedding)
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]


def main() -> None:
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))

    model = load_model()
    embeddings = embed_passages(model, [chunk["text"] for chunk in chunks])
    dim = embeddings.shape[1]
    print(f"Embedded {len(chunks)} chunks into vectors of {dim} dimensions")

    with connect() as conn:
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(CREATE_TABLE.format(dim=dim))
        with conn.cursor() as cur:
            cur.executemany(INSERT_CHUNK, chunk_rows(chunks, embeddings))

    print(f"Stored {len(chunks)} chunks in the chunks table")


if __name__ == "__main__":
    main()
