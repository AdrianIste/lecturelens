import numpy as np

from lecturelens.indexing import chunk_rows


def test_chunk_rows_pairs_chunks_with_embeddings():
    chunks = [{"lecture": 1, "start": 0.0, "end": 61.2, "text": "So this is Game Theory."}]
    embeddings = np.array([[0.6, 0.8]])

    rows = chunk_rows(chunks, embeddings)

    assert rows[0][:4] == (1, 0.0, 61.2, "So this is Game Theory.")
    assert rows[0][4].tolist() == [0.6, 0.8]
