# Experiments

All runs use the same questions in `eval/questions.json`.
With about 63 in-scope questions, the 95% confidence interval is about ±11 points:
smaller differences may be noise.

| Change | hit@1 | hit@5 | hit@10 |hit@20 | MRR | correct | faithful | refused out of scope | Notes |
|---|---|---|---|---|---|---|---|---|---|
| Baseline: bge-small, 60 s chunks, k=5 |0.37 | 0.73|0.83|0.89|0.52|0.92 |0.98 |0.83 | Annotations fixed after judge validation |
| Reranker: bge-reranker-base on the top 20 |0.46|0.81| 0.83 |0.89 |0.59 |||| Retrieval only |
| Hybrid: vector + BM25, RRF (k=60, 50 per ranking) | 0.37 | 0.70 | 0.81 | 0.90 | 0.51 | | | | Retrieval only. No gain over vector alone (within noise) |
| Hybrid + reranker on the top 20 | 0.46 | 0.79 | 0.81 | 0.90 | 0.58 | | | | Retrieval only. No gain over reranker alone (hit@5 0.81) |
| Chunks: 30 s, no overlap | 0.24 | 0.54 | 0.70 | 0.79 | 0.38 | | | | Retrieval only, 3148 chunks. Worse: answers span more than 30 s |
| Chunks: 30 s, no overlap + reranker | 0.37 | 0.62 | 0.71 | 0.79 | 0.48 | | | | Retrieval only. Worse than 60 s + reranker (0.81) |
| Chunks: 90 s, no overlap | 0.37 | 0.75 | 0.81 | 0.94 | 0.52 | | | | Retrieval only, 1118 chunks. hit@3 0.67 at equal context (vs hit@5 0.73 at 60 s) |
| Chunks: 90 s, no overlap + reranker | 0.44 | 0.78 | 0.89 | 0.94 | 0.59 | | | | Retrieval only. hit@3 0.68 at equal context (vs 0.81 at 60 s) |
| Chunks: 60 s, 15 s overlap | 0.32 | 0.63 | 0.81 | 0.83 | 0.46 | | | | Retrieval only, 2055 chunks. Worse: near-duplicate neighbours |
| Chunks: 60 s, 15 s overlap + reranker | 0.38 | 0.70 | 0.78 | 0.83 | 0.50 | | | | Retrieval only. Worse than 60 s + reranker (0.81) |
| Embeddings: bge-base-en-v1.5 (768 dims) | 0.43 | 0.76 | 0.83 | 0.90 | 0.57 | | | | Retrieval only. Small gain, within noise |
| Embeddings: bge-base-en-v1.5 + reranker | 0.46 | 0.83 | 0.83 | 0.90 | 0.59 | | | | Retrieval only |
| Embeddings: bge-m3 (1024 dims, multilingual) | 0.44 | 0.76 | 0.84 | 0.92 | 0.58 | | | | Retrieval only. Small gain, within noise; indexing 36 s vs 5 s |
| Embeddings: bge-m3 + reranker | 0.44 | 0.84 | 0.87 | 0.92 | 0.58 | | | | Retrieval only |
| Final: bge-m3 + reranker, 60 s chunks, k=5 | 0.44 | 0.84 | 0.87 | 0.92 | 0.58 | 0.94 | 0.95 | 0.83 | End to end. Wrongly refused from 0.08 to 0.03 |