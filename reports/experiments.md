# Experiments

All runs use the same questions in `eval/questions.json`.
With about 63 in-scope questions, the 95% confidence interval is about ±11 points:
smaller differences may be noise.

| Change | hit@1 | hit@5 | hit@10 | MRR | correct | faithful | refused out of scope | Notes |
|---|---|---|---|---|---|---|---|---|
| Baseline: bge-small, 60 s chunks, k=5 |0.37 | 0.73|0.83|0.52|0.92 |0.98 |0.83 | Annotations fixed after judge validation |