| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | Hit rate (top 2, above cutoff) | Off-topic refused | Mean ms | P95 ms |
|---|---|---|---|---|---|---|---|---|
| 1. dense (original) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 477.1 | 931.8 |
| 2. BM25 only | 0.9 | 0.95 | 1.0 | 0.938 | 0.95 (no cutoff) | n/a | 0.1 | 0.1 |
| 3. hybrid (RRF) | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 675.0 | 1360.1 |
| 4. hybrid + cross-encoder | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 3/3 | 949.7 | 1444.8 |
