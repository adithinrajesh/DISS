# Northstar retrieval development comparison

| Retriever | Queries | MRR | Recall@1 | Recall@3 | Recall@5 | Success@1 | Success@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense | 10 | 0.833 | 0.333 | 0.550 | 0.725 | 0.800 | 0.900 |
| bm25 | 10 | 0.612 | 0.183 | 0.492 | 0.600 | 0.400 | 1.000 |
| hybrid | 10 | 0.825 | 0.258 | 0.550 | 0.725 | 0.700 | 1.000 |

Notes:

- These are development results on 10 Northstar queries and must not be described as an unbiased final benchmark.
