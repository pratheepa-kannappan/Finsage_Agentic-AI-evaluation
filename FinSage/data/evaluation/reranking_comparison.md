# Baseline vs cross-encoder (heldout split, n = 25 questions)

Reranker: **Full + CE-evidence (MiniLM)**, selected on the tuning split; held-out questions unchanged and not used for tuning.

| Metric | FAISS + BM25 + Neo4j | With cross-encoder |
|---|---|---|
| Hit@1 | 88% | 92% |
| Hit@5 | 100% | 100% |
| Hit@10 | 100% | 100% |
| MRR@10 | 0.923 | 0.960 |
| Hit@1 95% CI | 70%-96% | 75%-98% |
| MRR@10 95% CI | 0.83-1.00 | 0.90-1.00 |
| Answer@1 (LLM-facing, 20 numeric) | 60% | 75% |
| Answer@3 (LLM-facing, 20 numeric) | 95% | 100% |
| Numeric fact accuracy (20 numeric) | 19/20 (95%) | (graph facts are not changed by reranking) |
| Wrong-number rate | 1/20 (5%) | (graph facts are not changed by reranking) |
| No-fact rate | 0/20 (0%) | (graph facts are not changed by reranking) |

Cross-encoder vs baseline, per question: better 2, same 23, worse 0 (rescued to rank 1: 1, demoted from rank 1: 0).

Cross-encoder scores are relevance scores used for ranking, not probabilities.

| Question | Baseline rank | Reranked rank |
|---|---|---|
| H12 How much did Amazon spend on technology and infrastructure in 2025? | 4 | 2 |
| H13 Which companies did Microsoft acquire? | 3 | 1 |
