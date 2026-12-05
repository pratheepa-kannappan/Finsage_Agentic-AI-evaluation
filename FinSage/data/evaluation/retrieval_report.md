# FinSage retrieval evaluation

Benchmark: 45 questions; generated 2026-10-25T14:18:06

## TUNING SET (development, optimistic)

n = 20 questions (11 single numeric, 1 table specific, 3 cross company, 2 year comparison, 2 qualitative, 1 graph entity)

### A. Retrieval (chunk evidence, all questions)

| Configuration | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Recall@20 | Hit@1 95% CI | MRR@10 95% CI |
|---|---|---|---|---|---|---|---|
| FAISS | 55% | 80% | 90% | 0.656 | 95% | 34%-74% | 0.47-0.82 |
| BM25 | 45% | 65% | 75% | 0.523 | 90% | 26%-66% | 0.33-0.72 |
| Neo4j | 95% | 95% | 95% | 0.950 | 95% | 76%-99% | 0.85-1.00 |
| FAISS + BM25 | 80% | 85% | 95% | 0.826 | 95% | 58%-92% | 0.65-0.96 |
| FAISS + BM25 + QP | 80% | 95% | 100% | 0.857 | 100% | 58%-92% | 0.71-0.97 |
| FAISS + BM25 + Neo4j | 95% | 100% | 100% | 0.975 | 100% | 76%-99% | 0.93-1.00 |
| Full + CE (MiniLM) | 60% | 95% | 95% | 0.731 | 100% | 39%-78% | 0.57-0.88 |
| Full + CE-fusion (MiniLM) | 90% | 95% | 100% | 0.931 | 100% | 70%-97% | 0.82-1.00 |
| Full + CE-evidence (MiniLM) | 95% | 100% | 100% | 0.975 | 100% | 76%-99% | 0.93-1.00 |

### MRR@10 by category

| Configuration | single_numeric (n=11) | table_specific (n=1) | cross_company (n=3) | year_comparison (n=2) | qualitative (n=2) | graph_entity (n=1) |
|---|---|---|---|---|---|---|
| FAISS | 0.848 | 0.000 | 0.144 | 0.181 | 1.000 | 1.000 |
| BM25 | 0.697 | 0.000 | 0.381 | 0.156 | 0.667 | 0.000 |
| Neo4j | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 |
| FAISS + BM25 | 1.000 | 0.000 | 0.423 | 0.625 | 1.000 | 1.000 |
| FAISS + BM25 + QP | 1.000 | 0.100 | 0.511 | 0.750 | 1.000 | 1.000 |
| FAISS + BM25 + Neo4j | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 |
| Full + CE (MiniLM) | 0.841 | 0.000 | 0.511 | 0.417 | 1.000 | 1.000 |
| Full + CE-fusion (MiniLM) | 1.000 | 0.111 | 0.833 | 1.000 | 1.000 | 1.000 |
| Full + CE-evidence (MiniLM) | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 |

### FAISS + BM25 + Neo4j by company

| Company | n | Hit@1 | MRR@10 |
|---|---|---|---|
| apple | 7 | 100% | 1.000 |
| microsoft | 9 | 89% | 0.944 |
| amazon | 7 | 100% | 1.000 |

### Paired comparison: FAISS + BM25 + Neo4j vs each configuration

| vs | better | same | worse |
|---|---|---|---|
| FAISS | 9 | 11 | 0 |
| BM25 | 11 | 9 | 0 |
| Neo4j | 1 | 18 | 1 |
| FAISS + BM25 | 4 | 16 | 0 |
| FAISS + BM25 + QP | 3 | 17 | 0 |
| Full + CE (MiniLM) | 7 | 13 | 0 |
| Full + CE-fusion (MiniLM) | 2 | 17 | 1 |
| Full + CE-evidence (MiniLM) | 0 | 20 | 0 |

### Cross-encoder effect vs FAISS + BM25 + Neo4j (same candidate pool)

| Reranker | rescued to rank 1 | demoted from rank 1 | moved up | moved down |
|---|---|---|---|---|
| Full + CE (MiniLM) | 0 | 7 | 0 | 7 |
| Full + CE-fusion (MiniLM) | 1 | 2 | 1 | 2 |
| Full + CE-evidence (MiniLM) | 0 | 0 | 0 | 0 |

### LLM-facing numeric evidence (17 numeric questions; first candidates incl. graph facts)

| Configuration | Answer@1 | Answer@3 | figure missing from top 3 |
|---|---|---|---|
| Full + CE (MiniLM) | 76% | 94% | 1/17 |
| Full + CE-fusion (MiniLM) | 100% | 100% | 0/17 |
| Full + CE-evidence (MiniLM) | 88% | 100% | 0/17 |
| FAISS + BM25 + Neo4j | 71% | 94% | 1/17 |

### B. Graph numeric-fact evaluation (17 numeric questions only; 3 qualitative/entity questions not scored)

| Metric | Count | Rate |
|---|---|---|
| Numeric fact accuracy | 17/17 | 100% (95% CI 82%-100%) |
| Wrong-number rate | 0/17 | 0% |
| No-fact rate | 0/17 | 0% |

## HELD-OUT SET (report this)

n = 25 questions (10 single numeric, 3 table specific, 4 cross company, 3 year comparison, 3 qualitative, 2 graph entity)

### A. Retrieval (chunk evidence, all questions)

| Configuration | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Recall@20 | Hit@1 95% CI | MRR@10 95% CI |
|---|---|---|---|---|---|---|---|
| FAISS | 44% | 88% | 100% | 0.626 | 100% | 27%-63% | 0.49-0.76 |
| BM25 | 40% | 72% | 84% | 0.538 | 92% | 23%-59% | 0.38-0.70 |
| Neo4j | 100% | 100% | 100% | 1.000 | 100% | 87%-100% | 1.00-1.00 |
| FAISS + BM25 | 52% | 92% | 92% | 0.680 | 100% | 33%-70% | 0.53-0.81 |
| FAISS + BM25 + QP | 64% | 96% | 100% | 0.774 | 100% | 45%-80% | 0.65-0.89 |
| FAISS + BM25 + Neo4j | 88% | 100% | 100% | 0.923 | 100% | 70%-96% | 0.83-1.00 |
| Full + CE (MiniLM) | 60% | 92% | 96% | 0.726 | 100% | 41%-77% | 0.58-0.86 |
| Full + CE-fusion (MiniLM) | 84% | 96% | 100% | 0.898 | 100% | 65%-94% | 0.79-0.98 |
| Full + CE-evidence (MiniLM) | 92% | 100% | 100% | 0.960 | 100% | 75%-98% | 0.90-1.00 |

### MRR@10 by category

| Configuration | single_numeric (n=10) | table_specific (n=3) | cross_company (n=4) | year_comparison (n=3) | qualitative (n=3) | graph_entity (n=2) |
|---|---|---|---|---|---|---|
| FAISS | 0.620 | 0.537 | 0.307 | 0.833 | 1.000 | 0.556 |
| BM25 | 0.620 | 0.556 | 0.458 | 0.548 | 0.667 | 0.050 |
| Neo4j | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| FAISS + BM25 | 0.750 | 0.583 | 0.646 | 0.833 | 0.778 | 0.167 |
| FAISS + BM25 + QP | 0.833 | 0.750 | 0.833 | 0.833 | 0.833 | 0.217 |
| FAISS + BM25 + Neo4j | 1.000 | 0.750 | 1.000 | 0.833 | 1.000 | 0.667 |
| Full + CE (MiniLM) | 0.592 | 0.611 | 0.786 | 0.750 | 1.000 | 1.000 |
| Full + CE-fusion (MiniLM) | 0.861 | 0.611 | 1.000 | 1.000 | 1.000 | 1.000 |
| Full + CE-evidence (MiniLM) | 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 1.000 |

### FAISS + BM25 + Neo4j by company

| Company | n | Hit@1 | MRR@10 |
|---|---|---|---|
| apple | 9 | 100% | 1.000 |
| microsoft | 11 | 82% | 0.894 |
| amazon | 9 | 89% | 0.917 |

### Paired comparison: FAISS + BM25 + Neo4j vs each configuration

| vs | better | same | worse |
|---|---|---|---|
| FAISS | 13 | 12 | 0 |
| BM25 | 14 | 10 | 1 |
| Neo4j | 0 | 22 | 3 |
| FAISS + BM25 | 10 | 15 | 0 |
| FAISS + BM25 + QP | 7 | 18 | 0 |
| Full + CE (MiniLM) | 9 | 13 | 3 |
| Full + CE-fusion (MiniLM) | 3 | 19 | 3 |
| Full + CE-evidence (MiniLM) | 0 | 23 | 2 |

### Cross-encoder effect vs FAISS + BM25 + Neo4j (same candidate pool)

| Reranker | rescued to rank 1 | demoted from rank 1 | moved up | moved down |
|---|---|---|---|---|
| Full + CE (MiniLM) | 2 | 9 | 3 | 9 |
| Full + CE-fusion (MiniLM) | 2 | 3 | 3 | 3 |
| Full + CE-evidence (MiniLM) | 1 | 0 | 2 | 0 |

### LLM-facing numeric evidence (20 numeric questions; first candidates incl. graph facts)

| Configuration | Answer@1 | Answer@3 | figure missing from top 3 |
|---|---|---|---|
| Full + CE (MiniLM) | 80% | 90% | 2/20 |
| Full + CE-fusion (MiniLM) | 90% | 100% | 0/20 |
| Full + CE-evidence (MiniLM) | 75% | 100% | 0/20 |
| FAISS + BM25 + Neo4j | 60% | 95% | 1/20 |

### B. Graph numeric-fact evaluation (20 numeric questions only; 5 qualitative/entity questions not scored)

| Metric | Count | Rate |
|---|---|---|
| Numeric fact accuracy | 19/20 | 95% (95% CI 76%-99%) |
| Wrong-number rate | 1/20 | 5% |
| No-fact rate | 0/20 | 0% |

## HELD-OUT v2 SUBSET (first blind run)

n = 10 questions (1 table specific, 4 cross company, 3 year comparison, 1 qualitative, 1 graph entity)

### A. Retrieval (chunk evidence, all questions)

| Configuration | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Recall@20 | Hit@1 95% CI | MRR@10 95% CI |
|---|---|---|---|---|---|---|---|
| FAISS | 50% | 90% | 100% | 0.673 | 100% | 24%-76% | 0.46-0.88 |
| BM25 | 40% | 70% | 90% | 0.558 | 100% | 17%-69% | 0.31-0.81 |
| Neo4j | 100% | 100% | 100% | 1.000 | 100% | 72%-100% | 1.00-1.00 |
| FAISS + BM25 | 60% | 100% | 100% | 0.742 | 100% | 31%-83% | 0.54-0.93 |
| FAISS + BM25 + QP | 70% | 100% | 100% | 0.817 | 100% | 40%-89% | 0.62-1.00 |
| FAISS + BM25 + Neo4j | 90% | 100% | 100% | 0.950 | 100% | 60%-98% | 0.85-1.00 |
| Full + CE (MiniLM) | 80% | 90% | 100% | 0.839 | 100% | 49%-94% | 0.60-1.00 |
| Full + CE-fusion (MiniLM) | 100% | 100% | 100% | 1.000 | 100% | 72%-100% | 1.00-1.00 |
| Full + CE-evidence (MiniLM) | 90% | 100% | 100% | 0.950 | 100% | 60%-98% | 0.85-1.00 |

### MRR@10 by category

| Configuration | table_specific (n=1) | cross_company (n=4) | year_comparison (n=3) | qualitative (n=1) | graph_entity (n=1) |
|---|---|---|---|---|---|
| FAISS | 1.000 | 0.307 | 0.833 | 1.000 | 1.000 |
| BM25 | 1.000 | 0.458 | 0.548 | 1.000 | 0.100 |
| Neo4j | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| FAISS + BM25 | 1.000 | 0.646 | 0.833 | 1.000 | 0.333 |
| FAISS + BM25 + QP | 1.000 | 0.833 | 0.833 | 1.000 | 0.333 |
| FAISS + BM25 + Neo4j | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 |
| Full + CE (MiniLM) | 1.000 | 0.786 | 0.750 | 1.000 | 1.000 |
| Full + CE-fusion (MiniLM) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Full + CE-evidence (MiniLM) | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 |

### FAISS + BM25 + Neo4j by company

| Company | n | Hit@1 | MRR@10 |
|---|---|---|---|
| apple | 4 | 100% | 1.000 |
| microsoft | 5 | 80% | 0.900 |
| amazon | 5 | 100% | 1.000 |

### Paired comparison: FAISS + BM25 + Neo4j vs each configuration

| vs | better | same | worse |
|---|---|---|---|
| FAISS | 4 | 6 | 0 |
| BM25 | 6 | 4 | 0 |
| Neo4j | 0 | 9 | 1 |
| FAISS + BM25 | 3 | 7 | 0 |
| FAISS + BM25 + QP | 2 | 8 | 0 |
| Full + CE (MiniLM) | 2 | 7 | 1 |
| Full + CE-fusion (MiniLM) | 0 | 9 | 1 |
| Full + CE-evidence (MiniLM) | 0 | 10 | 0 |

### Cross-encoder effect vs FAISS + BM25 + Neo4j (same candidate pool)

| Reranker | rescued to rank 1 | demoted from rank 1 | moved up | moved down |
|---|---|---|---|---|
| Full + CE (MiniLM) | 1 | 2 | 1 | 2 |
| Full + CE-fusion (MiniLM) | 1 | 0 | 1 | 0 |
| Full + CE-evidence (MiniLM) | 0 | 0 | 0 | 0 |

### LLM-facing numeric evidence (8 numeric questions; first candidates incl. graph facts)

| Configuration | Answer@1 | Answer@3 | figure missing from top 3 |
|---|---|---|---|
| Full + CE (MiniLM) | 75% | 88% | 1/8 |
| Full + CE-fusion (MiniLM) | 100% | 100% | 0/8 |
| Full + CE-evidence (MiniLM) | 62% | 100% | 0/8 |
| FAISS + BM25 + Neo4j | 25% | 100% | 0/8 |

### B. Graph numeric-fact evaluation (8 numeric questions only; 2 qualitative/entity questions not scored)

| Metric | Count | Rate |
|---|---|---|
| Numeric fact accuracy | 8/8 | 100% (95% CI 68%-100%) |
| Wrong-number rate | 0/8 | 0% |
| No-fact rate | 0/8 | 0% |

## Reranker selection

Selected on the tuning split (MRR@10 0.975): **Full + CE-evidence (MiniLM)**. Held-out numbers for all rerankers are reported above; only the selected one is the system's result.
