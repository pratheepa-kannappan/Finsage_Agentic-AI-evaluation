# FinSage end-to-end evaluation

Run: 2026-10-25T13:39:10 | provider `offline` | model `finsage-template-v1` | questions 57 (scored 57)

Gold answers are filing table cells (benchmark.json); calculation targets are computed from those
cells in the evaluator. **Report the held-out rows**: tuning questions were used during development.

| Metric | Value |
|---|---|
| Answer accuracy | 93.0% (53/57) |
| Numeric accuracy | 97.3% (36/37) |
| Calculation accuracy | 100.0% (8/8) |
| Text / graph accuracy | 62.5% (5/8) |
| Evidence recall | 98.1% (52/53) |
| Citation correctness | 98.1% (52/53) |
| Exact gold cell cited | 81.1% (30/37) |
| Hallucinated answers | 0 / 57 |
| Verifier false alarms | 0 |
| Accepted but wrong | 4 |
| Unsupported correctly rejected | 4 / 4 |
| False rejections | 0 |
| Mean latency | 5.47 s (p95 8.04 s) |

## By split

| Group | n | Accuracy | Evidence recall | Citation correct | Hallucinated |
|---|---|---|---|---|---|
| e2e_calculation | 8 | 100.0% (8/8) | 100.0% (8/8) | 100.0% (8/8) | 0 |
| e2e_unsupported | 4 | 100.0% (4/4) | n/a | n/a | 0 |
| heldout_v1 | 15 | 93.3% (14/15) | 93.3% (14/15) | 93.3% (14/15) | 0 |
| heldout_v2 | 10 | 90.0% (9/10) | 100.0% (10/10) | 100.0% (10/10) | 0 |
| tuning | 20 | 90.0% (18/20) | 100.0% (20/20) | 100.0% (20/20) | 0 |

## By category

| Group | n | Accuracy | Evidence recall | Citation correct | Hallucinated |
|---|---|---|---|---|---|
| calculation | 8 | 100.0% (8/8) | 100.0% (8/8) | 100.0% (8/8) | 0 |
| cross_company | 7 | 100.0% (7/7) | 100.0% (7/7) | 100.0% (7/7) | 0 |
| graph_entity | 3 | 33.3% (1/3) | 100.0% (3/3) | 100.0% (3/3) | 0 |
| qualitative | 5 | 80.0% (4/5) | 100.0% (5/5) | 100.0% (5/5) | 0 |
| single_numeric | 21 | 100.0% (21/21) | 100.0% (21/21) | 100.0% (21/21) | 0 |
| table_specific | 4 | 75.0% (3/4) | 75.0% (3/4) | 75.0% (3/4) | 0 |
| unsupported | 4 | 100.0% (4/4) | n/a | n/a | 0 |
| year_comparison | 5 | 100.0% (5/5) | 100.0% (5/5) | 100.0% (5/5) | 0 |

## Decision quality

| Decision | Answers | Correct |
|---|---|---|
| ACCEPT | 53 | 49 |
| INSUFFICIENT | 4 | 4 |

## Incorrect or failed questions

- **T14** (qualitative) How does Amazon describe its competition? - keywords 0/1 (need 1)
- **T20** (graph_entity) Which companies did Amazon acquire? - keywords 1/2 (need 2)
- **H05** (table_specific) How much revenue did Apple's services business generate in 2025? - missing apple FY2025 $109.158B
- **N10** (graph_entity) Which companies does Microsoft identify as competitors? - keywords 1/3 (need 2)
