# FinSage end-to-end evaluation

Run: 2026-10-25T18:43:32 | provider `groq` | model `openai/gpt-oss-120b` | questions 25 (scored 25)

Gold answers are filing table cells (benchmark.json); calculation targets are computed from those
cells in the evaluator. **Report the held-out rows**: tuning questions were used during development.

| Metric | Value |
|---|---|
| Answer accuracy | 92.0% (23/25) |
| Numeric accuracy | 95.0% (19/20) |
| Calculation accuracy | n/a |
| Text / graph accuracy | 80.0% (4/5) |
| Evidence recall | 100.0% (25/25) |
| Citation correctness | 96.0% (24/25) |
| Exact gold cell cited | 80.0% (16/20) |
| Hallucinated answers | 0 / 25 |
| Verifier false alarms | 0 |
| Accepted but wrong | 1 |
| Unsupported correctly rejected | 0 / 0 |
| False rejections | 0 |
| Mean latency | 6.52 s (p95 10.69 s) |

## By split

| Group | n | Accuracy | Evidence recall | Citation correct | Hallucinated |
|---|---|---|---|---|---|
| heldout_v1 | 15 | 100.0% (15/15) | 100.0% (15/15) | 100.0% (15/15) | 0 |
| heldout_v2 | 10 | 80.0% (8/10) | 100.0% (10/10) | 90.0% (9/10) | 0 |

## By category

| Group | n | Accuracy | Evidence recall | Citation correct | Hallucinated |
|---|---|---|---|---|---|
| cross_company | 4 | 100.0% (4/4) | 100.0% (4/4) | 100.0% (4/4) | 0 |
| graph_entity | 2 | 50.0% (1/2) | 100.0% (2/2) | 100.0% (2/2) | 0 |
| qualitative | 3 | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) | 0 |
| single_numeric | 10 | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) | 0 |
| table_specific | 3 | 100.0% (3/3) | 100.0% (3/3) | 100.0% (3/3) | 0 |
| year_comparison | 3 | 66.7% (2/3) | 100.0% (3/3) | 66.7% (2/3) | 0 |

## Decision quality

| Decision | Answers | Correct |
|---|---|---|
| ACCEPT | 24 | 23 |
| FLAG | 1 | 0 |

## Incorrect or failed questions

- **N05** (year_comparison) How did Amazon's operating income change from 2024 to 2025? - missing amazon FY2025 $79.975B; amazon FY2024 $68.593B
- **N10** (graph_entity) Which companies does Microsoft identify as competitors? - keywords 1/3 (need 2)
