# FinSage version comparison (POC section 20)

Run 2026-10-25T14:17:59 | LLM `groq` / `openai/gpt-oss-120b` | split `all` | paired questions: 14

Same questions, same LLM and same metrics for every version. Faithfulness / Context Recall / Answer Relevancy are RAGAS-style deterministic metrics (src/evaluation/ragas_metrics.py).

| System | n | Faithfulness | Context Recall | Answer Relevancy | Numeric Accuracy | Citation Accuracy | Table Retrieval | Answer Accuracy | Hallucinated | Rejection | Latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| V1 Basic RAG | 14 | 100.0% | 57.1% | 0.703 | 66.7% (9) | n/a (0) | 0.0% | 57.1% | 0 | n/a | 1.5 s |
| V2 Table RAG | 14 | 100.0% | 85.7% | 0.736 | 84.6% (13) | n/a (0) | 58.3% | 85.7% | 0 | n/a | 1.5 s |
| V3 GraphRAG | 14 | 100.0% | 100.0% | 0.812 | 92.3% (13) | 100.0% (8) | 100.0% | 100.0% | 0 | n/a | 2.0 s |
| V4 Hybrid GraphRAG | 14 | 100.0% | 100.0% | 0.790 | 91.7% (12) | n/a (0) | 100.0% | 100.0% | 0 | n/a | 5.4 s |
| V5 + Verification | 14 | 100.0% | 100.0% | 0.835 | 91.7% (12) | 100.0% (22) | 100.0% | 92.9% | 1 | n/a | 3.4 s |
| V6 Full FinSage | 14 | 100.0% | 92.9% | 0.838 | 91.7% (12) | 100.0% (22) | 91.7% | 92.9% | 1 | n/a | 2.9 s |

**Incomplete:** 43 question(s) not answered by every version (cap / limit) - run again to complete
