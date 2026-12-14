# FinSage: Auditable Graph-Augmented Retrieval and Agentic Verification for Numerical Question Answering over SEC 10-K Filings

*Draft — results marked "pending" are filled from `data/evaluation/version_comparison.md` after the LLM run.
Verify bibliographic details of all references before submission.*

---

## Abstract

Large language models (LLMs) answer questions about financial reports fluently but unreliably: they misread table
values, confuse fiscal years and scales, and perform arithmetic incorrectly, while presenting the result with the
same confidence as a correct answer. For financial analysis, an answer that cannot be audited is of little use. We
present **FinSage**, a question-answering system over the Form 10-K filings of Apple, Microsoft and Amazon (fiscal
years 2024 and 2025) whose central design goal is *auditability*: every number in an answer is traced to a specific
table cell of a filing and is verified before the answer is shown. FinSage combines (i) structure-aware ingestion of
inline-XBRL filings into text chunks, tables and 8,445 typed numeric facts; (ii) hybrid retrieval over a dense index,
BM25 and a Neo4j financial knowledge graph, fused with reciprocal rank fusion and reordered by an evidence-aware
cross-encoder; (iii) a deterministic calculation engine, so that the LLM never performs arithmetic; (iv) an
evidence pack and prompt that restrict the LLM to verified figures; (v) a numeric verifier that re-checks every
number of the written answer against the filings; and (vi) an agentic layer in which a query planner decomposes
questions into a dependency graph of retrieval, financial, comparison and verification tasks with two verification
gates. On a held-out benchmark, the graph and evidence-aware reranking raise retrieval MRR@10 from 0.626 (dense
only) to 0.960. In a controlled test the verifier accepts all 74 correct answers and detects all 113 injected
numerical errors. The complete agentic system passes 191 of 191 functional use cases, with no unverified figure
reaching an answer and correct refusals for out-of-corpus and out-of-scope questions. A version-by-version
comparison following the system roadmap (Basic RAG to Full FinSage) on RAGAS-style and financial metrics is
reported in Section 6.4.

---

## 1. Introduction

Annual reports (SEC Form 10-K) are the primary source for comparing companies' performance. Their key content is
numerical and tabular: income statements, balance sheets, cash-flow statements and segment tables, typically
reported "in millions" with prior-year comparison columns, fiscal years that end on different dates, and sign
conventions (for example cash outflows in parentheses). Questions such as *"Compare Apple's and Microsoft's revenue
growth between fiscal 2024 and 2025 and explain which company grew faster"* require locating four figures in two
filings per company, computing two growth rates, comparing them, and grounding the explanation in management's
discussion.

Retrieval-augmented generation (RAG) reduces hallucination by conditioning an LLM on retrieved passages, but it
does not by itself guarantee that (a) the correct table and row were retrieved, (b) the figure was read with the
right scale and fiscal year, (c) the arithmetic is correct, or (d) the cited passage actually supports the stated
number. Each of these failure modes produces an answer that *looks* correct.

**FinSage** addresses these failure modes by separating responsibilities: retrieval finds evidence, a
deterministic engine computes, the LLM only writes, and independent verification decides what may be shown. The
contributions of this work are:

1. A structure-preserving ingestion of inline-XBRL 10-K filings into chunks, tables and typed numeric facts with
   cell-level provenance, and a financial knowledge graph (companies, filings, fiscal years, metrics, facts,
   segments, risks, acquisitions, competitors) with provenance on every relation.
2. A hybrid retriever (dense + BM25 + graph, RRF) with an **evidence-aware reranking** mode that keeps graph facts
   and their source tables ahead of cross-encoder-ranked text, which a plain cross-encoder demotes.
3. An **auditable answer contract**: an evidence pack of validated facts and engine-computed calculations, a prompt
   that forbids unlisted numbers and own arithmetic, and a **numeric verifier** that re-checks every number of the
   written answer against the filings with diagnoses (wrong metric, year, company, scale, sign, direction).
4. An **agentic layer** — query planner, orchestrator and retrieval / financial / comparison / verification /
   answer agents — with explicit dataset-scope checks, graph-guided peer comparison, a verification gate before and
   after answer generation, and a retry-then-flag policy.
5. An evaluation methodology with tuning / held-out / blind splits, gold answers taken from filing cells,
   confidence intervals, a controlled verifier test, an end-to-end benchmark, and a version comparison on
   RAGAS-style and financial metrics.

---

## 2. Related work

**Retrieval-augmented generation.** RAG conditions generation on retrieved documents (Lewis et al., 2020). Hybrid
retrieval combining sparse BM25 (Robertson & Zaragoza, 2009) and dense embeddings, fused with reciprocal rank
fusion (Cormack et al., 2009), is a strong baseline; cross-encoder rerankers trained on MS MARCO (Nogueira & Cho,
2019) are commonly added on top.

**Graph-based RAG.** GraphRAG approaches (e.g. Edge et al., 2024) build a knowledge graph from the corpus and
retrieve over entities and relations. FinSage builds its graph deterministically from XBRL facts and verified text
patterns, and uses it primarily for *precise fact lookup with provenance* rather than corpus summarisation.

**Financial and tabular QA.** FinQA (Chen et al., 2021) and TAT-QA (Zhu et al., 2021) established numerical
reasoning over financial reports and hybrid tabular/text contexts, typically generating programs or arithmetic
expressions. FinSage instead keeps arithmetic in a deterministic engine with typed operands and provenance, and adds
post-generation verification of the final text.

**Evaluation of RAG.** RAGAS (Es et al., 2024) defines reference-free metrics including faithfulness, answer
relevancy and context recall, computed with an LLM judge. We implement deterministic variants of these definitions
to score all system versions identically and reproducibly (Section 5.3).

---

## 3. Data

The corpus consists of six Form 10-K filings in inline-XBRL HTML: Apple (fiscal years ending September 2024 and
September 2025), Microsoft (June 2024, June 2025) and Amazon (December 2024, December 2025). Ingestion detects the
23 standard 10-K Items for all filings, extracts 403 tables with titles, headers, units and per-value scale, and
links 6,547 of 8,445 numeric facts to their XBRL concept. Text and tables are chunked section-aware into 1,604
chunks of at most 480 tokens (1,043 text, 561 table chunks). The Neo4j graph has 9,968 nodes and about 47,800
relationships.

**Dataset scope.** Filings also print prior-year comparison columns (e.g. fiscal 2023 inside the fiscal 2024
filing). By default FinSage treats only the fiscal years of the filings themselves (FY2024, FY2025) as in scope; a
fact must be supported by its own fiscal year's filing. Comparison columns can be enabled explicitly.

---

## 4. System

### 4.1 Retrieval

Dense retrieval uses BAAI/bge-small-en-v1.5 embeddings in an exact FAISS inner-product index. BM25 uses a
finance-aware tokenizer with bigrams and synonym expansion. Query processing detects companies, fiscal years and
statement hints and applies filters. The graph retriever maps metric phrases to XBRL concepts and returns facts with
filing, table cell and chunk, plus relations (acquisitions, competitors, subsidiaries, peers, segments) and risks.
The three ranked lists are fused with RRF (k = 60).

A plain cross-encoder (ms-marco-MiniLM-L-6-v2) reduced held-out MRR@10 from 0.923 to 0.726 because it demotes
numeric tables, whose text is not sentence-like. The **evidence-aware mode** orders graph facts first, then the
tables they cite (in retrieval order), then remaining candidates by cross-encoder score.

### 4.2 Numerical reasoning and the calculation engine

A rule-based planner classifies questions as qualitative, lookup or calculation (growth, change, comparison, ratio,
CAGR, series, and derived metrics such as operating margin, return on equity or free cash flow). Facts are fetched
from the graph and validated by seven checks (found, company, fiscal year, metric consistency, consolidated or the
requested segment, and *value appears in its cited chunk*). Calculations use a Decimal engine whose operands carry
provenance; units and scales must agree. Where a filer does not report a line (Amazon has no gross-profit line),
the engine derives it (revenue − cost of sales); where the company reports a metric itself (Amazon's free cash
flow), the reported line is preferred.

### 4.3 Auditable generation

The **evidence pack** contains only validated facts [F#], verified calculations [C#], trimmed passages [E#], gaps,
and the list of allowed numbers. The prompt defines eight rules (grounding, numbers only from the pack, no own
arithmetic, precision and fiscal years, direction words, citations, insufficient-evidence behaviour, style), a
five-step reasoning procedure, and three worked examples about a fictitious company so that no example figure can
leak into real answers. Output is a JSON object with answer, citations and used numbers.

The **numeric verifier** extracts every number from the written answer, infers its company, metric and fiscal year,
and compares it to the authoritative fact or recomputes it from authoritative inputs. Each number is VERIFIED,
MISMATCH (with a diagnosis) or UNVERIFIED; an answer without numbers is never reported as verified. Guards
additionally check that every citation id exists and every number is in the allowed list.

### 4.4 Agentic layer

The **query planner** reuses the reasoning rules and graph analysis to determine the intent (lookup, change,
comparison, comparison of change, derived metric, qualitative, relationship, unanswerable), checks every required
(company, metric, fiscal year) against the extracted facts and the dataset scope, and emits a directed acyclic graph
of tasks, each assigned to an agent. Missing or out-of-scope data becomes a stated gap; no task is created for it.
For peer questions, the peer set is taken from the graph — competitors stated in the filings (COMPETES_WITH, with
evidence chunks) or a curated peer group.

The **orchestrator** validates the plan (agents, actions, dependencies, cycles, gates, scope), executes it level by
level, passes results between agents, skips tasks whose dependencies failed, and enforces two gates:
*verify_evidence* (facts re-validated against filing cells, calculations independently recomputed from verified
inputs only, passages located in their source chunks) and *verify_answer* (numeric verifier and citation guards on
the written answer). Only items with an explicit positive verdict reach the answer agent. A failed answer gate
triggers one regeneration with the failures as feedback; a second failure returns the answer FLAGGED. The response
reports ANSWERED, PARTIAL, INSUFFICIENT or FLAGGED together with the calculation, evidence, sources, verification
and unsupported parts.

---

## 5. Evaluation methodology

### 5.1 Benchmark

The benchmark has 45 questions with gold answers taken directly from filing table cells (single numeric,
table-specific, cross-company, year comparison, qualitative, graph entity), split into **tuning (20)**,
**held-out (15)** and **blind held-out (10)** questions. Tuning questions were used during development; reported
results are held-out unless stated. The end-to-end benchmark adds 8 calculation questions (expected values computed
from the gold cells with plain arithmetic, independently of the system) and 4 unsupported questions (companies or
years outside the corpus) that must be refused.

### 5.2 Retrieval, graph and verifier metrics

Retrieval: Hit@k, MRR@10 and Recall@20 with Wilson and bootstrap 95% confidence intervals and paired
better/same/worse counts. Graph: numeric fact accuracy, wrong-number and no-fact rates. Verifier: a controlled test
with correct answers and injected errors (wrong metric, fiscal year, company, scale ×1000, sign, direction).

### 5.3 Answer-level and version metrics

All versions are scored identically:

- **Faithfulness** — supported answer claims / answer claims; a claim (sentence) is supported when every number in
  it appears in the retrieved context (unit/scale-aware) and its wording is close to a context sentence
  (BGE cosine ≥ 0.55 with numbers, ≥ 0.72 without).
- **Answer relevancy** — cosine similarity of question and answer embeddings (BGE).
- **Context recall** — gold statements (filing values, calculation inputs or gold keywords) present in the
  retrieved context.
- **Numeric accuracy** — verified numerical claims / numerical claims (numeric verifier on the answer text).
- **Citation accuracy** — citations whose cited item exists and supports the sentence it is attached to.
- **Table retrieval accuracy** — numeric questions whose gold table (or a table item of the company containing the
  gold figure) was retrieved.
- **Answer accuracy**, **hallucinated answers** (a stated number contradicted by the filings, or any figure for an
  unsupported question) and **rejection accuracy**.

These faithfulness / relevancy / recall implementations follow the RAGAS definitions but use deterministic tools
instead of an LLM judge; they are reported as *RAGAS-style* metrics.

---

## 6. Results

### 6.1 Retrieval (held-out, n = 25)

| Configuration | Hit@1 | Hit@5 | MRR@10 | MRR@10 95% CI |
|---|---|---|---|---|
| FAISS (dense only) | 44% | 88% | 0.626 | 0.49–0.76 |
| BM25 | 40% | 72% | 0.538 | 0.38–0.70 |
| FAISS + BM25 | 52% | 92% | 0.680 | 0.53–0.81 |
| FAISS + BM25 + query processing | 64% | 96% | 0.774 | 0.65–0.89 |
| Neo4j graph only | 100% | 100% | 1.000 | 1.00–1.00 |
| FAISS + BM25 + Neo4j | 88% | 100% | 0.923 | 0.83–1.00 |
| Full + plain cross-encoder | 60% | 92% | 0.726 | 0.58–0.86 |
| **Full + evidence-aware cross-encoder** | **92%** | **100%** | **0.960** | 0.90–1.00 |

Graph numeric-fact accuracy on the held-out numeric questions is 19/20 (95%; CI 76–99%), with one wrong number and
no missing facts.

### 6.2 Numeric verification (controlled)

The verifier accepted all 74 correct answers (0% false alarms) and detected all 113 answers with injected errors
(100%), with 46/46 unit tests including phrasings observed in real LLM output. This is a controlled benchmark of the
verifier, not a measurement of LLM hallucination rates.

### 6.3 End-to-end question answering

With the offline template writer (no LLM), the auditable pipeline answered 53 of 57 benchmark questions correctly
(93.0%; numeric 36/37, calculations 8/8), with no hallucinated answer and all four unsupported questions refused.
With Groq gpt-oss-120b, all 16 completed tuning questions were correct with every number verified; the held-out run
is *pending* (free-tier token limits). The agentic system passes 191/191 functional use cases (45 agent unit cases
including tampered values, years, filings, calculations and passages; 110 end-to-end questions in different
formats; 36 gold-value checks): 91 answered, 9 partial, 10 correctly refused, 0 flagged, and no unverified figure
in any answer.

### 6.4 Version comparison (POC section 20)

| System | Faithfulness | Context Recall | Answer Relevancy | Numeric Accuracy | Citation Accuracy | Table Retrieval | Answer Accuracy |
|---|---|---|---|---|---|---|---|
| V1 Basic RAG | *pending* | | | | | | |
| V2 Table RAG | | | | | | | |
| V3 GraphRAG | | | | | | | |
| V4 Hybrid GraphRAG | | | | | | | |
| V5 + Verification | | | | | | | |
| V6 Full FinSage | | | | | | | |

*To fill:* `python src/evaluation/version_comparison.py --split heldout` with an LLM provider; copy the table from
`data/evaluation/version_comparison.md`.

---

## 7. Discussion

Three design decisions account for most of the reliability gains observed so far. First, **graph facts with cell
provenance** make numeric retrieval near-exact, but fusing them with text retrieval initially diluted them; ordering
by evidence type rather than by a text cross-encoder recovers the benefit. Second, **removing arithmetic from the
LLM** turns calculation errors into deterministic, testable code. Third, **verification after generation** catches
errors that grounding alone does not prevent; developing it against real LLM output also showed how varied
correct phrasings are (bracketed restatements, "X percentage points higher"), which a verifier must understand to
avoid false alarms.

The agentic layer adds explicit control rather than more model calls: the plan states what is required, what is
missing and what is out of scope before anything is retrieved, and the gates make "verified" a property granted only
by the verifier. This makes partial answers honest (PARTIAL with stated limitations) instead of silently incomplete.

## 8. Limitations

The corpus is small (three companies, two fiscal years), and the benchmark (45 + 12 questions) yields wide
confidence intervals. The planner and graph extraction are rule-based and tuned to 10-K conventions; unusual
phrasings or entities may be missed. Graph relations without filing text (derived subsidiaries, XBRL-dimension
segments) cannot be verified against the filings. The held-out set is no longer blind: three general fixes were
derived from its failures (table-section ranking for label metrics, verifier handling of units written after a
figure and of per-share gaps, and a completeness guard for open change / comparison answers), after which Groq
held-out accuracy is 92% (23/25) with no hallucinated answers and no verifier false alarms; new claims require new
blind questions. Completeness is checked for figures only: a competitor list naming real but unexpected companies was
still accepted. The RAGAS-style metrics are deterministic proxies without an LLM
judge. LLM results depend on the provider; free-tier quotas limited the number of LLM-evaluated questions, and the
version comparison currently pairs only 14 questions across all versions.

## 9. Conclusion

FinSage shows that financial question answering can be made auditable by construction: every displayed figure is
tied to a filing cell, every calculation is deterministic, and every answer passes independent verification or is
explicitly flagged or limited. Future work includes more companies and years, LLM-judged RAGAS metrics alongside the
deterministic ones, and user studies on whether auditability improves analysts' trust and efficiency.

---

## References (verify details before submission)

- Chen, Z. et al. (2021). FinQA: A Dataset of Numerical Reasoning over Financial Data. EMNLP.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. SIGIR.
- Edge, D. et al. (2024). From Local to Global: A Graph RAG Approach to Query-Focused Summarization. arXiv.
- Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated Evaluation of Retrieval Augmented Generation. EACL (demo).
- Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS.
- Nogueira, R., & Cho, K. (2019). Passage Re-ranking with BERT. arXiv.
- Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations and Trends in IR.
- Xiao, S. et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE models). arXiv.
- Zhu, F. et al. (2021). TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance. ACL.
