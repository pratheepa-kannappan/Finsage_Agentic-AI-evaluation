# FinSage — Auditable GraphRAG for SEC 10-K Financial Question Answering

FinSage answers natural-language questions about the annual reports (Form 10-K) of **Apple, Microsoft and Amazon
for fiscal 2024 and 2025**. Every number in an answer can be traced back to a specific filing table cell, and
every number is **verified before it is shown**.

It combines vector search, keyword search and a Neo4j knowledge graph. A deterministic calculation engine does
all the arithmetic. A numeric verifier checks every figure in the answer, and a set of cooperating agents
decides whether the system can answer, should answer partially, or should refuse.

> **Core principle:** the LLM never retrieves documents and never does arithmetic. It only writes the final prose
> from an *evidence pack* of validated facts, engine-computed calculations and retrieved passages, under strict
> citation and number rules. A second verification gate re-checks every number it writes.

---

## Contents

1. [Why FinSage](#1-why-finsage)
2. [Architecture](#2-architecture)
3. [Dataset](#3-dataset)
4. [Pipeline stages](#4-pipeline-stages)
5. [Results](#5-results)
6. [Screenshots](#6-screenshots)
7. [Installation](#7-installation)
8. [Configuration](#8-configuration)
9. [Building the data](#9-building-the-data)
10. [Usage](#10-usage)
11. [Evaluation](#11-evaluation)
12. [Tests](#12-tests)
13. [Repository structure](#13-repository-structure)
14. [Tech stack](#14-tech-stack)
15. [Known limitations](#15-known-limitations)
16. [Documentation](#16-documentation)

---

## 1. Why FinSage

Plain RAG over financial filings fails in three recurring ways:

| Problem | Example | FinSage's answer |
|---|---|---|
| **Tables are lost** in text chunking | "Net income" retrieved from narrative text, not the income statement | Tables are parsed into structured facts with iXBRL concepts, scale and units |
| **LLMs miscalculate** | Growth rates, margins and CAGR computed incorrectly | A pure `Decimal` calculation engine computes everything; the LLM only quotes results |
| **Hallucinated numbers go unnoticed** | A plausible but wrong figure, wrong year or wrong scale (×1000) | A numeric verifier checks each figure against the evidence and diagnoses the error type |

On top of this, FinSage **refuses** unsupported questions (e.g. Tesla, or fiscal 2015) instead of guessing.

---

## 2. Architecture

```
                               question
                                  │
                                  ▼
                         ┌─────────────────┐
                         │  Query Planner  │  intent, companies, years, metrics,
                         └────────┬────────┘  data-coverage check → task DAG
                                  │
          ┌───────────────────────┼────────────────────────┐
          ▼                       ▼                        ▼
 ┌─────────────────┐   ┌────────────────────┐   ┌────────────────────┐
 │ Retrieval Agent │   │  Financial Agent   │   │  Comparison Agent  │
 │ FAISS + BM25 +  │   │ Decimal calculation│   │ rankings, gaps,    │
 │ Neo4j graph →   │   │ engine (growth,    │   │ growth comparisons │
 │ RRF → evidence- │   │ margins, CAGR,     │   │                    │
 │ aware reranker  │   │ ratios, FCF, …)    │   │                    │
 └────────┬────────┘   └─────────┬──────────┘   └─────────┬──────────┘
          └──────────────────────┼────────────────────────┘
                                 ▼
                   ┌───────────────────────────┐
                   │ Verification Agent—gate 1 │  facts vs filing cells, calculations
                   └─────────────┬─────────────┘  recomputed, passage sources resolved
                                 ▼
                   ┌───────────────────────────┐
                   │       Answer Agent        │  LLM writes from verified evidence only
                   └─────────────┬─────────────┘
                                 ▼
                   ┌───────────────────────────┐
                   │ Verification Agent—gate 2 │  every number re-checked, citations
                   └─────────────┬─────────────┘  resolve; one retry, then FLAG
                                 ▼
        ANSWERED / PARTIAL / INSUFFICIENT / FLAGGED / REJECTED
        + answer, calculation trail, evidence, sources, verification report
```

**Answer statuses**

| Status | Meaning |
|---|---|
| `ANSWERED` | All figures verified against the filings |
| `PARTIAL` | Some data is missing, out of scope or unverifiable, and the answer says so |
| `INSUFFICIENT` | Correct refusal: the corpus cannot support the question (other company, other year) |
| `FLAGGED` | The answer failed verification after one retry; shown together with the failures |
| `REJECTED` | The task plan itself was invalid (bad dependencies, scope violation) |

---

## 3. Dataset

| Company | Filings | Source |
|---|---|---|
| Apple (AAPL) | 10-K FY2024, FY2025 | SEC EDGAR (HTML / inline XBRL) |
| Microsoft (MSFT) | 10-K FY2024, FY2025 | SEC EDGAR (HTML / inline XBRL) |
| Amazon (AMZN) | 10-K FY2024, FY2025 | SEC EDGAR (HTML / inline XBRL) |

Six filings in total, stored under `FinSage/data/raw/<company>/<year>/`. By default the scope is the filing's own
fiscal year; prior-year comparison columns (e.g. FY2023) are out of scope unless
`FINSAGE_INCLUDE_COMPARATIVE_YEARS=1`.

Built artifacts in the repository:

| Artifact | Size / count |
|---|---|
| Section-aware chunks (≤ 480 BGE tokens) | 1,604 chunks |
| Embeddings (`BAAI/bge-small-en-v1.5`) | 1,604 × 384 |
| Knowledge graph (Neo4j) | ~9,968 nodes, ~47.8k relationships |
| Structured facts | per-filing `facts.jsonl` with iXBRL concept, period, scale, unit and table cell |
| Benchmark | 45 questions with gold filing cells + 12 end-to-end questions (calculations and unsupported) |

---

## 4. Pipeline stages

| # | Stage | Module(s) | What it does |
|---|---|---|---|
| 1 | Ingestion | `src/ingestion/document_loader.py`, `pdf_parser.py` | Parses HTML/iXBRL into sections (all 23 10-K Items), paragraphs and raw tables; PDF parser emits the same schema with page numbers |
| 2 | Table extraction | `src/ingestion/table_extractor.py` | Title, headers, rows, units and per-value scale → `tables.json` + `facts.jsonl` linked to iXBRL concepts |
| 3 | Chunking | `src/processing/chunker.py` | Section-aware chunks sized with the real BGE tokenizer |
| 4 | Embeddings | `src/embeddings/embedding.py` | Local `bge-small-en-v1.5` on CPU |
| 5 | Vector store | `src/vectorstore/faiss_store.py` | FAISS `IndexFlatIP` with company/year filters |
| 6 | Keyword search | `src/retrieval/bm25_retriever.py` | Own BM25 with a finance tokenizer, bigrams and synonym expansion |
| 7 | Knowledge graph | `src/graph/entity_extractor.py`, `graph_builder.py`, `graph_retriever.py` | Deterministic entity/relation extraction (XBRL contexts, segments, risks, competitors, acquisitions, subsidiaries) loaded into Neo4j; metric facts with provenance, 2-hop local search |
| 8 | Hybrid retrieval | `src/retrieval/hybrid_retriever.py`, `src/graph/hybrid_graph_retriever.py` | Reciprocal Rank Fusion (k = 60) over FAISS + BM25 + graph, with query rewriting, auto filters and comparison balancing |
| 9 | Reranking | `src/reranking/cross_encoder_reranker.py` | MiniLM cross-encoder, *evidence-aware* mode: graph facts > cited tables > rest |
| 10 | Numerical reasoning | `src/reasoning/calculation_engine.py`, `numerical_reasoning.py` | `Decimal` operations (difference, % change, pp change, CAGR, ratio, margin, share of total, …) and derived metrics (margins, ROE, ROA, current ratio, D/E, FCF, tax rate) with full provenance |
| 11 | Numeric verification | `src/reasoning/numeric_verifier.py` | Extract → normalize → associate → compare each claim; `VERIFIED` / `MISMATCH` / `UNVERIFIED` with diagnoses (scale, sign, period, company, metric, direction) |
| 12 | Generation | `src/generation/` | Evidence pack (`F#` facts, `C#` calculations, `E#` passages, gaps, allowed numbers) → prompt → LLM (Groq / Ollama / Claude / offline template) |
| 13 | Agents | `src/agents/` | Query planner, orchestrator and retrieval / financial / comparison / verification / answer agents (plain Python, no LangChain) |
| 14 | Evaluation | `src/evaluation/` | Retrieval ablation, verifier evaluation, end-to-end evaluation, RAGAS-style metrics, V1–V6 version comparison |
| 15 | UI and dashboards | `src/ui/`, `src/visualization/` | Streamlit app, offline metrics dashboard, thesis figures |

---

## 5. Results

### Retrieval (held-out, 25 questions, MRR@10)

| Configuration | MRR@10 |
|---|---|
| FAISS (dense) | 0.626 |
| BM25 | 0.538 |
| FAISS + BM25 | 0.680 |
| FAISS + BM25 + query processing | 0.774 |
| Full fusion (+ graph) | 0.923 |
| **Full fusion + evidence-aware cross-encoder** | **0.960** |

### Verification and end-to-end

| Measure | Result |
|---|---|
| Graph numeric-fact accuracy (held-out numeric questions) | 19/20 (95%) |
| Numeric verifier, controlled test | 100% of 74 correct answers accepted, 100% of 113 injected errors detected |
| End-to-end, offline template (no LLM) | 53/57 correct, 0 hallucinated, 4/4 unsupported questions rejected |
| End-to-end, Groq `gpt-oss-120b`, held-out | **23/25 (92.0%, 95% CI 75–98%)**, 0 hallucinated, 0 verifier false alarms |
| Agents, offline | 191/191 use cases pass |

### Version comparison (preliminary, 14 paired questions, Groq `gpt-oss-120b`)

| System | Context Recall | Numeric Accuracy | Table Retrieval | Answer Accuracy |
|---|---|---|---|---|
| V1 Basic RAG (FAISS text chunks) | 57.1% | 66.7% | 0.0% | 57.1% |
| V2 Table RAG | 85.7% | 84.6% | 58.3% | 85.7% |
| V3 GraphRAG (FAISS + Neo4j) | 100.0% | 92.3% | 100.0% | 100.0% |
| V4 Hybrid GraphRAG (+ BM25 + cross-encoder) | 100.0% | 91.7% | 100.0% | 100.0% |
| V5 + Verification | 100.0% | 91.7% | 100.0% | 92.9% |
| V6 Full FinSage (agents) | 92.9% | 91.7% | 91.7% | 92.9% |

The full table, including Faithfulness, Answer Relevancy, Citation Accuracy and latency, is in
[`FinSage/data/evaluation/version_comparison.md`](FinSage/data/evaluation/version_comparison.md). The comparison is
still incomplete (43 questions not yet answered by every version, because of the free-tier token limit), so treat it
as indicative.

---

## 6. Screenshots

| Overview | Ask FinSage |
|---|---|
| ![Overview](FinSage/docs/thesis/assets/screens/ui_overview.png) | ![Ask FinSage](FinSage/docs/thesis/assets/screens/ui_ask.png) |

| Companies | Evaluation |
|---|---|
| ![Companies](FinSage/docs/thesis/assets/screens/ui_companies.png) | ![Evaluation](FinSage/docs/thesis/assets/screens/ui_evaluation.png) |

| Knowledge graph | Metrics dashboard |
|---|---|
| ![Graph overview](FinSage/docs/thesis/assets/screens/graph_overview.png) | ![Dashboard](FinSage/docs/thesis/assets/screens/dashboard.png) |

---

## 7. Installation

Tested on **Windows 10, Python 3.11, CPU only** (no GPU needed).

```powershell
git clone https://github.com/pratheepa-kannappan/Finsage.git
cd Finsage
python -m venv venv
.\venv\Scripts\activate
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

`torch` is pinned to 2.5.1 (CPU) because newer builds failed to load with the Visual C++ runtime on the development
machine (`WinError 1114`).

### Neo4j

FinSage uses **Neo4j 5.26 Community** (the portable zip works; no service needed). Start it in its own window and
leave it open:

```powershell
& "$env:USERPROFILE\tools\neo4j-community-5.26.12\bin\neo4j.bat" console
Test-NetConnection localhost -Port 7687 -InformationLevel Quiet     # True = running
```

A `store_lock ... locked by another process` error means Neo4j is **already running**; do not start it twice.

### LLM provider (choose one)

| Provider | Cost | Notes |
|---|---|---|
| `groq` | Free tier (~200k tokens/day) | Default model `openai/gpt-oss-120b`, ~2 s per answer. Key from https://console.groq.com/keys |
| `ollama` | Free, local | `ollama create finsage-qwen -f FinSage/Modelfile` (Qwen 2.5 3B, 8k context). Slow on CPU (~6 min/answer) |
| `claude` | Paid API | Needs `ANTHROPIC_API_KEY` |
| `offline` | Free | Template answers, no LLM; used by all tests |

---

## 8. Configuration

Copy [`.env.example`](.env.example) to `.env` in the repository root and fill it in. `.env` is git-ignored.
**Never commit API keys.**

| Variable | Meaning |
|---|---|
| `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` | Graph database connection |
| `FINSAGE_LLM_PROVIDER` | `groq` · `ollama` · `claude` · `offline` |
| `GROQ_API_KEY`, `FINSAGE_GROQ_MODEL` | Groq key and model |
| `FINSAGE_OLLAMA_MODEL` | Local model name, e.g. `finsage-qwen` |
| `ANTHROPIC_API_KEY`, `FINSAGE_LLM_MODEL` | Claude key and model |
| `FINSAGE_EVAL_MAX_NEW` | Maximum *new* LLM calls per evaluation run (daily quota guard) |
| `FINSAGE_GROQ_DAILY_TOKENS` | Daily token budget shown on the metrics dashboard (default 200000) |
| `FINSAGE_INCLUDE_COMPARATIVE_YEARS` | `1` to allow prior-year comparison columns (default off) |

---

## 9. Building the data

The repository **already contains the built indexes** (processed documents, facts, chunks, embeddings, FAISS,
BM25, graph entities). Rebuild them only if the filings change. The graph must be loaded into your own Neo4j
once (`graph_builder.py`).

Run from the `FinSage` folder, in this order:

```powershell
cd FinSage
python src\ingestion\document_loader.py          # HTML/iXBRL -> data/processed/<company>/<year>/document.json
python src\ingestion\table_extractor.py          # tables -> data/tables/.../tables.json + facts.jsonl
python src\processing\chunker.py                 # section-aware chunks (<= 480 BGE tokens)
python src\embeddings\embedding.py               # BAAI/bge-small-en-v1.5 vectors
python src\vectorstore\faiss_store.py --build    # FAISS index
python src\retrieval\bm25_retriever.py --build   # BM25 index
python src\graph\entity_extractor.py             # deterministic entities + relations
python src\graph\graph_builder.py                # load Neo4j (required once on a new machine)
python src\evaluation\build_benchmark.py         # 45-question benchmark with gold filing cells
```

---

## 10. Usage

### Command line

```powershell
cd FinSage

# Full FinSage (agents)
python src\agents\agent_orchestrator.py --question 'Compare Apple''s and Microsoft''s revenue growth between fiscal 2024 and 2025'
python src\agents\agent_orchestrator.py --question '...' --provider offline     # no API call
python src\agents\agent_orchestrator.py --question '...' --dry-run              # show the task plan only

# Auditable pipeline (without agents)
python src\generation\answer_generation.py --question 'What was Amazon''s operating margin in 2025?'
```

**PowerShell tip:** put the question in single quotes and double any apostrophe (`Apple''s`). Double quotes
expand `$391` into an empty string.

### Example questions

- *What was Apple's net income in fiscal 2025?* (lookup)
- *How did Microsoft's operating income change from 2024 to 2025?* (change, with base figures)
- *Compare Apple's and Microsoft's revenue growth between fiscal 2024 and 2025* (comparison of change)
- *What was Amazon's free cash flow in 2025?* (derived metric)
- *Which companies does Microsoft name as competitors?* (graph relationship)
- *What was Tesla's revenue in 2025?* → `INSUFFICIENT` (correct refusal)

### Streamlit UI

```powershell
cd FinSage
streamlit run src\ui\app.py
```

Tabs: **Overview** (corpus statistics, KPI tiles, agent pipeline, income waterfall), **Ask FinSage** (answer,
calculation, evidence, sources, verification, plan and agent trace), **Companies** and **Evaluation** (retrieval
MRR, verifier results, V1–V6 heatmap). Choose the `agents` or `pipeline` engine in the sidebar.

---

## 11. Evaluation

| Script | Measures | Output |
|---|---|---|
| `src/evaluation/retrieval_evaluation.py` | Retrieval ablation: Hit@k, MRR@10, Recall@20, Wilson/bootstrap CIs, paired win/tie/loss, graph fact accuracy | `data/evaluation/retrieval_report.md` |
| `src/evaluation/compare_reranking.py` | Plain vs evidence-aware cross-encoder | `data/evaluation/reranking_comparison.md` |
| `src/evaluation/verification_evaluation.py` | Numeric verifier on correct and error-injected answers | `data/evaluation/verification_results.json` |
| `src/evaluation/end_to_end_evaluation.py` | Full system on 57 questions: accuracy, citations, hallucination, rejection, latency per stage | `data/evaluation/end_to_end_report_<provider>.md` |
| `src/evaluation/version_comparison.py` | V1 Basic RAG → V6 Full FinSage on Faithfulness, Context Recall, Answer Relevancy, Numeric/Citation/Table accuracy | `data/evaluation/version_comparison.md` |

```powershell
python src\evaluation\end_to_end_evaluation.py --split heldout
python src\evaluation\version_comparison.py --split heldout
python src\evaluation\version_comparison.py --replay-only        # re-score cached answers, 0 tokens
```

- LLM answers are cached by exact prompt in `data/evaluation/end_to_end_cache/`, so interrupted runs resume and
  re-scoring is free.
- Faithfulness, Context Recall and Answer Relevancy are **RAGAS-style deterministic** implementations
  (`src/evaluation/ragas_metrics.py`): no LLM judge and no LangChain.
- The benchmark has a *tuning* split (20) and a *held-out* split (25). **Do not tune on held-out questions.**

### Metrics dashboard and thesis figures

```powershell
python src\visualization\collect_metrics.py            # gather numbers (--no-live without Neo4j)
python src\visualization\build_dashboard.py --open     # offline HTML: data/visualization/metrics_dashboard.html
python src\visualization\thesis_figures.py             # print-ready PDF/PNG figures + LaTeX blocks
```

---

## 12. Tests

All suites use the offline LLM provider, so **no API tokens are used**. Neo4j must be running.

```powershell
cd FinSage
.\run_tests.ps1            # everything
.\run_tests.ps1 -Quick     # skip the slow end-to-end agent and UI suites
```

| Suite | Cases |
|---|---|
| `tests/test_calculation_engine.py` | 17 |
| `src/reasoning/numeric_verifier.py --test` | 54 |
| `tests/test_answer_guards.py` | 8 |
| `tests/test_query_planner.py` | 100 question formats |
| `tests/test_agent_orchestrator.py` | 13 coordination rules |
| `tests/test_agents.py` | 191 (agent units incl. tampering, end-to-end, gold values) |
| `tests/test_ui.py` | headless Streamlit (both engines, all statuses) |

---

## 13. Repository structure

```
.
├── README.md                 this file
├── requirements.txt
├── .env.example              configuration template (copy to .env)
├── document/                 POC document, review slides, procedure
├── FinSage-Org.docx / .pdf   project write-up
└── FinSage/
    ├── README.md             developer notes
    ├── run_tests.ps1         test runner
    ├── Modelfile             Ollama model definition (Qwen 2.5 3B)
    ├── .streamlit/           UI theme
    ├── data/
    │   ├── raw/              SEC 10-K filings (HTML / iXBRL)
    │   ├── processed/        document.json + chunks.json per filing
    │   ├── tables/           tables.json + facts.jsonl per filing
    │   ├── embeddings/       BGE vectors + metadata
    │   ├── vectorstore/      FAISS index
    │   ├── bm25/             BM25 index
    │   ├── graph/            extracted entities and relations
    │   ├── evaluation/       benchmark, reports, LLM replay cache
    │   └── visualization/    metrics.json, dashboard, figures
    ├── src/
    │   ├── ingestion/        document_loader, table_extractor, pdf_parser
    │   ├── processing/       chunker
    │   ├── embeddings/       embedding
    │   ├── vectorstore/      faiss_store
    │   ├── retrieval/        bm25_retriever, hybrid_retriever
    │   ├── graph/            entity_extractor, graph_builder, graph_retriever, hybrid_graph_retriever, graph_visualizer
    │   ├── reranking/        cross_encoder_reranker
    │   ├── reasoning/        calculation_engine, numerical_reasoning, numeric_verifier
    │   ├── generation/       evidence_formatter, prompt_builder, llm_client, answer_generation
    │   ├── agents/           query_planner, agent_orchestrator, retrieval/financial/comparison/verification/answer agents
    │   ├── evaluation/       benchmark, retrieval/verification/end-to-end evaluation, ragas_metrics, version_comparison
    │   ├── visualization/    collect_metrics, build_dashboard, thesis_figures
    │   └── ui/               Streamlit app, service, charts, theme
    ├── tests/                engine, guards, planner, orchestrator, agents, UI
    └── docs/
        ├── FinSage_Project_Documentation.pdf
        ├── paper/            paper draft
        └── thesis/           Dissertation-I report + build scripts
```

---

## 14. Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Parsing | BeautifulSoup4, lxml, pdfplumber |
| Embeddings and reranking | sentence-transformers (`BAAI/bge-small-en-v1.5`, MiniLM cross-encoder), PyTorch 2.5.1 CPU |
| Vector search | FAISS (CPU) |
| Keyword search | Custom BM25 with a finance tokenizer |
| Knowledge graph | Neo4j 5.26 Community, `neo4j` Python driver |
| LLMs | Groq (`openai/gpt-oss-120b`), Ollama (Qwen 2.5 3B), Anthropic Claude (optional), via `httpx` |
| Numbers | Python `Decimal` calculation engine |
| UI and charts | Streamlit, Plotly, pandas, matplotlib |
| Orchestration | Plain Python agents (no LangChain) |

---

## 15. Known limitations

- **Small corpus:** three companies, two fiscal years. Prior-year comparison columns are out of scope by default.
- **Held-out set is no longer blind:** three general fixes (2026-10-25) came from held-out failures. New claims need
  new blind questions.
- **List completeness is not checked:** one competitor-list answer (N10) named real competitors from the filing,
  but not the expected ones, and was accepted.
- **Unverifiable graph edges:** derived or curated subsidiaries and XBRL-dimension segments have no supporting filing
  text, so such answers are `PARTIAL`.
- **Rule-based planner and extraction:** tuned to 10-K conventions; unusual phrasings or layouts may be missed.
- **Small benchmark:** 25 held-out questions (95% CI 75–98%), so differences between configurations are indicative,
  not statistically significant.
- **Free-tier limits:** Groq allows ~30 evaluation questions per day; the local Qwen 3B model is slow on CPU.
- **RAGAS-style metrics** are deterministic proxies of the RAGAS definitions, not LLM-judged scores.

---

## 16. Documentation

- [`FinSage/README.md`](FinSage/README.md): developer notes
- [`FinSage/docs/FinSage_Project_Documentation.pdf`](FinSage/docs/FinSage_Project_Documentation.pdf): full project documentation
- [`FinSage/docs/paper/`](FinSage/docs/paper/): research paper draft
- [`FinSage/docs/thesis/`](FinSage/docs/thesis/): Dissertation-I report and the scripts that build it
- [`document/`](document/): proof-of-concept document and review presentation

---

*SEC filings are public documents obtained from SEC EDGAR. FinSage is an academic project and does not provide
investment advice.*
