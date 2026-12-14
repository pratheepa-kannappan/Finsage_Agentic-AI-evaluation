"""
FinSage - Hybrid Graph Retriever (POC: "Hybrid Graph-Vector Reranking", stage before the cross-encoder)

Purpose
-------
One entry point that merges the three retrieval signals into a single
UNIFIED CANDIDATE SET for the cross-encoder, and an ablation study that
shows experimentally what each signal contributes.

                         Query
                           |
          +----------------+----------------+
          v                v                v
        FAISS             BM25            Neo4j
     dense search      keyword search    graph facts / paths
          |                |                |
          +----------------+----------------+
                           v
              Candidate fusion (Reciprocal Rank Fusion)
                           v
                  Unified candidates
        chunks (text / table)  +  graph passages (facts, relations, risks)
                           v
             Cross-Encoder reranking   (next stage)
                           v
                 LLM -> numeric verification -> auditable answer

Why graph passages are candidates too
-------------------------------------
The POC specification merges "graph traversal context paths with BM25
and dense vector results before Cross-Encoder reranking". A graph fact
such as

    Apple Inc. | Net income | fiscal year 2025 | 112,010 USD millions |
    income statement, cell T23:R16C0 | evidence chunk apple-2025-table-0015

is short, exact and already carries its citation, so the reranker can
put it next to the chunk it came from. Every graph passage keeps the
chunk ids that support it, so the final answer always cites filing text.

What this module reuses (no duplicated logic)
---------------------------------------------
    retrieval/hybrid_retriever.py   FAISS + BM25 + graph list, RRF, filters,
                                    statement hints, comparison balancing
    graph/graph_retriever.py        Neo4j facts / relations / risks / paths

Evaluation
----------
    python src/evaluation/build_benchmark.py        # 45-question benchmark, gold from facts
    python src/evaluation/retrieval_evaluation.py   # 6-configuration ablation
    (or: python src/graph/hybrid_graph_retriever.py --evaluate)

Run from the FinSage root (Neo4j running for the graph configurations):

    python src/graph/hybrid_graph_retriever.py --evaluate
    python src/graph/hybrid_graph_retriever.py --query "Compare Apple and Microsoft net income in 2025"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))

from retrieval.hybrid_retriever import RRF_K, HybridRetriever  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"

DEFAULT_CHUNK_CANDIDATES = 20     # chunks handed to the cross-encoder
DEFAULT_GRAPH_PASSAGES = 10       # graph passages handed to the cross-encoder
GRAPH_PASSAGE_WEIGHT = 1.0        # RRF weight of the graph-passage list


# ============================================================
# GRAPH CONTEXT -> TEXT PASSAGES
# ============================================================

STATEMENT_NAMES = {
    "income_statement": "income statement",
    "balance_sheet": "balance sheet",
    "cash_flow": "cash flow statement",
    "comprehensive_income": "statement of comprehensive income",
    "stockholders_equity": "statement of stockholders' equity",
    "segment": "segment table",
    "financial_note": "notes to financial statements",
    "mdna": "MD&A table",
}


def graph_passages(context: dict | None, limit: int = DEFAULT_GRAPH_PASSAGES) -> list[dict]:
    """
    Turn Neo4j results into short, self-contained passages that a
    cross-encoder can score against the question. Each passage keeps
    the chunk ids that prove it.
    """

    if not context:
        return []

    passages: list[dict] = []

    for fact in context.get("facts", []):
        dims = f" [{', '.join(fact['dimensions'])}]" if fact.get("dimensions") else ""
        statement = STATEMENT_NAMES.get(fact.get("statement_type"), fact.get("statement_type") or "table")
        cell = fact["cells"][0] if fact.get("cells") else "?"
        text = (
            f"{fact['company']} | {fact['metric']}{dims} | fiscal year {fact['period_year']} | "
            f"{fact['raw']} {fact.get('unit') or ''} | reported as \"{fact.get('label')}\" in the {statement}, "
            f"cell {cell}, filing {fact.get('filing_id')}"
        )
        passages.append(
            {
                "candidate_type": "graph_fact",
                "candidate_id": f"fact:{fact['fact_id']}",
                "company_id": fact["company_id"],
                "fiscal_year": fact.get("filing_year"),
                "period_year": fact["period_year"],
                "text": text,
                "content": text,
                "value": fact.get("value"),
                "value_scaled": fact.get("value_scaled"),
                "raw": fact["raw"],
                "unit": fact.get("unit"),
                "metric": fact["metric"],
                "cells": fact.get("cells") or [],
                "citations": fact.get("chunk_ids") or [],
                "graph_path": fact["path"],
            }
        )

    for relation in context.get("relations", []):
        text = relation["path"] + (f". Evidence: {relation['evidence']}" if relation.get("evidence") else "")
        passages.append(
            {
                "candidate_type": "graph_relation",
                "candidate_id": f"rel:{relation['relation']}:{relation['source']}:{relation['target']}",
                "text": text,
                "content": text,
                "relation": relation["relation"],
                "citations": relation.get("chunk_ids") or [],
                "graph_path": relation["path"],
            }
        )

    for risk in context.get("risks", []):
        text = (
            f"{risk['company_id']} risk factor: {risk['title']}"
            + (f" | category: {risk['category']}" if risk.get("category") else "")
            + f" | topics: {', '.join(risk.get('topics', [])[:4])} | {risk.get('match', '')}"
        )
        passages.append(
            {
                "candidate_type": "graph_risk",
                "candidate_id": f"risk:{risk['risk_key']}",
                "company_id": risk["company_id"],
                "text": text,
                "content": text,
                "citations": risk.get("chunk_ids") or [],
                "graph_path": risk["path"],
            }
        )

    for rank, passage in enumerate(passages[:limit], start=1):
        passage["graph_rank"] = rank

    return passages[:limit]


# ============================================================
# HYBRID GRAPH RETRIEVER
# ============================================================

class HybridGraphRetriever:
    """
    FAISS + BM25 + Neo4j -> unified candidate set for reranking.
    """

    def __init__(self, hybrid: HybridRetriever):
        self.hybrid = hybrid

    @classmethod
    def load(cls) -> "HybridGraphRetriever":
        return cls(HybridRetriever.load(use_graph=True))

    @property
    def graph_available(self) -> bool:
        return self.hybrid.graph is not None

    def retrieve(
        self,
        question: str,
        chunk_candidates: int = DEFAULT_CHUNK_CANDIDATES,
        graph_candidates: int = DEFAULT_GRAPH_PASSAGES,
        **filters,
    ) -> dict:
        """
        Unified candidates for the cross-encoder.

        Returns
            candidates     chunks + graph passages, in fused order
                           (rrf_score; the reranker will re-order them)
            graph_context  structured facts / aligned comparison /
                           relations / risks for the LLM and verifier
            analysis       detected companies, years, metrics, intents
        """

        started = time.perf_counter()

        chunks = self.hybrid.search(question, top_k=chunk_candidates, **filters)
        context = self.hybrid.last_graph_context

        candidates: list[dict] = []

        for chunk in chunks:
            candidates.append(
                {
                    "candidate_type": f"chunk_{chunk.get('chunk_type') or 'text'}",
                    "candidate_id": chunk["chunk_id"],
                    "chunk_id": chunk["chunk_id"],
                    "company_id": chunk.get("company_id"),
                    "fiscal_year": chunk.get("fiscal_year"),
                    "item": chunk.get("item"),
                    "section": chunk.get("section"),
                    "statement_type": chunk.get("statement_type"),
                    "table_title": chunk.get("table_title"),
                    "text": chunk.get("text") or chunk.get("content"),
                    "content": chunk.get("content"),
                    "citations": [chunk["chunk_id"]],
                    "rrf_score": chunk["rrf_score"],
                    "sources": chunk.get("retrievers", {}),
                    "graph_evidence": chunk.get("graph_evidence"),
                }
            )

        # A graph passage ranks just ahead of the best chunk it cites
        # (fact next to its evidence). Passages whose evidence is not in
        # the pool get a plain RRF score from their graph rank.
        chunk_scores = {c["chunk_id"]: c["rrf_score"] for c in candidates}

        for passage in graph_passages(context, graph_candidates):
            cited = [chunk_scores[cid] for cid in passage["citations"] if cid in chunk_scores]
            base = GRAPH_PASSAGE_WEIGHT / (RRF_K + passage["graph_rank"])
            passage["rrf_score"] = round(max(cited) + 1e-6 if cited else base, 6)
            passage["sources"] = {"graph_paths": {"rank": passage["graph_rank"]}}
            candidates.append(passage)

        candidates.sort(key=lambda c: -c["rrf_score"])

        for rank, candidate in enumerate(candidates, start=1):
            candidate["rank"] = rank

        analysis = chunks[0]["query_analysis"] if chunks else {}

        return {
            "question": question,
            "analysis": analysis,
            "candidates": candidates,
            "graph_context": context,
            "counts": {
                "chunks": len(chunks),
                "graph_passages": sum(1 for c in candidates if c["candidate_type"].startswith("graph_")),
            },
            "elapsed_ms": round((time.perf_counter() - started) * 1000),
        }


# ============================================================
# EVALUATION
# ============================================================

def evaluate(retriever: "HybridGraphRetriever") -> dict:
    """
    The ablation lives in src/evaluation/retrieval_evaluation.py and runs
    on the 45-question benchmark (data/evaluation/benchmark.json).
    """

    from evaluation.retrieval_evaluation import evaluate as run_evaluation

    return run_evaluation(retriever.hybrid)


# ============================================================
# CLI
# ============================================================

def print_candidates(result: dict, limit: int = 12) -> None:

    analysis = result["analysis"]
    print(f"\nQ: {result['question']}")
    if analysis:
        print(f"   filters: {analysis.get('filters_applied')}   lists: {', '.join(analysis.get('lists', []))}")
    print(f"   {result['counts']['chunks']} chunks + {result['counts']['graph_passages']} graph passages "
          f"({result['elapsed_ms']} ms)")

    for c in result["candidates"][:limit]:
        label = c.get("table_title") or c.get("section") or ""
        sources = " ".join(f"{name}#{info['rank']}" for name, info in c.get("sources", {}).items())
        print(f"  {c['rank']:>2}. {c['rrf_score']:.4f}  {c['candidate_type']:<15} {c['candidate_id'][:40]:<40} {sources}")
        if c["candidate_type"].startswith("graph_"):
            print(f"        {c['text'][:150]}")
            print(f"        cites: {', '.join(c['citations'][:3])}")
        elif label:
            print(f"        {label[:90]}")

    aligned = (result.get("graph_context") or {}).get("aligned")
    if aligned and len(analysis.get("companies", [])) > 1:
        print(f"   Aligned for comparison: {aligned}")


def main():

    parser = argparse.ArgumentParser(description="FinSage hybrid graph retriever (FAISS + BM25 + Neo4j)")
    parser.add_argument("--query")
    parser.add_argument("--candidates", type=int, default=DEFAULT_CHUNK_CANDIDATES)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if not args.query:
        args.evaluate = True

    print()
    print("=" * 78)
    print("FinSage - HYBRID GRAPH RETRIEVER (FAISS + BM25 + Neo4j)")
    print("=" * 78)

    retriever = HybridGraphRetriever.load()

    if args.query:
        print_candidates(retriever.retrieve(args.query, chunk_candidates=args.candidates))

    if args.evaluate:
        evaluate(retriever)


if __name__ == "__main__":
    main()
