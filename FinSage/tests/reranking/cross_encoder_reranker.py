"""
FinSage - Cross-Encoder Reranker (POC: "Hybrid Graph-Vector Reranking")

Purpose
-------
Re-order the unified candidate set (FAISS + BM25 + Neo4j) by reading the
question and each candidate TOGETHER, before the LLM sees any evidence.

                         User Query
                             |
             +---------------+---------------+
             v               v               v
           FAISS            BM25            Neo4j
             +---------------+---------------+
                             v
          Candidate fusion (RRF) + de-duplication      hybrid_graph_retriever.py
          ~20 chunks + graph passages (facts, relations, risks)
                             v
                 +-----------------------+
                 |     CROSS-ENCODER     |   this module
                 |  ms-marco-MiniLM-L-6  |
                 +-----------------------+
                             v
               Reranked candidates (top-k)
                             v
           LLM -> numeric verification -> auditable answer   (later stages)

Why a cross-encoder after retrieval
-----------------------------------
FAISS / BM25 / Neo4j score the question and a chunk SEPARATELY (vectors,
term statistics, graph matches). A cross-encoder reads
"[question] [SEP] [candidate]" jointly and outputs one relevance score,
which is far more precise but too slow for 1,604 chunks. So: retrieve
broadly (cheap), rerank a small pool (precise). Recall@20 of the hybrid
retriever is 100% on the held-out benchmark, so the pool contains the
answer; the reranker's job is the ORDER.

Design decisions (from the evaluation)
--------------------------------------
1. Reuse the unified candidates of hybrid_graph_retriever.py; nothing
   is re-retrieved here.
2. Graph passages are reranked together with chunks (POC: merge graph
   paths with BM25 and dense results before cross-encoder reranking).
   Every passage keeps the chunk ids that prove it.
3. Three modes:
       "ce"        order by cross-encoder score only
       "fusion"    reciprocal-rank fusion of the cross-encoder rank and the
                   retrieval rank
       "evidence"  (default) evidence-aware: for numeric questions graph facts
                   come first, then the statement tables they cite, then the
                   rest by cross-encoder score. ms-marco was trained on web
                   passages, not financial tables: in plain "ce" mode it put
                   Amazon capex narrative paragraphs above the cash-flow fact
                   (rank 1 -> 5). Structured numeric evidence must not be
                   outranked by text that only sounds relevant.
   Cross-encoder scores are unbounded relevance scores used for ordering,
   not probabilities.
4. Comparison questions ("Apple vs Microsoft") are re-balanced per
   company AFTER reranking, because the cross-encoder scores each
   candidate on its own and could fill the top-k with one company.
5. The model's 512-token limit covers question + candidate together;
   longer candidates are truncated by the tokenizer (chunks are
   <= ~480 tokens, so only a few lose their tail).

Models
------
    cross-encoder/ms-marco-MiniLM-L-6-v2   default (POC); ~0.15 s per pair on this CPU
    BAAI/bge-reranker-base                 evaluation comparison; ~1 s per pair

Model / mode choices are made on the TUNING split of the benchmark and
then reported once on the held-out split (src/evaluation/retrieval_evaluation.py).

Run from the FinSage root (Neo4j running):

    python src/reranking/cross_encoder_reranker.py --query "What was Apple's net income in fiscal 2025?"
    python src/reranking/cross_encoder_reranker.py --query "Compare Apple and Microsoft net income in 2025" --mode fusion
    python src/reranking/cross_encoder_reranker.py --demo

Use from code:

    from reranking.cross_encoder_reranker import RerankedRetriever
    pipeline = RerankedRetriever.load()
    result = pipeline.retrieve("What was Apple's net income in fiscal 2025?", top_k=10)
    result["reranked"]       # reranked candidates (chunks + graph passages, with citations)
    result["graph_context"]  # structured graph facts for the LLM / verifier
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))

from retrieval.hybrid_retriever import RRF_K, balance_groups  # noqa: E402


# ============================================================
# SETTINGS
# ============================================================

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ALTERNATIVE_MODELS = ["BAAI/bge-reranker-base"]

DEFAULT_MODE = "evidence"      # "ce" | "fusion" | "evidence"; confirmed on the tuning split
MAX_LENGTH = 512               # question + candidate tokens
BATCH_SIZE = 16
DEFAULT_TOP_K = 10

# Fusion weights (reciprocal-rank fusion, scale-free like the retrieval RRF).
CE_WEIGHT = 1.0
RETRIEVAL_WEIGHT = 1.0


# ============================================================
# RERANKER
# ============================================================

class CrossEncoderReranker:
    """
    Scores (question, candidate) pairs with a cross-encoder and re-orders
    candidates. Scores are cached per (question, candidate id).
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None,
                 max_length: int = MAX_LENGTH, batch_size: int = BATCH_SIZE):

        import torch
        from sentence_transformers import CrossEncoder

        torch.set_num_threads(max(1, os.cpu_count() or 1))

        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"[INFO] Loading cross-encoder: {model_name} ({self.device})")
        self.model = CrossEncoder(model_name, max_length=max_length, device=self.device)

        self._cache: dict[tuple[str, str], float] = {}

    @staticmethod
    def candidate_text(candidate: dict) -> str:
        """
        Text the cross-encoder reads. Chunks use their "text" field (context
        header: company | fiscal year | Item | statement, then content).
        Graph passages are already self-contained sentences.
        """

        return candidate.get("text") or candidate.get("content") or ""

    def score(self, question: str, candidates: list[dict]) -> list[float]:
        """
        Cross-encoder relevance score for each candidate (higher = more relevant).
        """

        keys = [(question, c.get("candidate_id") or c.get("chunk_id") or str(i)) for i, c in enumerate(candidates)]
        missing = [i for i, key in enumerate(keys) if key not in self._cache]

        if missing:
            pairs = [(question, self.candidate_text(candidates[i])) for i in missing]
            scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            for i, value in zip(missing, scores):
                self._cache[keys[i]] = float(value)

        return [self._cache[key] for key in keys]

    def rerank(
        self,
        question: str,
        candidates: list[dict],
        top_k: int | None = None,
        mode: str = DEFAULT_MODE,
        analysis: dict | None = None,
    ) -> list[dict]:
        """
        Return candidates re-ordered by the cross-encoder.

        Each returned candidate gains:
            original_rank   rank before reranking (retrieval / RRF order)
            ce_score        cross-encoder relevance score: an unbounded model
                            score for ORDERING, not a probability
            ce_rank         rank by cross-encoder score alone
            evidence_tier   evidence mode only: 0 graph fact, 1 table chunk
                            cited by a graph fact, 2 everything else
            rerank_score    score used for the final order
            rank            final rank (1 = best)

        Modes
            ce        cross-encoder order
            fusion    RRF of cross-encoder rank and retrieval rank
            evidence  numeric questions (graph facts present): graph facts,
                      then the table chunks they cite, then the rest in
                      cross-encoder order. Other questions: cross-encoder order.
                      Structured numeric evidence is never outranked by a
                      generic paragraph that merely "sounds" relevant.
        """

        if mode not in ("ce", "fusion", "evidence"):
            raise ValueError("mode must be 'ce', 'fusion' or 'evidence'")

        if not candidates:
            return []

        items = [dict(c) for c in candidates]

        for position, item in enumerate(items, start=1):
            item["original_rank"] = item.get("rank", position)

        for item, value in zip(items, self.score(question, items)):
            item["ce_score"] = round(value, 4)

        by_ce = sorted(items, key=lambda c: (-c["ce_score"], c["original_rank"]))
        for rank, item in enumerate(by_ce, start=1):
            item["ce_rank"] = rank

        if mode == "evidence":
            ordered = self._evidence_order(items)
        else:
            for item in items:
                if mode == "ce":
                    item["rerank_score"] = item["ce_score"]
                else:
                    item["rerank_score"] = round(
                        CE_WEIGHT / (RRF_K + item["ce_rank"]) + RETRIEVAL_WEIGHT / (RRF_K + item["original_rank"]), 6
                    )
            ordered = sorted(items, key=lambda c: (-c["rerank_score"], c["original_rank"]))

        for rank, item in enumerate(ordered, start=1):
            item["rank"] = rank

        # Comparison questions: keep every company / year represented.
        if analysis and analysis.get("is_comparison"):
            keys = []
            if len(analysis.get("companies", [])) > 1:
                keys.append("company_id")
            if len(analysis.get("filter_years", [])) > 1:
                keys.append("fiscal_year")
            if keys:
                ordered = balance_groups(ordered, keys, len(ordered))

        return ordered[:top_k] if top_k else ordered

    @staticmethod
    def _evidence_order(items: list[dict]) -> list[dict]:
        """
        Evidence-aware ranking for financial questions.

        A question is treated as numeric when the graph matched metric
        facts (graph_fact candidates exist). Then:
            tier 0  graph facts            (graph order: company, metric, year priority)
            tier 1  chunks cited by a fact (the statement tables that contain the value),
                    in RETRIEVAL order, which already puts primary statements first:
                    the cross-encoder ranked Apple's EPS note above its income
                    statement, so it does not reorder numeric tables
            tier 2  all other candidates, in cross-encoder order
        Without graph facts the result is plain cross-encoder order.
        """

        facts = [c for c in items if c.get("candidate_type") == "graph_fact"]

        if not facts:
            for item in items:
                item["evidence_tier"] = 2
                item["rerank_score"] = item["ce_score"]
            return sorted(items, key=lambda c: (-c["ce_score"], c["original_rank"]))

        cited = {chunk_id for fact in facts for chunk_id in fact.get("citations", [])}

        for item in items:
            if item.get("candidate_type") == "graph_fact":
                item["evidence_tier"] = 0
            elif item.get("candidate_type", "").startswith("chunk_") and item.get("chunk_id") in cited:
                item["evidence_tier"] = 1
            else:
                item["evidence_tier"] = 2
            item["rerank_score"] = item["ce_score"]

        return sorted(
            items,
            key=lambda c: (
                c["evidence_tier"],
                c["ce_rank"] if c["evidence_tier"] == 2 else c["original_rank"],
            ),
        )


# ============================================================
# PIPELINE: hybrid graph retrieval -> cross-encoder
# ============================================================

class RerankedRetriever:
    """
    Query -> FAISS + BM25 + Neo4j (unified candidates) -> cross-encoder -> top-k.
    """

    def __init__(self, retriever, reranker: CrossEncoderReranker, mode: str = DEFAULT_MODE):
        self.retriever = retriever          # HybridGraphRetriever
        self.reranker = reranker
        self.mode = mode

    @classmethod
    def load(cls, model_name: str = DEFAULT_MODEL, mode: str = DEFAULT_MODE, retriever=None) -> "RerankedRetriever":
        if retriever is None:
            from hybrid_graph_retriever import HybridGraphRetriever
            retriever = HybridGraphRetriever.load()
        return cls(retriever, CrossEncoderReranker(model_name), mode)

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K, chunk_candidates: int = 20,
                 mode: str | None = None, **filters) -> dict:
        """
        Returns
            candidates      the unified candidates BEFORE reranking
            reranked        top-k AFTER reranking (chunks + graph passages)
            reranked_chunks chunk candidates only, in reranked order
                            (what retrieval metrics are computed on)
            graph_context   structured graph facts for the LLM / verifier
        """

        started = time.perf_counter()

        base = self.retriever.retrieve(question, chunk_candidates=chunk_candidates, **filters)
        retrieval_ms = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        reranked = self.reranker.rerank(
            question, base["candidates"], mode=mode or self.mode, analysis=base["analysis"],
        )
        rerank_ms = (time.perf_counter() - started) * 1000

        chunks = [dict(c) for c in reranked if c["candidate_type"].startswith("chunk_")]
        for rank, chunk in enumerate(chunks, start=1):
            chunk["rank"] = rank

        return {
            "question": question,
            "analysis": base["analysis"],
            "candidates": base["candidates"],
            "reranked": reranked[:top_k],
            "reranked_chunks": chunks,
            "graph_context": base["graph_context"],
            "model": self.reranker.model_name,
            "mode": mode or self.mode,
            "timing_ms": {"retrieval": round(retrieval_ms), "rerank": round(rerank_ms)},
        }


# ============================================================
# CLI
# ============================================================

def describe(candidate: dict) -> str:
    if candidate["candidate_type"].startswith("graph_"):
        return candidate["text"][:70]
    return (candidate.get("table_title") or candidate.get("section") or "")[:70]


def print_before_after(result: dict, limit: int = 10) -> None:

    print()
    print("=" * 100)
    print(f"QUERY: {result['question']}")
    analysis = result["analysis"] or {}
    print(f"filters: {analysis.get('filters_applied')}   model: {result['model']}   mode: {result['mode']}   "
          f"retrieval {result['timing_ms']['retrieval']} ms, rerank {result['timing_ms']['rerank']} ms")
    print("=" * 100)

    print("\nBEFORE RERANKING (hybrid FAISS + BM25 + Neo4j order)")
    for c in result["candidates"][:limit]:
        print(f"  {c['rank']:>2}. {c['candidate_id'][:42]:<42} {c['candidate_type']:<15} {describe(c)}")

    print("\nAFTER RERANKING   (CE score = cross-encoder relevance score: for ordering, not a probability;"
          " T0 graph fact, T1 cited table, T2 other)")
    for c in result["reranked"][:limit]:
        moved = c["original_rank"] - c["rank"]
        arrow = f"(was {c['original_rank']}, {'+' if moved > 0 else ''}{moved})" if moved else "(same)"
        tier = f"T{c['evidence_tier']}" if "evidence_tier" in c else "  "
        print(f"  {c['rank']:>2}. {c['candidate_id'][:42]:<42} {tier} CE score {c['ce_score']:>7.3f}  "
              f"{arrow:<14} {describe(c)}")
        if c["candidate_type"].startswith("graph_") and c.get("citations"):
            print(f"      cites: {', '.join(c['citations'][:3])}")


DEMO_QUESTIONS = [
    "What was Apple's net income in fiscal 2025?",
    "Compare Apple and Microsoft net income in 2025",
    "How much did Amazon spend on property and equipment in 2024?",
    "Which companies did Amazon acquire?",
]


def main():

    parser = argparse.ArgumentParser(description="FinSage cross-encoder reranker")
    parser.add_argument("--query")
    parser.add_argument("--demo", action="store_true", help="run the demo questions")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--mode", choices=["ce", "fusion", "evidence"], default=DEFAULT_MODE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()

    questions = [args.query] if args.query else []
    if args.demo or not questions:
        questions += DEMO_QUESTIONS

    pipeline = RerankedRetriever.load(args.model, args.mode)

    for question in questions:
        print_before_after(pipeline.retrieve(question, top_k=args.top_k), limit=args.top_k)


if __name__ == "__main__":
    main()
