"""
FinSage - Hybrid Retriever (Stage 9: FAISS + BM25 with RRF)

Purpose
-------
Search the dense (FAISS) and keyword (BM25) indexes with the same
question and fuse their rankings into one evidence list.

                         Query
                           |
                    query analysis
          (companies, years, financial-statement hint)
                           |
          +----------------+----------------+
          v                                 v
        FAISS                             BM25
     semantic search                  keyword search
     top candidate_k                  top candidate_k
          |                                 |
          +---------- (optional) -----------+
          |   same two searches on a query  |
          |   rewritten in filing language  |
          +----------------+----------------+
                           v
            Reciprocal Rank Fusion (RRF)
                           v
                     Hybrid top-k

Why RRF
-------
FAISS returns cosine similarities (~0.7-0.9); BM25 returns unbounded
scores (~5-25). Adding them would let one scale dominate. RRF uses only
each chunk's RANK in each list:

    rrf(chunk) = sum over lists  weight / (RRF_K + rank)

A chunk ranked high by both retrievers beats one ranked high by only
one. RRF_K = 60 is the standard constant (Cormack et al., 2009).

Query analysis (all optional, on by default)
--------------------------------------------
1. Company filter   "Apple", "AAPL", "Microsoft", "MSFT", "Amazon",
                    "AMZN" -> restrict to those filings. Company names
                    in a question are unambiguous, so this is a hard
                    filter.
2. Year filter      "2025", "fiscal 2025", "FY25" -> restrict to that
                    filing year when such a filing exists. Years with
                    no filing (e.g. 2023, which appears only as a
                    comparative column) are not filtered.
3. Statement hint   Questions about a line item ("net income",
                    "total revenue", "total assets", "capex") get a
                    second query in filing language ("consolidated
                    statements of operations net income"). Stage 5
                    showed dense search ranked Apple's income statement
                    #24 for "net income" but #2 with statement wording.
4. Balancing        Questions naming several companies or years
                    (comparisons) get results interleaved per group so
                    one company cannot crowd out the other.

Results keep the FAISS / BM25 result fields plus:
    rrf_score, retrievers {faiss: {rank, score}, bm25: {...}, ...},
    matched_terms (from BM25), query_analysis

Run from the FinSage root:

    python src/retrieval/hybrid_retriever.py                 # evaluation
    python src/retrieval/hybrid_retriever.py --query "What was Apple's net income in fiscal 2025?"
    python src/retrieval/hybrid_retriever.py --query "Compare Apple and Microsoft revenue in 2025" --top-k 8

Use from code:

    from retrieval.hybrid_retriever import HybridRetriever
    hybrid = HybridRetriever.load()
    results = hybrid.search("What was Apple's net income in fiscal 2025?", top_k=10)
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from retrieval.bm25_retriever import BM25Retriever  # noqa: E402
from vectorstore.faiss_store import FinSageVectorStore  # noqa: E402


# ============================================================
# SETTINGS
# ============================================================

RRF_K = 60                 # standard RRF constant
CANDIDATE_K = 50           # candidates taken from each retriever
DEFAULT_TOP_K = 10

# Weight of each ranked list in the fusion.
LIST_WEIGHTS = {
    "faiss": 1.0,
    "bm25": 1.0,
    "faiss_hint": 1.0,     # rewritten query (statement wording)
    "bm25_hint": 1.0,
    "graph": 1.0,          # Neo4j: evidence chunks of matched facts / relations / risks
}

COMPANY_ALIASES = {
    "apple": ["apple", "aapl"],
    "microsoft": ["microsoft", "msft"],
    "amazon": ["amazon", "amzn", "amazon.com", "aws", "amazon web services"],
}

# Line items -> wording used in the statement that reports them.
STATEMENT_HINTS = [
    (r"\bnet (income|earnings|loss)\b|\bprofit\b", "consolidated statements of operations income statement net income"),
    (r"\b(total )?(revenue|net sales|sales)\b", "consolidated statements of operations income statement total net sales revenue"),
    (r"\boperating income\b|\boperating profit\b", "consolidated statements of operations income statement operating income"),
    (r"\bgross (margin|profit)\b", "consolidated statements of operations gross margin"),
    (r"\b(eps|earnings per share|diluted|basic)\b", "consolidated statements of operations earnings per share diluted basic"),
    (r"\bresearch and development\b|\br&d\b", "consolidated statements of operations research and development operating expenses"),
    (r"\btotal (assets|liabilities)\b|\b(shareholders|stockholders)['’]? equity\b|\bbalance sheet\b",
     "consolidated balance sheets total assets total liabilities equity"),
    (r"\bcash and cash equivalents\b|\binventor(y|ies)\b|\baccounts receivable\b",
     "consolidated balance sheets current assets"),
    (r"\b(capex|capital expenditures?)\b|\b(purchases?|spen[dt]|spending)\b.*\bproperty and equipment\b",
     "consolidated statements of cash flows purchases of property and equipment investing activities"),
    (r"\boperating cash flow\b|\bcash (generated|provided) by operating\b|\bfree cash flow\b",
     "consolidated statements of cash flows operating activities"),
    (r"\b(buyback|repurchase)", "repurchase of common stock financing activities"),
    (r"\bdividend", "dividends declared per share financing activities"),
]


# ============================================================
# QUERY ANALYSIS
# ============================================================

def analyze_query(question: str, available_years: set[int]) -> dict:
    """
    Detect companies, filing years and a statement hint in a question.
    """

    lowered = question.lower()

    companies = [
        company
        for company, aliases in COMPANY_ALIASES.items()
        if any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases)
    ]

    years: list[int] = []

    for match in re.finditer(r"\b(?:fy\s?)?((?:19|20)\d{2})\b|\bfy\s?'?(\d{2})\b", lowered):
        year = int(match.group(1)) if match.group(1) else 2000 + int(match.group(2))
        if year not in years:
            years.append(year)

    filter_years = [y for y in years if y in available_years]

    hint = None
    for pattern, wording in STATEMENT_HINTS:
        if re.search(pattern, lowered):
            hint = wording
            break

    return {
        "companies": companies,
        "years_mentioned": years,
        "filter_years": filter_years,
        "statement_hint": hint,
        "is_comparison": len(companies) > 1 or len(filter_years) > 1,
    }


# ============================================================
# FUSION
# ============================================================

def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[dict]],
    weights: dict[str, float],
    rrf_k: int = RRF_K,
) -> list[dict]:
    """
    Fuse ranked result lists by chunk_id.

    Each input result needs "chunk_id" and "rank". The fused result
    keeps the first full record seen for a chunk and records the rank
    and score it received from every list.
    """

    fused: dict[str, dict] = {}

    for list_name, results in ranked_lists.items():

        weight = weights.get(list_name, 1.0)

        for result in results:

            chunk_id = result["chunk_id"]

            if chunk_id not in fused:
                record = {k: v for k, v in result.items() if k not in ("rank", "score", "bm25_id", "faiss_id")}
                record["rrf_score"] = 0.0
                record["retrievers"] = {}
                record["matched_terms"] = result.get("matched_terms", [])
                fused[chunk_id] = record

            entry = fused[chunk_id]
            entry["rrf_score"] += weight / (rrf_k + result["rank"])
            entry["retrievers"][list_name] = {"rank": result["rank"], "score": result["score"]}

            if result.get("matched_terms") and not entry["matched_terms"]:
                entry["matched_terms"] = result["matched_terms"]

            if result.get("graph_evidence"):
                entry["graph_evidence"] = result["graph_evidence"]

    ordered = sorted(
        fused.values(),
        key=lambda r: (-r["rrf_score"], min(v["rank"] for v in r["retrievers"].values())),
    )

    for rank, record in enumerate(ordered, start=1):
        record["rank"] = rank
        record["rrf_score"] = round(record["rrf_score"], 6)

    return ordered


def balance_groups(results: list[dict], group_keys: list[str], top_k: int) -> list[dict]:
    """
    Round-robin across groups (e.g. company or company+year) so a
    comparison question gets evidence for every side.
    """

    groups: dict[tuple, list[dict]] = defaultdict(list)

    for result in results:
        groups[tuple(result.get(k) for k in group_keys)].append(result)

    # Groups ordered by their best result.
    ordered_groups = sorted(groups.values(), key=lambda g: g[0]["rank"])

    balanced = []
    position = 0

    while len(balanced) < top_k and any(position < len(g) for g in ordered_groups):
        for group in ordered_groups:
            if position < len(group) and len(balanced) < top_k:
                balanced.append(group[position])
        position += 1

    for rank, record in enumerate(balanced, start=1):
        record["rank"] = rank

    return balanced


# ============================================================
# RETRIEVER
# ============================================================

class HybridRetriever:
    """
    FAISS + BM25 (+ Neo4j graph) retrieval fused with Reciprocal Rank Fusion.
    """

    def __init__(self, vector_store: FinSageVectorStore, bm25: BM25Retriever, graph=None):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.graph = graph
        self.last_graph_context: dict | None = None

        self.available_years = {
            int(r["fiscal_year"]) for r in bm25.records if r.get("fiscal_year") is not None
        }

        faiss_ids = {r["chunk_id"] for r in vector_store.records}
        bm25_ids = {r["chunk_id"] for r in bm25.records}

        if faiss_ids != bm25_ids:
            print(
                f"[WARNING] FAISS and BM25 indexes cover different chunks "
                f"({len(faiss_ids)} vs {len(bm25_ids)}). Rebuild the stale one: "
                f"embedding.py + faiss_store.py --build, or bm25_retriever.py --build."
            )

    @classmethod
    def load(cls, use_graph: bool = True) -> "HybridRetriever":
        """
        Load FAISS + BM25, and the Neo4j graph retriever when Neo4j is
        reachable. Without Neo4j, retrieval continues with FAISS + BM25.
        """

        graph = None

        if use_graph:
            try:
                sys.path.insert(0, str(SRC_DIR / "graph"))
                from graph.graph_retriever import GraphRetriever

                graph = GraphRetriever.load()
                print("[INFO] Graph retriever connected (Neo4j)")
            except Exception as error:  # Neo4j down / not configured
                print(f"[WARNING] Graph retrieval disabled: {type(error).__name__}: {error}")

        return cls(FinSageVectorStore.load(), BM25Retriever.load(), graph)

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K, **kwargs) -> dict:
        """
        Evidence chunks plus the structured graph context (facts with
        provenance, aligned comparisons, relations, risks) for the LLM
        and numeric-verification stages.
        """

        chunks = self.search(query, top_k, **kwargs)
        return {"chunks": chunks, "graph": self.last_graph_context}

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        candidate_k: int = CANDIDATE_K,
        auto_filters: bool = True,
        use_hints: bool = True,
        balance: bool = True,
        weights: dict[str, float] | None = None,
        retrievers: tuple[str, ...] = ("faiss", "bm25", "graph"),
        **filters,
    ) -> list[dict]:
        """
        Hybrid top-k chunks for a question.

        Explicit filters (company=, year=, chunk_type=, item=,
        statement_type=) always apply. With auto_filters, companies and
        filing years detected in the question are added when not given.
        """

        weights = {**LIST_WEIGHTS, **(weights or {})}

        analysis = analyze_query(query, self.available_years)

        active_filters = {k: v for k, v in filters.items() if v is not None}

        if auto_filters:
            if "company" not in active_filters and "company_id" not in active_filters and analysis["companies"]:
                active_filters["company"] = analysis["companies"]
            if "year" not in active_filters and "fiscal_year" not in active_filters and analysis["filter_years"]:
                active_filters["year"] = analysis["filter_years"]

        queries = {"": query}
        if use_hints and analysis["statement_hint"]:
            queries["_hint"] = f"{query} {analysis['statement_hint']}"

        ranked_lists: dict[str, list[dict]] = {}

        for suffix, text in queries.items():
            if "faiss" in retrievers:
                ranked_lists["faiss" + suffix] = self.vector_store.search(text, top_k=candidate_k, **active_filters)
            if "bm25" in retrievers:
                ranked_lists["bm25" + suffix] = self.bm25.search(text, top_k=candidate_k, **active_filters)

        self.last_graph_context = None

        if "graph" in retrievers and self.graph is not None:
            try:
                context = self.graph.retrieve(query)
                self.last_graph_context = context
                ranked_lists["graph"] = self.graph.search(
                    query, top_k=candidate_k, context=context, **active_filters
                )
            except Exception as error:
                print(f"[WARNING] Graph search failed: {type(error).__name__}: {error}")

        fused = reciprocal_rank_fusion(ranked_lists, weights)

        if balance and analysis["is_comparison"]:
            keys = []
            if len(analysis["companies"]) > 1:
                keys.append("company_id")
            if len(analysis["filter_years"]) > 1:
                keys.append("fiscal_year")
            results = balance_groups(fused, keys, top_k)
        else:
            results = fused[:top_k]

        summary = {**analysis, "filters_applied": active_filters, "lists": list(ranked_lists)}

        for result in results:
            result["query_analysis"] = summary

        return results


# Module-level convenience.
_HYBRID: list[HybridRetriever] = []


def search(query: str, top_k: int = DEFAULT_TOP_K, **kwargs) -> list[dict]:
    if not _HYBRID:
        _HYBRID.append(HybridRetriever.load())
    return _HYBRID[0].search(query, top_k, **kwargs)


# ============================================================
# OUTPUT
# ============================================================

def print_results(question: str, results: list[dict]) -> None:

    print(f"\nQ: {question}")

    if results:
        analysis = results[0]["query_analysis"]
        print(f"   filters: {analysis['filters_applied'] or 'none'}   "
              f"hint: {'yes' if analysis['statement_hint'] else 'no'}   "
              f"lists: {', '.join(analysis['lists'])}")

    for r in results:

        label = f"{(r['company_id'] or '').title()} {r['fiscal_year']}"
        what = r["table_title"] if r["chunk_type"] == "table" and r["table_title"] else (r["section"] or "")
        found_by = " ".join(f"{name}#{info['rank']}" for name, info in r["retrievers"].items())

        print(f"  {r['rank']:>2}. {r['rrf_score']:.4f}  {label:<15}{(r['item'] or '-'):<8} {r['chunk_type']:<5} {r['chunk_id']}")
        print(f"         {what[:80]}")
        print(f"         found by: {found_by}")

    if not results:
        print("  (no results)")


# ============================================================
# EVALUATION
# ============================================================

# Gold: the answer-bearing chunk must belong to `company` and contain
# one of `answers` (exact figures from the extracted facts), or for
# qualitative questions sit in one of `items` and contain `keyword`.
EVAL_SET = [
    {"q": "What was Apple's net income in fiscal 2025?", "company": "apple", "answers": ["112,010"]},
    {"q": "What was Microsoft's total revenue in fiscal year 2025?", "company": "microsoft", "answers": ["281,724"]},
    {"q": "How much did Amazon spend on property and equipment in 2024?", "company": "amazon", "answers": ["82,999", "77,658"]},
    {"q": "What were Apple's total net sales in 2025?", "company": "apple", "answers": ["416,161"]},
    {"q": "What was Apple's diluted earnings per share for fiscal 2025?", "company": "apple", "answers": ["7.46"]},
    {"q": "What was Microsoft's net income for fiscal year 2025?", "company": "microsoft", "answers": ["101,832"]},
    {"q": "What were Microsoft's total assets at the end of fiscal 2025?", "company": "microsoft", "answers": ["619,003"]},
    {"q": "What was Amazon's operating income in 2025?", "company": "amazon", "answers": ["79,975"]},
    {"q": "What were Amazon's total net sales in 2025?", "company": "amazon", "answers": ["716,924"]},
    {"q": "How much did Apple spend on research and development in 2024?", "company": "apple", "answers": ["31,370"]},
    {"q": "What was Microsoft's revenue in fiscal 2024?", "company": "microsoft", "answers": ["245,122"]},
    {"q": "What was Amazon's net income in 2024?", "company": "amazon", "answers": ["59,248"]},
    {"q": "What cybersecurity risks does Microsoft describe?", "company": "microsoft", "items": ["Item 1A", "Item 1C"], "keyword": "cyber"},
    {"q": "How does Amazon describe its competition?", "company": "amazon", "items": ["Item 1", "Item 1A"], "keyword": "compet"},
]


def is_relevant(result: dict, gold: dict) -> bool:

    if result.get("company_id") != gold["company"]:
        return False

    content = result.get("content") or ""

    if "answers" in gold:
        return any(answer in content for answer in gold["answers"])

    return result.get("item") in gold["items"] and gold["keyword"] in content.lower()


def evaluate(hybrid: HybridRetriever, k: int = 10) -> bool:
    """
    Hit@1, Hit@5, Hit@10 and MRR@10 for each retrieval configuration.
    """

    configs = {
        "FAISS only": dict(retrievers=("faiss",), auto_filters=False, use_hints=False),
        "BM25 only": dict(retrievers=("bm25",), auto_filters=False, use_hints=False),
        "Hybrid RRF": dict(retrievers=("faiss", "bm25"), auto_filters=False, use_hints=False),
        "Hybrid + filters": dict(retrievers=("faiss", "bm25"), auto_filters=True, use_hints=False),
        "Hybrid + filters + hints": dict(retrievers=("faiss", "bm25"), auto_filters=True, use_hints=True),
    }

    if hybrid.graph is not None:
        configs["Hybrid + hints + graph"] = dict(retrievers=("faiss", "bm25", "graph"), auto_filters=True, use_hints=True)

    print()
    print("=" * 70)
    print(f"RETRIEVAL EVALUATION ({len(EVAL_SET)} questions with gold answers)")
    print("=" * 70)
    print(f"{'Configuration':<28}{'Hit@1':>7}{'Hit@5':>7}{'Hit@10':>8}{'MRR@10':>8}")

    per_question: dict[str, list] = {}
    scores = {}

    for name, config in configs.items():

        hits1 = hits5 = hits10 = 0
        reciprocal = 0.0
        ranks = []

        for gold in EVAL_SET:

            results = hybrid.search(gold["q"], top_k=k, **config)
            rank = next((r["rank"] for r in results if is_relevant(r, gold)), None)
            ranks.append(rank)

            if rank:
                hits1 += rank == 1
                hits5 += rank <= 5
                hits10 += 1
                reciprocal += 1 / rank

        n = len(EVAL_SET)
        scores[name] = reciprocal / n
        per_question[name] = ranks

        print(f"{name:<28}{hits1 / n:>7.0%}{hits5 / n:>7.0%}{hits10 / n:>8.0%}{reciprocal / n:>8.3f}")

    print()
    print("Rank of the first answer-bearing chunk per question (- = not in top 10):")
    short = {name: name.replace("Hybrid + hints + graph", "+Graph").replace("Hybrid + filters + hints", "Full").replace("Hybrid + filters", "+Filt")
             .replace("Hybrid RRF", "RRF").replace(" only", "") for name in configs}
    print(f"  {'Question':<58}" + "".join(f"{short[n]:>7}" for n in configs))

    for i, gold in enumerate(EVAL_SET):
        cells = "".join(f"{(str(per_question[n][i]) if per_question[n][i] else '-'):>7}" for n in configs)
        print(f"  {gold['q'][:56]:<58}{cells}")

    best = max(scores, key=scores.get)
    print(f"\nBest MRR@10: {best} ({scores[best]:.3f})")

    return scores["Hybrid + filters + hints"] >= max(scores["FAISS only"], scores["BM25 only"])


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="FinSage hybrid retriever (FAISS + BM25, RRF)")
    parser.add_argument("--query", help="search with the hybrid retriever")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--company", help="explicit filter, e.g. apple")
    parser.add_argument("--year", type=int, help="explicit filter, e.g. 2025")
    parser.add_argument("--chunk-type", choices=["text", "table"])
    parser.add_argument("--no-auto-filters", action="store_true")
    parser.add_argument("--no-hints", action="store_true")
    parser.add_argument("--evaluate", action="store_true", help="run the retrieval evaluation")
    args = parser.parse_args()

    if not args.query:
        args.evaluate = True

    print()
    print("=" * 70)
    print("FinSage - HYBRID RETRIEVER (FAISS + BM25, RRF)")
    print("=" * 70)

    hybrid = HybridRetriever.load()

    if args.query:
        started = time.perf_counter()
        results = hybrid.search(
            args.query,
            top_k=args.top_k,
            auto_filters=not args.no_auto_filters,
            use_hints=not args.no_hints,
            company=args.company,
            year=args.year,
            chunk_type=args.chunk_type,
        )
        elapsed = (time.perf_counter() - started) * 1000
        print_results(args.query, results)
        print(f"\n[INFO] {elapsed:.0f} ms (includes query embedding)")

    if args.evaluate and not evaluate(hybrid):
        print("[WARNING] Hybrid did not beat both single retrievers on this set.")
        sys.exit(1)


if __name__ == "__main__":
    main()
