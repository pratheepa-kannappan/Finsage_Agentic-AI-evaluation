"""
FinSage - Retrieval Evaluation (ablation on the 45-question benchmark)

Purpose
-------
Measure what each retrieval signal contributes, on a benchmark whose
gold answers come from the extracted facts (build_benchmark.py).

Configurations (same as the hybrid graph retriever ablation)
    FAISS                    dense only
    BM25                     keyword only
    Neo4j                    graph only
    FAISS + BM25             RRF, no query processing
    FAISS + BM25 + QP        + company/year filters + statement hints
    FAISS + BM25 + Neo4j     + graph list (full system)
    Full + CE (...)          full candidates reranked by a cross-encoder
                             (MiniLM / bge-reranker-base; "ce" or "fusion" mode;
                             variant selected on the tuning split only)

A. Retrieval metrics  (all questions of a split; chunk evidence)
    rank = position by which ALL required evidence is retrieved:
        numeric    every required figure appears in a chunk of the right company
                   (comparisons need both sides -> rank of the later one,
                   minus (companies - 1) because each company needs its own
                   chunk; so a perfect two-company result has rank 1)
        text       first chunk of the right company / Item with a keyword
    Hit@1, Hit@5, Hit@10, MRR@10, Recall@20
    + 95% CIs (Wilson for Hit@1, bootstrap for MRR), breakdowns by
      category and company, paired win/tie/loss vs the full system

B. Graph numeric-fact metrics  (numeric questions only)
    For every required figure, the top Neo4j fact for that company and
    year is checked:
        numeric fact accuracy   all required figures correct
        wrong-number rate       a fact was returned with another figure
        no-fact rate            no fact returned for a required figure

Splits reported separately
    tuning      20  (used for development: optimistic)
    heldout     25  (never used for tuning)  <- report this
    heldout_v2  10  (subset of heldout, run blind for the first time here)

Outputs
    data/evaluation/retrieval_results.json   all numbers + per-question ranks
    data/evaluation/retrieval_report.md      tables ready for the thesis

Run from the FinSage root (Neo4j running for the graph configurations):

    python src/evaluation/build_benchmark.py          # once / after data changes
    python src/evaluation/retrieval_evaluation.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))

PROJECT_ROOT = SRC_DIR.parent
EVALUATION_DIR = PROJECT_ROOT / "data" / "evaluation"
BENCHMARK_PATH = EVALUATION_DIR / "benchmark.json"

K = 10
POOL = 20

CONFIGS = {
    "FAISS": dict(retrievers=("faiss",), auto_filters=False, use_hints=False),
    "BM25": dict(retrievers=("bm25",), auto_filters=False, use_hints=False),
    "Neo4j": dict(retrievers=("graph",), auto_filters=True, use_hints=False),
    "FAISS + BM25": dict(retrievers=("faiss", "bm25"), auto_filters=False, use_hints=False),
    "FAISS + BM25 + QP": dict(retrievers=("faiss", "bm25"), auto_filters=True, use_hints=True),
    "FAISS + BM25 + Neo4j": dict(retrievers=("faiss", "bm25", "graph"), auto_filters=True, use_hints=True),
}
GRAPH_CONFIGS = {"Neo4j", "FAISS + BM25 + Neo4j"}
FULL = "FAISS + BM25 + Neo4j"

# Cross-encoder reranking on top of the full system's unified candidates.
MINILM = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BGE = "BAAI/bge-reranker-base"

RERANK_CONFIGS = {
    "Full + CE (MiniLM)": dict(rerank={"model": MINILM, "mode": "ce"}),
    "Full + CE-fusion (MiniLM)": dict(rerank={"model": MINILM, "mode": "fusion"}),
    "Full + CE (bge)": dict(rerank={"model": BGE, "mode": "ce"}),
    "Full + CE-fusion (bge)": dict(rerank={"model": BGE, "mode": "fusion"}),
    "Full + CE-evidence (MiniLM)": dict(rerank={"model": MINILM, "mode": "evidence"}),
    "Full + CE-evidence (bge)": dict(rerank={"model": BGE, "mode": "evidence"}),
}

RERANKER_SETS = {
    "none": [],
    "minilm": ["Full + CE (MiniLM)", "Full + CE-fusion (MiniLM)", "Full + CE-evidence (MiniLM)"],
    "all": list(RERANK_CONFIGS),
}

SHORT_NAMES = {
    "FAISS": "FAISS", "BM25": "BM25", "Neo4j": "Graph", "FAISS + BM25": "F+B",
    "FAISS + BM25 + QP": "F+B+QP", "FAISS + BM25 + Neo4j": "Full",
    "Full + CE (MiniLM)": "CE-M", "Full + CE-fusion (MiniLM)": "CEf-M",
    "Full + CE (bge)": "CE-B", "Full + CE-fusion (bge)": "CEf-B",
    "Full + CE-evidence (MiniLM)": "CEe-M", "Full + CE-evidence (bge)": "CEe-B",
}

_PIPELINES: dict = {}


def reranking_pipeline(hybrid, model: str):
    """
    One RerankedRetriever per model, sharing the loaded hybrid retriever.
    """

    if model not in _PIPELINES:
        from hybrid_graph_retriever import HybridGraphRetriever
        from reranking.cross_encoder_reranker import RerankedRetriever

        _PIPELINES[model] = RerankedRetriever.load(model, retriever=HybridGraphRetriever(hybrid))
    return _PIPELINES[model]

CATEGORY_ORDER = [
    "single_numeric", "table_specific", "cross_company", "year_comparison", "qualitative", "graph_entity",
]


# ============================================================
# RELEVANCE
# ============================================================

def contains_figure(text: str, answer: str) -> bool:
    """
    Exact figure match with number boundaries: "7.46" does not match
    "17.46" or "7.465"; "(82,999)" matches "82,999" and "(82,999)".
    """

    figure = answer.strip("()$ ")
    pattern = rf"(?<![\d.,]){re.escape(figure)}(?![\d,]|\.\d)"
    return re.search(pattern, text or "") is not None


def requirement_met(result: dict, requirement: dict) -> bool:
    return result.get("company_id") == requirement["company"] and any(
        contains_figure(result.get("content") or "", a) for a in requirement["answers"]
    )


def text_relevant(result: dict, spec: dict) -> bool:
    if result.get("company_id") != spec["company"]:
        return False
    if spec.get("items") and result.get("item") not in spec["items"]:
        return False
    content = f" {(result.get('content') or '').lower()} "
    return any(keyword in content for keyword in spec["keywords"])


def evidence_rank(results: list[dict], gold: dict) -> int | None:
    """
    Rank by which all required evidence is in the list (None if not).
    """

    if gold["type"] == "text":
        return next((r["rank"] for r in results if text_relevant(r, gold["text"])), None)

    ranks = []
    for requirement in gold["requirements"]:
        rank = next((r["rank"] for r in results if requirement_met(r, requirement)), None)
        if rank is None:
            return None
        ranks.append(rank)

    # Normalize by the minimum number of chunks the evidence needs: one
    # per company (a chunk belongs to one filing). Two companies retrieved
    # at ranks 1 and 2 is a perfect result -> rank 1. Same-company,
    # two-year questions can be answered by one statement, so no offset.
    min_chunks = len({requirement["company"] for requirement in gold["requirements"]})

    return max(1, max(ranks) - (min_chunks - 1))


def graph_outcome(context: dict | None, gold: dict) -> str | None:
    """
    correct | wrong | no_fact for numeric questions (None for text).
    Each required figure is checked against the top fact for its
    company and period year.
    """

    if gold["type"] != "numeric":
        return None

    facts = (context or {}).get("facts") or []
    outcomes = []

    for requirement in gold["requirements"]:
        top = next(
            (f for f in facts
             if f["company_id"] == requirement["company"] and f["period_year"] == requirement["period_year"]),
            None,
        )
        if top is None:
            outcomes.append("no_fact")
        elif any(contains_figure(top["raw"], a) for a in requirement["answers"]):
            outcomes.append("correct")
        else:
            outcomes.append("wrong")

    if all(o == "correct" for o in outcomes):
        return "correct"
    return "wrong" if "wrong" in outcomes else "no_fact"


# ============================================================
# STATISTICS
# ============================================================

def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def bootstrap(values: list[float], resamples: int = 2000, seed: int = 7) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def metrics_for(ranks: list[int | None]) -> dict:
    n = len(ranks)
    if n == 0:
        return {}
    rr = [1 / r if r and r <= K else 0.0 for r in ranks]
    hit1 = sum(1 for r in ranks if r == 1)
    return {
        "n": n,
        "hit@1": hit1 / n,
        "hit@5": sum(1 for r in ranks if r and r <= 5) / n,
        "hit@10": sum(1 for r in ranks if r and r <= 10) / n,
        "mrr@10": sum(rr) / n,
        f"recall@{POOL}": sum(1 for r in ranks if r) / n,
        "hit@1_ci95": wilson(hit1, n),
        "mrr@10_ci95": bootstrap(rr),
    }


def paired(a: list, b: list) -> dict:
    wins = ties = losses = 0
    for x, y in zip(a, b):
        x, y = x or POOL + 1, y or POOL + 1
        wins += x < y
        ties += x == y
        losses += x > y
    return {"better": wins, "same": ties, "worse": losses}


# ============================================================
# RUN
# ============================================================

def run_benchmark(questions: list[dict], configs: dict, hybrid) -> dict:
    """
    One retrieval per (configuration, question); returns ranks and graph outcomes.
    """

    ranks: dict[str, list] = {}
    unified: dict[str, list] = {}

    for name, config in configs.items():
        started = time.perf_counter()

        if "rerank" in config:
            # Full system candidates (POOL chunks + graph passages) -> cross-encoder;
            # metrics on the reranked CHUNK order, comparable to the other rows.
            pipeline = reranking_pipeline(hybrid, config["rerank"]["model"])
            ranks[name], unified[name] = [], []
            for q in questions:
                result = pipeline.retrieve(q["question"], chunk_candidates=POOL, mode=config["rerank"]["mode"])
                ranks[name].append(evidence_rank(result["reranked_chunks"], q["gold"]))
                # What the LLM reads first: chunks AND graph passages.
                unified[name].append(evidence_rank(result["reranked"] + result["reranked_chunks"][POOL:], q["gold"]))
        else:
            ranks[name] = [
                evidence_rank(hybrid.search(q["question"], top_k=POOL, **config), q["gold"]) for q in questions
            ]

        print(f"[INFO] {name:<26} {len(questions)} questions in {time.perf_counter() - started:6.1f}s")

    # Unified (LLM-facing) order of the full system without reranking.
    if FULL in configs:
        from hybrid_graph_retriever import HybridGraphRetriever

        graph_retriever = HybridGraphRetriever(hybrid)
        unified[FULL] = [
            evidence_rank(graph_retriever.retrieve(q["question"], chunk_candidates=POOL)["candidates"], q["gold"])
            for q in questions
        ]

    outcomes = []
    if hybrid.graph is not None:
        outcomes = [graph_outcome(hybrid.graph.retrieve(q["question"]), q["gold"]) for q in questions]

    return {"ranks": ranks, "unified": unified, "graph_outcomes": outcomes}


def summarize(questions: list[dict], run: dict, configs: dict) -> dict:
    """
    Metrics for one split (overall, by category, by company, paired, graph facts).
    """

    index = list(range(len(questions)))
    summary: dict = {
        "n": len(questions),
        "composition": {c: sum(1 for q in questions if q["category"] == c) for c in CATEGORY_ORDER},
        "overall": {name: metrics_for(run["ranks"][name]) for name in configs},
        "by_category": {},
        "by_company": {},
        "paired_vs_full": {},
    }

    for category in CATEGORY_ORDER:
        idx = [i for i in index if questions[i]["category"] == category]
        if idx:
            summary["by_category"][category] = {
                name: metrics_for([run["ranks"][name][i] for i in idx]) for name in configs
            }

    for company in ("apple", "microsoft", "amazon"):
        idx = [i for i in index if company in questions[i]["companies"]]
        if idx:
            summary["by_company"][company] = {
                name: metrics_for([run["ranks"][name][i] for i in idx]) for name in configs
            }

    if FULL in configs:
        for name in configs:
            if name != FULL:
                summary["paired_vs_full"][name] = paired(run["ranks"][FULL], run["ranks"][name])

    # LLM-facing numeric evidence: are the required figures in the first
    # 1 / 3 candidates the LLM will read (chunks + graph facts)?
    numeric_idx = [i for i in index if questions[i]["gold"]["type"] == "numeric"]
    if numeric_idx and run.get("unified"):
        summary["llm_facing_numeric"] = {}
        for name, ranks_u in run["unified"].items():
            values = [ranks_u[i] for i in numeric_idx]
            summary["llm_facing_numeric"][name] = {
                "numeric_questions": len(values),
                "answer@1": sum(1 for r in values if r == 1) / len(values),
                "answer@3": sum(1 for r in values if r and r <= 3) / len(values),
                "missing_from_top3": sum(1 for r in values if not r or r > 3),
            }

    # Reranking effect vs the full system (same candidate pool).
    if FULL in configs:
        summary["rerank_effect"] = {}
        for name in configs:
            if name in RERANK_CONFIGS:
                before, after = run["ranks"][FULL], run["ranks"][name]
                summary["rerank_effect"][name] = {
                    "rescued_to_rank1": sum(1 for b, a in zip(before, after) if (b or 99) > 1 and a == 1),
                    "demoted_from_rank1": sum(1 for b, a in zip(before, after) if b == 1 and (a or 99) > 1),
                    "moved_up": sum(1 for b, a in zip(before, after) if (a or 99) < (b or 99)),
                    "moved_down": sum(1 for b, a in zip(before, after) if (a or 99) > (b or 99)),
                }

    outcomes = [o for o in run["graph_outcomes"] if o is not None]
    if outcomes:
        n = len(outcomes)
        correct = outcomes.count("correct")
        summary["graph_numeric_fact"] = {
            "numeric_questions": n,
            "correct": correct,
            "wrong": outcomes.count("wrong"),
            "no_fact": outcomes.count("no_fact"),
            "accuracy": correct / n,
            "accuracy_ci95": wilson(correct, n),
            "wrong_number_rate": outcomes.count("wrong") / n,
            "no_fact_rate": outcomes.count("no_fact") / n,
        }

    summary["per_question"] = [
        {
            "id": q["id"], "subset": q["subset"], "category": q["category"], "question": q["question"],
            "ranks": {name: run["ranks"][name][i] for name in configs},
            "graph_fact": run["graph_outcomes"][i] if run["graph_outcomes"] else None,
        }
        for i, q in enumerate(questions)
    ]

    return summary


# ============================================================
# REPORTING
# ============================================================

def pct(x: float) -> str:
    return f"{x:.0%}"


def print_split(title: str, s: dict, configs: dict) -> list[str]:
    """
    Print one split and return the same content as Markdown lines.
    """

    comp = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in s["composition"].items() if v)
    md = [f"## {title}", "", f"n = {s['n']} questions ({comp})", ""]

    print()
    print("=" * 96)
    print(f"{title}  -  n = {s['n']}  ({comp})")
    print("=" * 96)

    # ---- A. overall ----
    header = f"{'Configuration':<27}{'Hit@1':>7}{'Hit@5':>7}{'Hit@10':>8}{'MRR@10':>8}{'Recall@20':>11}{'Hit@1 95% CI':>16}{'MRR 95% CI':>16}"
    print("A. Retrieval (all questions of this split)")
    print(header)
    md += ["### A. Retrieval (chunk evidence, all questions)", "",
           "| Configuration | Hit@1 | Hit@5 | Hit@10 | MRR@10 | Recall@20 | Hit@1 95% CI | MRR@10 95% CI |",
           "|---|---|---|---|---|---|---|---|"]
    for name in configs:
        m = s["overall"][name]
        ci1 = f"{pct(m['hit@1_ci95'][0])}-{pct(m['hit@1_ci95'][1])}"
        ci2 = f"{m['mrr@10_ci95'][0]:.2f}-{m['mrr@10_ci95'][1]:.2f}"
        print(f"{name:<27}{pct(m['hit@1']):>7}{pct(m['hit@5']):>7}{pct(m['hit@10']):>8}"
              f"{m['mrr@10']:>8.3f}{pct(m['recall@20']):>11}{ci1:>16}{ci2:>16}")
        md.append(f"| {name} | {pct(m['hit@1'])} | {pct(m['hit@5'])} | {pct(m['hit@10'])} | {m['mrr@10']:.3f} | "
                  f"{pct(m['recall@20'])} | {ci1} | {ci2} |")
    md.append("")

    # ---- by category (MRR@10) ----
    print("\n   MRR@10 by question category")
    cats = [c for c in CATEGORY_ORDER if c in s["by_category"]]
    print(f"   {'Configuration':<27}" + "".join(f"{c[:12] + ' (' + str(s['composition'][c]) + ')':>18}" for c in cats))
    md += ["### MRR@10 by category", "",
           "| Configuration | " + " | ".join(f"{c} (n={s['composition'][c]})" for c in cats) + " |",
           "|---|" + "---|" * len(cats)]
    for name in configs:
        values = [s["by_category"][c][name]["mrr@10"] for c in cats]
        print(f"   {name:<27}" + "".join(f"{v:>18.3f}" for v in values))
        md.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    md.append("")

    # ---- by company (full system) ----
    if FULL in configs:
        print(f"\n   {FULL} by company")
        md += [f"### {FULL} by company", "", "| Company | n | Hit@1 | MRR@10 |", "|---|---|---|---|"]
        for company, by_config in s["by_company"].items():
            m = by_config[FULL]
            print(f"   {company:<12} n={m['n']:<3} Hit@1 {pct(m['hit@1']):>5}   MRR@10 {m['mrr@10']:.3f}")
            md.append(f"| {company} | {m['n']} | {pct(m['hit@1'])} | {m['mrr@10']:.3f} |")
        md.append("")

        print(f"\n   Paired: {FULL} vs each configuration ({s['n']} questions)")
        md += [f"### Paired comparison: {FULL} vs each configuration", "",
               "| vs | better | same | worse |", "|---|---|---|---|"]
        for name, p in s["paired_vs_full"].items():
            print(f"   vs {name:<22} better {p['better']:>2}   same {p['same']:>2}   worse {p['worse']:>2}")
            md.append(f"| {name} | {p['better']} | {p['same']} | {p['worse']} |")
        md.append("")

    # ---- reranking effect ----
    if s.get("rerank_effect"):
        print(f"\n   Cross-encoder effect vs {FULL} (same candidates; {s['n']} questions)")
        md += [f"### Cross-encoder effect vs {FULL} (same candidate pool)", "",
               "| Reranker | rescued to rank 1 | demoted from rank 1 | moved up | moved down |",
               "|---|---|---|---|---|"]
        for name, e in s["rerank_effect"].items():
            print(f"   {name:<26} rescued {e['rescued_to_rank1']:>2}   demoted {e['demoted_from_rank1']:>2}   "
                  f"up {e['moved_up']:>2}   down {e['moved_down']:>2}")
            md.append(f"| {name} | {e['rescued_to_rank1']} | {e['demoted_from_rank1']} | {e['moved_up']} | {e['moved_down']} |")
        md.append("")

    # ---- LLM-facing numeric evidence ----
    if s.get("llm_facing_numeric"):
        first = next(iter(s["llm_facing_numeric"].values()))
        n_num = first["numeric_questions"]
        print(f"\n   LLM-facing numeric evidence ({n_num} numeric questions; candidates = chunks + graph facts)")
        md += [f"### LLM-facing numeric evidence ({n_num} numeric questions; first candidates incl. graph facts)", "",
               "| Configuration | Answer@1 | Answer@3 | figure missing from top 3 |", "|---|---|---|---|"]
        for name, v in s["llm_facing_numeric"].items():
            print(f"   {name:<27} Answer@1 {pct(v['answer@1']):>5}   Answer@3 {pct(v['answer@3']):>5}   "
                  f"missing from top 3: {v['missing_from_top3']}/{v['numeric_questions']}")
            md.append(f"| {name} | {pct(v['answer@1'])} | {pct(v['answer@3'])} | {v['missing_from_top3']}/{v['numeric_questions']} |")
        md.append("")

    # ---- B. graph numeric facts ----
    g = s.get("graph_numeric_fact")
    if g:
        n_text = s["n"] - g["numeric_questions"]
        low, high = g["accuracy_ci95"]
        print(f"\nB. Graph numeric-fact evaluation - {g['numeric_questions']} numeric questions only "
              f"({n_text} qualitative/entity questions not scored)")
        print(f"   numeric fact accuracy : {g['correct']}/{g['numeric_questions']}  ({pct(g['accuracy'])}, 95% CI {pct(low)}-{pct(high)})")
        print(f"   wrong-number rate     : {g['wrong']}/{g['numeric_questions']}  ({pct(g['wrong_number_rate'])})")
        print(f"   no-fact rate          : {g['no_fact']}/{g['numeric_questions']}  ({pct(g['no_fact_rate'])})")
        md += [f"### B. Graph numeric-fact evaluation ({g['numeric_questions']} numeric questions only; "
               f"{n_text} qualitative/entity questions not scored)", "",
               "| Metric | Count | Rate |", "|---|---|---|",
               f"| Numeric fact accuracy | {g['correct']}/{g['numeric_questions']} | {pct(g['accuracy'])} (95% CI {pct(low)}-{pct(high)}) |",
               f"| Wrong-number rate | {g['wrong']}/{g['numeric_questions']} | {pct(g['wrong_number_rate'])} |",
               f"| No-fact rate | {g['no_fact']}/{g['numeric_questions']} | {pct(g['no_fact_rate'])} |", ""]

    return md


def print_question_table(questions: list[dict], run: dict, configs: dict) -> None:
    short = SHORT_NAMES
    print(f"\nPer-question evidence rank (- = not in top {POOL}); graph fact: + correct, x wrong, 0 no fact")
    print(f"  {'ID':<4}{'Category':<16}{'Question':<52}" + "".join(f"{short[n]:>7}" for n in configs) + "  fact")
    symbols = {"correct": "+", "wrong": "x", "no_fact": "0", None: ""}
    for i, q in enumerate(questions):
        cells = "".join(f"{(str(run['ranks'][n][i]) if run['ranks'][n][i] else '-'):>7}" for n in configs)
        fact = symbols[run["graph_outcomes"][i]] if run["graph_outcomes"] else ""
        print(f"  {q['id']:<4}{q['category'][:15]:<16}{q['question'][:50]:<52}{cells}  {fact:>4}")


# ============================================================
# MAIN
# ============================================================

def evaluate(hybrid=None, splits: tuple[str, ...] = ("tuning", "heldout"), rerankers: str = "minilm") -> dict:

    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"{BENCHMARK_PATH} missing. Run src/evaluation/build_benchmark.py first.")

    benchmark = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))

    if hybrid is None:
        from retrieval.hybrid_retriever import HybridRetriever
        hybrid = HybridRetriever.load(use_graph=True)

    configs = {n: c for n, c in CONFIGS.items() if hybrid.graph is not None or n not in GRAPH_CONFIGS}
    if hybrid.graph is not None:
        configs.update({n: RERANK_CONFIGS[n] for n in RERANKER_SETS[rerankers]})
    if hybrid.graph is None:
        print("[WARNING] Neo4j unavailable: graph configurations and graph-fact metrics skipped.")

    started = time.perf_counter()
    results: dict = {
        "created_at": datetime.now().isoformat(),
        "benchmark_created_at": benchmark["created_at"],
        "k": K, "pool": POOL, "configs": list(configs),
        "notes": {
            "tuning": "used during development; optimistic",
            "heldout": "never used for tuning; heldout_v1 informed two general bug fixes after its first blind run",
            "heldout_v2": "first run is blind (this evaluation)",
            "graph_numeric_fact": "numeric questions only; each required figure checked against the top Neo4j fact",
        },
        "splits": {},
    }
    markdown = ["# FinSage retrieval evaluation", "",
                f"Benchmark: {benchmark['summary']['total']} questions; generated {results['created_at'][:19]}", ""]

    for split in splits:

        questions = [q for q in benchmark["questions"] if q["split"] == split]
        print(f"\n[INFO] Running {split} split ({len(questions)} questions x {len(configs)} configurations)")
        run = run_benchmark(questions, configs, hybrid)

        title = {"tuning": "TUNING SET (development, optimistic)", "heldout": "HELD-OUT SET (report this)"}[split]
        summary = summarize(questions, run, configs)
        results["splits"][split] = summary

        # Pre-registered choice: the reranker variant is selected on the
        # TUNING split only (MRR@10, then Hit@1), then reported on held-out.
        if split == "tuning":
            candidates = [n for n in configs if n in RERANK_CONFIGS]
            if candidates:
                selected = max(candidates, key=lambda n: (summary["overall"][n]["mrr@10"],
                                                          summary["overall"][n]["hit@1"], "MiniLM" in n))
                results["selected_reranker"] = {"config": selected, "selected_on": "tuning",
                                                "tuning_mrr@10": summary["overall"][selected]["mrr@10"]}
                print(f"\n[INFO] Reranker selected on the tuning split: {selected} "
                      f"(MRR@10 {summary['overall'][selected]['mrr@10']:.3f})")
        markdown += print_split(title, summary, configs)
        print_question_table(questions, run, configs)

        if split == "heldout":
            idx = [i for i, q in enumerate(questions) if q["subset"] == "heldout_v2"]
            if idx:
                sub_q = [questions[i] for i in idx]
                sub_run = {"ranks": {n: [run["ranks"][n][i] for i in idx] for n in configs},
                           "unified": {n: [v[i] for i in idx] for n, v in run.get("unified", {}).items()},
                           "graph_outcomes": [run["graph_outcomes"][i] for i in idx] if run["graph_outcomes"] else []}
                sub = summarize(sub_q, sub_run, configs)
                results["splits"]["heldout_v2"] = sub
                markdown += print_split("HELD-OUT v2 SUBSET (first blind run)", sub, configs)

    if results.get("selected_reranker"):
        sel = results["selected_reranker"]
        markdown += ["## Reranker selection", "",
                     f"Selected on the tuning split (MRR@10 {sel['tuning_mrr@10']:.3f}): **{sel['config']}**. "
                     f"Held-out numbers for all rerankers are reported above; only the selected one is the system's result.", ""]

    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    (EVALUATION_DIR / "retrieval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (EVALUATION_DIR / "retrieval_report.md").write_text("\n".join(markdown), encoding="utf-8")

    print(f"\n[SUCCESS] {EVALUATION_DIR / 'retrieval_results.json'}")
    print(f"[SUCCESS] {EVALUATION_DIR / 'retrieval_report.md'}")
    print(f"[INFO] Total evaluation time: {time.perf_counter() - started:.0f}s")

    return results


def main():
    parser = argparse.ArgumentParser(description="FinSage retrieval evaluation on the benchmark")
    parser.add_argument("--split", choices=["tuning", "heldout", "both"], default="both")
    parser.add_argument("--rerankers", choices=list(RERANKER_SETS), default="minilm",
                        help="cross-encoder configurations to include (all = MiniLM + bge-reranker-base, slow on CPU)")
    args = parser.parse_args()
    evaluate(splits=("tuning", "heldout") if args.split == "both" else (args.split,), rerankers=args.rerankers)


if __name__ == "__main__":
    main()
