"""
FinSage - Baseline vs Cross-Encoder comparison (held-out benchmark)

Reads the saved evaluation results (no retrieval is re-run, nothing is
tuned) and prints the comparison table for the thesis:

    FAISS + BM25 + Neo4j   vs   FAISS + BM25 + Neo4j + evidence-aware cross-encoder

    Hit@1, Hit@5, Hit@10, MRR@10 (+ 95% CIs)
    paired per-question better / same / worse
    rescued to / demoted from rank 1
    LLM-facing numeric evidence (Answer@1, Answer@3)
    graph numeric-fact accuracy, wrong-number rate, no-fact rate

Inputs
    data/evaluation/retrieval_results.json   (src/evaluation/retrieval_evaluation.py)

Output
    data/evaluation/reranking_comparison.md

Run from the FinSage root:

    python src/evaluation/retrieval_evaluation.py --rerankers minilm   # if results are missing
    python src/evaluation/compare_reranking.py
    python src/evaluation/compare_reranking.py --split heldout_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "data" / "evaluation" / "retrieval_results.json"
OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "reranking_comparison.md"

BASELINE = "FAISS + BM25 + Neo4j"


def pct(x: float) -> str:
    return f"{x:.0%}"


def main():

    parser = argparse.ArgumentParser(description="Baseline vs cross-encoder comparison")
    parser.add_argument("--split", default="heldout", choices=["heldout", "heldout_v2", "tuning"])
    parser.add_argument("--reranker", help="config name; default = the one selected on the tuning split")
    args = parser.parse_args()

    if not RESULTS.exists():
        raise SystemExit(f"{RESULTS} not found. Run src/evaluation/retrieval_evaluation.py first.")

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    selected = args.reranker or (results.get("selected_reranker") or {}).get("config")

    if not selected:
        raise SystemExit("No reranker in the results. Run retrieval_evaluation.py --rerankers minilm.")

    split = results["splits"][args.split]
    base, rerank = split["overall"][BASELINE], split["overall"][selected]
    # Stored as baseline-vs-config; flip so it reads from the reranker's side.
    stored = split["paired_vs_full"][selected]
    paired = {"better": stored["worse"], "same": stored["same"], "worse": stored["better"]}
    effect = split["rerank_effect"][selected]
    llm = split.get("llm_facing_numeric", {})
    graph = split.get("graph_numeric_fact")

    numeric_n = graph["numeric_questions"] if graph else None

    rows = [
        ("Hit@1", pct(base["hit@1"]), pct(rerank["hit@1"])),
        ("Hit@5", pct(base["hit@5"]), pct(rerank["hit@5"])),
        ("Hit@10", pct(base["hit@10"]), pct(rerank["hit@10"])),
        ("MRR@10", f"{base['mrr@10']:.3f}", f"{rerank['mrr@10']:.3f}"),
        ("Hit@1 95% CI", f"{pct(base['hit@1_ci95'][0])}-{pct(base['hit@1_ci95'][1])}",
         f"{pct(rerank['hit@1_ci95'][0])}-{pct(rerank['hit@1_ci95'][1])}"),
        ("MRR@10 95% CI", f"{base['mrr@10_ci95'][0]:.2f}-{base['mrr@10_ci95'][1]:.2f}",
         f"{rerank['mrr@10_ci95'][0]:.2f}-{rerank['mrr@10_ci95'][1]:.2f}"),
    ]

    if BASELINE in llm and selected in llm:
        rows += [
            (f"Answer@1 (LLM-facing, {numeric_n} numeric)", pct(llm[BASELINE]["answer@1"]), pct(llm[selected]["answer@1"])),
            (f"Answer@3 (LLM-facing, {numeric_n} numeric)", pct(llm[BASELINE]["answer@3"]), pct(llm[selected]["answer@3"])),
        ]

    if graph:
        same = "(graph facts are not changed by reranking)"
        rows += [
            (f"Numeric fact accuracy ({numeric_n} numeric)", f"{graph['correct']}/{numeric_n} ({pct(graph['accuracy'])})", same),
            ("Wrong-number rate", f"{graph['wrong']}/{numeric_n} ({pct(graph['wrong_number_rate'])})", same),
            ("No-fact rate", f"{graph['no_fact']}/{numeric_n} ({pct(graph['no_fact_rate'])})", same),
        ]

    title = f"{args.split} split, n = {split['n']} questions"
    width = max(len(r[0]) for r in rows) + 2

    print()
    print("=" * 96)
    print(f"BASELINE vs CROSS-ENCODER  -  {title}")
    print(f"Reranker: {selected}  (selected on the tuning split; held-out questions unchanged, not tuned)")
    print("=" * 96)
    print(f"{'Metric':<{width}}{BASELINE:>26}   {'With cross-encoder':<36}")
    for metric, a, b in rows:
        print(f"{metric:<{width}}{a:>26}   {b:<36}")

    print(f"\nCross-encoder vs baseline, per question: better {paired['better']}  same {paired['same']}  worse {paired['worse']}"
          f"   (rescued to rank 1: {effect['rescued_to_rank1']}, demoted from rank 1: {effect['demoted_from_rank1']})")

    changed = [
        q for q in split["per_question"]
        if q["ranks"][BASELINE] != q["ranks"][selected]
    ]
    if changed:
        print("\nQuestions whose evidence rank changed:")
        for q in changed:
            print(f"  {q['id']}  {q['question'][:70]:<70}  {q['ranks'][BASELINE]} -> {q['ranks'][selected]}")

    md = [
        f"# Baseline vs cross-encoder ({title})", "",
        f"Reranker: **{selected}**, selected on the tuning split; held-out questions unchanged and not used for tuning.", "",
        f"| Metric | {BASELINE} | With cross-encoder |", "|---|---|---|",
        *[f"| {m} | {a} | {b} |" for m, a, b in rows], "",
        f"Cross-encoder vs baseline, per question: better {paired['better']}, same {paired['same']}, worse {paired['worse']} "
        f"(rescued to rank 1: {effect['rescued_to_rank1']}, demoted from rank 1: {effect['demoted_from_rank1']}).", "",
        "Cross-encoder scores are relevance scores used for ranking, not probabilities.", "",
    ]
    if changed:
        md += ["| Question | Baseline rank | Reranked rank |", "|---|---|---|"]
        md += [f"| {q['id']} {q['question']} | {q['ranks'][BASELINE]} | {q['ranks'][selected]} |" for q in changed]

    OUTPUT.write_text("\n".join(md), encoding="utf-8")
    print(f"\n[SUCCESS] {OUTPUT}")


if __name__ == "__main__":
    main()
