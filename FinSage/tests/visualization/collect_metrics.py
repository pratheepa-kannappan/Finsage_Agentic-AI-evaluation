"""
FinSage - Metrics collection for the metrics dashboard

Gathers every number the dashboard shows from the project's own outputs and
modules (nothing is typed in by hand) and writes one file:

    data/visualization/metrics.json

Panels and their sources
------------------------
1. error_matrix      Numeric Verifier error breakdown
                     - data/evaluation/verification_results.json (controlled answers with
                       injected errors: perturbed value, scale x1000, wrong year, wrong direction)
                     - numeric_verifier.TEST_CASES, run live (sign, metric, company errors)
2. audit_trails      Deterministic calculation audit trail per calculation question
                     (E01-E08): filing fact (XBRL concept, scale, filing cell, chunk)
                     -> calculation_engine (Decimal) -> numeric_verifier on the
                     offline template answer. Run live (Neo4j).
3. retrieval         data/evaluation/retrieval_results.json (ablation, MRR@10 / Hit@k + CIs)
4. guardrails        decisions from data/evaluation/end_to_end_results_<provider>.json,
                     tokens from the LLM replay cache data/evaluation/end_to_end_cache/llm_*.jsonl,
                     system health checks (Neo4j, API key, cache, result freshness)

Run from the FinSage root (Neo4j running for panels 1 and 2):

    python src/visualization/collect_metrics.py
    python src/visualization/collect_metrics.py --no-live      # saved files only (panels 1-2 partial)

Then build the page:  python src/visualization/build_dashboard.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
for sub in ("", "graph", "reasoning", "reranking", "generation", "evaluation"):
    sys.path.insert(0, str(SRC_DIR / sub) if sub else str(SRC_DIR))

EVAL_DIR = ROOT / "data" / "evaluation"
CACHE_DIR = EVAL_DIR / "end_to_end_cache"
OUT_DIR = ROOT / "data" / "visualization"
OUT_FILE = OUT_DIR / "metrics.json"

# Groq free tier, openai/gpt-oss-120b: 200,000 tokens per day (override in .env)
DEFAULT_DAILY_TOKEN_LIMIT = 200_000


# ============================================================
# 1. ERROR MATRIX
# ============================================================

# injected error -> row label (controlled variants + verifier self-test groups)
INJECTED = {
    "correct": "Correct answer",
    "rounded": "Correct, rounded",
    "perturbed": "Wrong value",
    "wrong number": "Wrong value",
    "wrong %": "Wrong value",
    "scale_error": "Scale error",
    "scale error": "Scale error",
    "sign error": "Sign error",
    "wrong_year": "Wrong year",
    "wrong year": "Wrong year",
    "wrong company": "Wrong company",
    "wrong metric": "Metric confusion",
    "wrong_direction": "Wrong direction",
    "wrong direction": "Wrong direction",
}
ROWS = ["Correct answer", "Correct, rounded", "Wrong value", "Scale error", "Sign error",
        "Wrong year", "Wrong company", "Metric confusion", "Wrong direction"]
CLEAN_ROWS = {"Correct answer", "Correct, rounded"}
COLUMNS = ["Verified", "Value differs", "Scale error", "Sign error", "Period mismatch",
           "Company mismatch", "Metric mismatch", "Direction"]


def diagnosis(claims: list[dict]) -> str:
    """Answer-level verdict: the first mismatch's diagnosis, or Verified."""
    for claim in claims:
        if claim.get("status") != "MISMATCH":
            continue
        reason = (claim.get("reason") or "").lower()
        for fragment, column in (("scale error", "Scale error"), ("sign error", "Sign error"),
                                 ("period mismatch", "Period mismatch"), ("company mismatch", "Company mismatch"),
                                 ("metric mismatch", "Metric mismatch"), ("direction", "Direction")):
            if fragment in reason:
                return column
        return "Value differs"
    return "Verified"


def error_matrix(live_verifier=None) -> dict:
    counts: dict[str, Counter] = defaultdict(Counter)
    sources: dict[str, set] = defaultdict(set)

    path = EVAL_DIR / "verification_results.json"
    controlled = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"rows": []}
    for row in controlled["rows"]:
        label = INJECTED.get(row["variant"])
        if label:
            counts[label][diagnosis(row["claims"])] += 1
            sources[label].add("controlled answers")

    self_test = 0
    if live_verifier is not None:
        from numeric_verifier import TEST_CASES
        for group, question, answer, expected, _reasons in TEST_CASES:
            label = INJECTED.get(group)
            if label is None or (label not in CLEAN_ROWS and "MISMATCH" not in expected):
                continue
            report = live_verifier.verify(answer, question=question)
            counts[label][diagnosis([c.to_dict() for c in report.claims])] += 1
            sources[label].add("verifier self-test")
            self_test += 1

    rows = [r for r in ROWS if counts.get(r)]
    matrix = [[counts[r].get(c, 0) for c in COLUMNS] for r in rows]
    detection = []
    for r in rows:
        total = sum(counts[r].values())
        caught = total - counts[r].get("Verified", 0)
        detection.append({
            "row": r, "answers": total, "clean": r in CLEAN_ROWS,
            # clean rows: share accepted (no false alarm); error rows: share caught
            "rate": (counts[r].get("Verified", 0) if r in CLEAN_ROWS else caught) / total,
            "sources": sorted(sources[r]),
        })
    return {
        "rows": rows, "columns": COLUMNS, "matrix": matrix, "detection": detection,
        "controlled_answers": len(controlled["rows"]), "self_test_answers": self_test,
        "controlled_note": controlled.get("note"),
    }


# ============================================================
# 2. AUDIT TRAILS
# ============================================================

def audit_trails(reasoner, verifier) -> dict:
    from end_to_end_evaluation import E2E_QUESTIONS
    from evidence_formatter import build_evidence_pack
    from llm_client import OfflineProvider
    from prompt_builder import build_request

    trails = []
    for item in [q for q in E2E_QUESTIONS if q["category"] == "calculation"]:
        reasoning = reasoner.reason(item["question"])
        pack = build_evidence_pack(item["question"], None, reasoning)
        answer = OfflineProvider().generate(build_request(pack)).parsed.get("answer", "")
        report = verifier.verify(answer, context=reasoning)
        facts_by_id = {f["fact_id"]: f for f in reasoning.facts}

        calculations = []
        for calc in reasoning.calculations:
            r = calc.result
            if r is None:
                continue
            inputs = []
            for operand in r.inputs:
                source = operand.source or {}
                fact = facts_by_id.get(source.get("fact_id"), {})
                metric_key = fact.get("metric_key") or source.get("metric_key") or ""
                inputs.append({
                    "company": operand.company, "label": operand.label, "period": operand.period,
                    "value": str(operand.value), "unit": operand.unit, "scale": operand.scale,
                    "printed": f"{fact.get('raw')} {fact.get('unit') or ''}".strip() if fact.get("raw") else None,
                    "row_label": fact.get("label"),
                    # XBRL concept (us-gaap:...) or a table-label metric when the row has none
                    "concept": fact.get("concept") or (metric_key if metric_key and not metric_key.startswith("label:")
                                                       else None),
                    "statement": fact.get("statement_type"),
                    "filing": source.get("filing_id"), "cell": (source.get("cells") or [None])[0],
                    "chunk": (source.get("chunk_ids") or [None])[0], "fact_id": source.get("fact_id"),
                    "checks_passed": fact.get("checks_passed"),
                })
            claims = [c.to_dict() for c in report.claims
                      if c.operation == r.operation or c.method in ("recomputed", "context_calculation")]
            calculations.append({
                "label": calc.label, "operation": r.operation, "formula": r.formula, "display": r.display,
                "value": str(r.value) if r.value is not None else None, "unit": r.unit,
                "verified": calc.verified, "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail}
                                                      for c in calc.checks],
                "inputs": inputs,
                "claims": [{k: c[k] for k in ("text", "status", "verification_type", "reason", "authoritative_value")}
                           for c in claims],
            })
        trails.append({
            "id": item["id"], "question": item["question"], "answer": answer,
            "status": report.overall_status, "counts": report.counts, "calculations": calculations,
        })

    inputs = [i for t in trails for c in t["calculations"] for i in c["inputs"]]
    traced = [i for i in inputs if i["filing"] and i["cell"] and i["chunk"]]
    return {
        "trails": trails,
        "inputs": len(inputs), "traced_inputs": len(traced),
        "with_concept": sum(1 for i in inputs if i["concept"]),
        "verified_answers": sum(1 for t in trails if t["status"] == "VERIFIED"),
        "answer_source": "offline template answer (no LLM tokens), verified like any LLM answer",
    }


# ============================================================
# 3. RETRIEVAL
# ============================================================

def retrieval() -> dict:
    path = EVAL_DIR / "retrieval_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    splits = {}
    for split, block in data["splits"].items():
        splits[split] = {
            "n": block["n"],
            "configs": [{"name": name, **{k: block["overall"][name].get(k)
                                          for k in ("mrr@10", "mrr@10_ci95", "hit@1", "hit@5", "hit@10", "recall@20")}}
                        for name in data["configs"] if name in block["overall"]],
        }
    return {"created_at": data.get("created_at"), "k": data.get("k"), "splits": splits,
            "selected": data.get("selected_reranker", {}).get("config"), "notes": data.get("notes", {})}


# ============================================================
# 4. GUARDRAILS + TOKEN BUDGET + HEALTH
# ============================================================

def _tokens(usage: dict | None) -> int:
    usage = usage or {}
    return int(usage.get("total_tokens") or (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0))


def decisions() -> list[dict]:
    runs = []
    for path in sorted(EVAL_DIR.glob("end_to_end_results_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta, questions = data["meta"], data["questions"]
        scored = [q for q in questions if q.get("decision")]
        accepted = [q for q in scored if q["decision"] == "ACCEPT"]
        tokens = sum(_tokens(q.get("llm", {}).get("usage")) for q in scored)
        runs.append({
            "provider": meta["provider"], "model": meta["model"], "split": meta.get("split"),
            "finished_at": meta.get("finished_at"), "questions": len(scored),
            "decisions": dict(Counter(q["decision"] for q in scored)),
            "correct_by_decision": dict(Counter(q["decision"] for q in scored if q.get("answer_correct"))),
            "tokens": tokens,
            "tokens_per_accepted": round(tokens / len(accepted)) if tokens and accepted else None,
            "tokens_per_correct": round(tokens / sum(1 for q in scored if q.get("answer_correct")))
            if tokens and any(q.get("answer_correct") for q in scored) else None,
            "accuracy": data["metrics"]["answer_accuracy"]["rate"],
        })
    return runs


def token_budget(limit: int) -> dict:
    per_day: dict[str, dict] = {}
    for path in sorted(CACHE_DIR.glob("llm_*.jsonl")):
        provider = path.stem.removeprefix("llm_").split("__")[0]
        if provider == "offline":
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            day = (record.get("saved_at") or "")[:10]
            entry = per_day.setdefault(day, {"day": day, "tokens": 0, "calls": 0})
            entry["tokens"] += _tokens(record.get("usage"))
            entry["calls"] += 1
    days = [per_day[d] for d in sorted(per_day)]
    today = datetime.now().strftime("%Y-%m-%d")
    return {"limit": limit, "days": days, "today": today,
            "today_tokens": per_day.get(today, {}).get("tokens", 0),
            "total_tokens": sum(d["tokens"] for d in days), "total_calls": sum(d["calls"] for d in days),
            "note": "tokens recorded in the LLM replay cache (new calls only; replays cost nothing)"}


def _env() -> dict:
    values = {}
    for path in (ROOT.parent / ".env", ROOT / ".env"):
        if path.exists():
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.*)", line)
                if m:
                    values[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return {**values, **{k: v for k, v in os.environ.items() if k.startswith(("FINSAGE_", "GROQ_"))}}


def health(env: dict, live_ok: bool | None) -> list[dict]:
    checks = []

    try:
        with socket.create_connection(("127.0.0.1", 7687), timeout=2):
            neo4j = True
    except OSError:
        neo4j = False
    checks.append({"name": "Neo4j graph", "status": "good" if neo4j else "critical",
                   "detail": "bolt://127.0.0.1:7687 reachable" if neo4j else "not reachable - start neo4j.bat console"})

    provider = env.get("FINSAGE_LLM_PROVIDER", "offline")
    key = bool(env.get("GROQ_API_KEY")) if provider == "groq" else True
    checks.append({"name": "LLM provider", "status": "good" if key else "serious",
                   "detail": f"{provider} / {env.get('FINSAGE_GROQ_MODEL', '-') if provider == 'groq' else '-'}"
                             + ("" if key else " - API key missing")})

    cap = env.get("FINSAGE_EVAL_MAX_NEW")
    checks.append({"name": "Daily evaluation cap", "status": "good" if cap else "warning",
                   "detail": f"{cap} new LLM calls per run" if cap else "no cap set (FINSAGE_EVAL_MAX_NEW)"})

    caches = list(CACHE_DIR.glob("llm_*.jsonl"))
    checks.append({"name": "LLM replay cache", "status": "good" if caches else "warning",
                   "detail": f"{len(caches)} cache file(s)" if caches else "empty - every answer needs a new call"})

    path = EVAL_DIR / "verification_results.json"
    if path.exists():
        v = json.loads(path.read_text(encoding="utf-8"))
        good = v.get("acceptance_rate") == 1 and v.get("false_alarm_rate") == 0 and v.get("detection_rate") == 1
        checks.append({"name": "Verifier (controlled)", "status": "good" if good else "serious",
                       "detail": f"acceptance {v['acceptance_rate']:.0%}, false alarms {v['false_alarm_rate']:.0%}, "
                                 f"detection {v['detection_rate']:.0%}"})

    results = sorted(EVAL_DIR.glob("end_to_end_results_*.json"), key=lambda p: p.stat().st_mtime)
    if results:
        age = (datetime.now() - datetime.fromtimestamp(results[-1].stat().st_mtime)).days
        checks.append({"name": "Latest evaluation", "status": "good" if age <= 7 else "warning",
                       "detail": f"{results[-1].name}, {age} day(s) old"})

    if live_ok is not None:
        checks.append({"name": "Live audit / self-test", "status": "good" if live_ok else "critical",
                       "detail": "collected from the running pipeline" if live_ok else "failed - see console"})
    return checks


# ============================================================
# MAIN
# ============================================================

def collect(live: bool = True) -> dict:
    env = _env()
    limit = int(env.get("FINSAGE_GROQ_DAILY_TOKENS") or DEFAULT_DAILY_TOKEN_LIMIT)

    verifier = reasoner = None
    live_ok = None
    if live:
        try:
            from numeric_verifier import NumericVerifier
            verifier = NumericVerifier.load()
            reasoner = verifier.reasoner
            live_ok = True
        except Exception as error:                       # Neo4j down: keep the saved-file panels
            print(f"[warn] live collection skipped: {error}")
            live_ok = False

    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "error_matrix": error_matrix(verifier),
        "audit": audit_trails(reasoner, verifier) if reasoner else None,
        "retrieval": retrieval(),
        "decisions": decisions(),
        "tokens": token_budget(limit),
        "health": health(env, live_ok),
    }
    if reasoner:
        reasoner.graph.close()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect FinSage dashboard metrics")
    parser.add_argument("--no-live", action="store_true", help="saved files only; skip Neo4j-backed panels")
    args = parser.parse_args()

    metrics = collect(live=not args.no_live)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    em, audit = metrics["error_matrix"], metrics["audit"]
    print(f"Error matrix : {len(em['rows'])} error types, {em['controlled_answers']} controlled + "
          f"{em['self_test_answers']} self-test answers")
    if audit:
        print(f"Audit trails : {len(audit['trails'])} questions, {audit['traced_inputs']}/{audit['inputs']} inputs "
              f"traced to filing cell + chunk, {audit['verified_answers']} answers VERIFIED")
    print(f"Retrieval    : {', '.join(metrics['retrieval']['splits'])}")
    print(f"Decisions    : {[(r['provider'], r['split'], r['decisions']) for r in metrics['decisions']]}")
    t = metrics["tokens"]
    print(f"Tokens       : today {t['today_tokens']:,} / {t['limit']:,}, total {t['total_tokens']:,} in {t['total_calls']} calls")
    print(f"Saved {OUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
