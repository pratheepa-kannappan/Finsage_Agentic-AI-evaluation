"""
FinSage - Version comparison (POC section 20: the main result table)

Runs the SAME benchmark through each system version of the POC roadmap and
scores every version with the SAME metrics:

    V1  Basic RAG          FAISS over TEXT chunks only            -> LLM
    V2  Table RAG          FAISS over text + TABLE chunks         -> LLM
    V3  GraphRAG           FAISS + Neo4j graph (RRF)              -> LLM
    V4  Hybrid GraphRAG    FAISS + BM25 + Neo4j + cross-encoder   -> LLM
    V5  + Verification     V4 + calculation engine + evidence pack + numeric
                           verifier + citation guards   (generation/answer_generation.py)
    V6  Full FinSage       planner + retrieval / financial / comparison /
                           verification / answer agents (agents/agent_orchestrator.py)

V1-V4 use a plain RAG prompt (answer from the passages, cite [E#]); V5-V6 use
the FinSage prompt. Every version answers with the SAME LLM provider.

Metrics (ragas_metrics.py; the POC's RAGAS + project metrics)
    Faithfulness, Context Recall, Answer Relevancy        (RAGAS-style, deterministic)
    Numeric Accuracy      VERIFIED numerical claims / numerical claims
                          (numeric_verifier on the answer text, same for every version)
    Citation Accuracy     correct citations / citations
    Table Retrieval Acc.  numeric questions whose gold table was retrieved
    Answer Accuracy       gold figures / calculation / keywords present (end_to_end_evaluation)
    Hallucinated answers  a stated number contradicted by the filings (MISMATCH, not a
                          gold value) or any figure for an unsupported question
    Rejection accuracy    unsupported questions correctly refused

Fairness
    Questions are run version by version for each question, and the table is
    computed on the questions that EVERY selected version answered (paired).
    LLM answers are cached by exact prompt (shared with end_to_end_evaluation),
    and FINSAGE_EVAL_MAX_NEW caps NEW model calls per run - rerun daily to
    complete; already answered prompts replay at zero tokens.

Cost note: 6 versions x 57 questions = 342 answers (~6k tokens each with Groq).
Use --split heldout (25 questions) and the daily cap; --provider offline only
checks the harness (the template writer cannot read raw passages, so V1-V4
rows are meaningless offline).

Run from the FinSage root (Neo4j running):
    python src/evaluation/version_comparison.py --split heldout
    python src/evaluation/version_comparison.py --versions V1 V4 V6 --ids H01 H13 E01
    python src/evaluation/version_comparison.py --provider offline --limit 5     # harness check
    python src/evaluation/version_comparison.py --replay-only                      # re-score, 0 tokens
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
for sub in ("", "evaluation", "reasoning", "generation", "graph", "retrieval", "vectorstore", "embeddings",
            "reranking", "agents"):
    path = str(SRC_DIR / sub) if sub else str(SRC_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

from end_to_end_evaluation import (  # noqa: E402
    DOWN_RE, UP_RE, CachedLLM, expected_text, keyword_hit, llm_cache_path, load_benchmark, money_match,
    split_group, value_match, wilson,
)
from numeric_verifier import extract_numbers  # noqa: E402
from ragas_metrics import RagasStyleMetrics, is_refusal, table_retrieved  # noqa: E402

OUT_DIR = PROJECT_ROOT / "data" / "evaluation"
LOG_PATH = PROJECT_ROOT / "logs" / "version_comparison.log"
TOP_K = 8
MAX_PASSAGE_CHARS = 1400

VERSIONS = {
    "V1": ("Basic RAG", "FAISS over text chunks -> LLM"),
    "V2": ("Table RAG", "FAISS over text + table chunks -> LLM"),
    "V3": ("GraphRAG", "FAISS + Neo4j -> LLM"),
    "V4": ("Hybrid GraphRAG", "FAISS + BM25 + Neo4j + cross-encoder -> LLM"),
    "V5": ("+ Verification", "V4 + calculator + evidence pack + numeric verifier"),
    "V6": ("Full FinSage", "agentic: planner + 5 agents + verification gates"),
}

BASELINE_SYSTEM = """You are a financial analyst answering questions about the SEC Form 10-K filings of Apple Inc., Microsoft Corporation and Amazon.com, Inc. (fiscal years 2024 and 2025).
Answer only from the context passages provided with the question. After each sentence, cite the passage id(s) it uses, e.g. [E2].
If the context does not contain the answer, say that it is not available in the context and set insufficient_evidence to true.
Return one JSON object with: answer, citations (every id you cited), used_numbers (every number in the answer), insufficient_evidence (true/false), reasoning_summary (one sentence)."""


# ============================================================
# SYSTEMS
# ============================================================

class Systems:
    """Loads the shared stack once; one answer function per version."""

    def __init__(self, provider: str | None, max_new: int | None, replay_only: bool, fresh: bool):
        from hybrid_graph_retriever import HybridGraphRetriever
        from hybrid_retriever import HybridRetriever
        from llm_client import get_provider
        from numeric_verifier import NumericVerifier
        from numerical_reasoning import NumericalReasoner
        from reranking.cross_encoder_reranker import RerankedRetriever

        self.hybrid = HybridRetriever.load(use_graph=True)
        if self.hybrid.graph is None:
            raise RuntimeError("Neo4j is not reachable: start it before running the comparison.")
        self.pipeline = RerankedRetriever.load(retriever=HybridGraphRetriever(self.hybrid))
        self.reasoner = NumericalReasoner(self.hybrid.graph)
        self.verifier = NumericVerifier(self.reasoner)

        inner = get_provider(provider)
        self.provider, self.model = inner.name, inner.model
        if inner.name == "offline":
            self.llm = inner
        else:
            path = llm_cache_path(inner.name, inner.model)
            if fresh and path.exists():
                path.rename(path.with_suffix(f".{datetime.now():%Y%m%d-%H%M%S}.bak"))
            self.llm = CachedLLM(inner, path, replay_only=replay_only, max_new=max_new)
        self._pipeline_answerer = None
        self._orchestrator = None

    def close(self) -> None:
        self.hybrid.graph.close()

    # ---------- V1-V4: plain RAG ----------

    def retrieve(self, version: str, question: str) -> list[dict]:
        if version == "V1":
            hits = self.hybrid.search(question, top_k=TOP_K, retrievers=("faiss",), auto_filters=False,
                                      use_hints=False, chunk_type="text")
        elif version == "V2":
            hits = self.hybrid.search(question, top_k=TOP_K, retrievers=("faiss",), auto_filters=False, use_hints=False)
        elif version == "V3":
            hits = self.hybrid.search(question, top_k=TOP_K, retrievers=("faiss", "graph"), auto_filters=True,
                                      use_hints=True)
        else:
            hits = [h for h in self.pipeline.retrieve(question, top_k=TOP_K)["reranked"]]
        contexts = []
        for n, hit in enumerate(hits[:TOP_K], start=1):
            kind = hit.get("chunk_type") or str(hit.get("candidate_type", "chunk_text")).replace("chunk_", "")
            text = re.sub(r"\s+", " ", hit.get("content") or hit.get("text") or "")[:MAX_PASSAGE_CHARS]
            contexts.append({"id": f"E{n}", "text": text, "kind": "table" if kind in ("table", "graph_fact") else kind,
                             "company": hit.get("company_id"), "fiscal_year": hit.get("fiscal_year"),
                             "filing_year": hit.get("fiscal_year"), "table_id": hit.get("table_id"),
                             "title": hit.get("table_title") or hit.get("section") or "",
                             "source": hit.get("chunk_id") or ", ".join(hit.get("citations", [])[:2])})
        return contexts

    def answer_rag(self, version: str, question: str) -> dict:
        from evidence_formatter import EvidencePack
        from prompt_builder import ANSWER_SCHEMA

        started = time.perf_counter()
        contexts = self.retrieve(version, question)
        retrieval_ms = round((time.perf_counter() - started) * 1000)
        block = "\n".join(f'<passage id="{c["id"]}" company="{c["company"] or "-"}" fiscal_year="{c["fiscal_year"] or "-"}">'
                          f'{c["title"]} {c["text"]}</passage>' for c in contexts)
        pack = EvidencePack(question=question, intent="qualitative", reasoning_status="baseline", companies=[], years=[],
                            passages=[{"id": c["id"], "kind": c["kind"], "company": c["company"],
                                       "fiscal_year": c["fiscal_year"], "title": c["title"], "source": c["source"],
                                       "chunk_ids": [], "text": c["text"]} for c in contexts])
        request = {"system": BASELINE_SYSTEM, "user": f"<question>{question}</question>\n<context>\n{block}\n</context>",
                   "schema": ANSWER_SCHEMA, "pack": pack}
        response = self.llm.generate(request)
        parsed = response.parsed
        return {"answer": parsed.get("answer", ""), "citations": parsed.get("citations", []),
                "refused": bool(parsed.get("insufficient_evidence")) or is_refusal(parsed.get("answer", "")),
                "contexts": contexts, "latency_ms": retrieval_ms + (response.latency_ms or 0),
                "replayed": getattr(response, "replayed", False)}

    # ---------- V5: auditable pipeline ----------

    def answer_pipeline(self, question: str) -> dict:
        from answer_generation import FinSageAnswerer

        if self._pipeline_answerer is None:
            self._pipeline_answerer = FinSageAnswerer(self.pipeline, self.reasoner, self.verifier, self.llm)
        result = self._pipeline_answerer.answer(question)
        if result.generation_fallback:
            raise LLMUnavailable("; ".join(result.issues[:1]))
        timings = dict(result.timings_ms)
        timings["generation"] = result.llm.latency_ms or 0
        return {"answer": result.draft, "citations": result.llm.parsed.get("citations", []),
                "refused": result.decision == "INSUFFICIENT", "contexts": pack_contexts(result.pack),
                "latency_ms": sum(v for v in timings.values() if v), "decision": result.decision,
                "replayed": getattr(result.llm, "replayed", False)}

    # ---------- V6: agents ----------

    def answer_agents(self, question: str) -> dict:
        import agent_orchestrator as ao
        from query_planner import QueryPlanner

        if self._orchestrator is None:
            planner = QueryPlanner(self.reasoner)
            agents, missing = ao.load_agents(planner, provider="offline")
            if missing:
                raise RuntimeError("agents missing: " + "; ".join(missing))
            agents["retrieval"]._retriever = self.pipeline          # share the loaded retrieval stack
            agents["answer"].llm = self.llm                          # same LLM (and cache) as every version
            self._orchestrator = ao.AgentOrchestrator(planner, agents)
        started = time.perf_counter()
        response = self._orchestrator.run(question)
        context = self._orchestrator.last_context
        answer = next((r for r in context.results.values() if r.action == "generate_answer"), None)
        if answer is not None and answer.ok and answer.output.get("llm", {}).get("fallback_reason"):
            raise LLMUnavailable(answer.output["llm"]["fallback_reason"])
        output = answer.output if answer is not None and answer.ok else {}
        llm_ms = (output.get("llm") or {}).get("latency_ms") or 0
        return {"answer": output.get("answer", ""), "citations": output.get("citations", []),
                "refused": response.status == "INSUFFICIENT",
                "contexts": pack_contexts(output["pack"]) if output.get("pack") else [],
                "latency_ms": round((time.perf_counter() - started) * 1000) + llm_ms, "decision": response.status,
                "replayed": None}

    def answer(self, version: str, question: str) -> dict:
        if version in ("V1", "V2", "V3", "V4"):
            return self.answer_rag(version, question)
        return self.answer_pipeline(question) if version == "V5" else self.answer_agents(question)


class LLMUnavailable(Exception):
    pass


def pack_contexts(pack) -> list[dict]:
    """Evidence pack -> context items (facts carry their table cell; passages their text)."""
    items = []
    for f in pack.facts:
        cell = str(f.get("cell") or "")
        table = re.match(r"T(\d+):", cell)
        filing = re.search(r"-(\d{4})-10k", str(f.get("filing") or ""))
        items.append({"id": f["id"], "kind": "fact", "company": f.get("company_id"),
                      "text": f"{f['company']} {f['metric']} FY{f['period_year']} = {f['value_text']}",
                      "table_id": int(table.group(1)) if table else None,
                      "filing_year": int(filing.group(1)) if filing else None})
    for c in pack.calculations:
        items.append({"id": c["id"], "kind": "calc", "company": None,
                      "text": f"{c['label']}: {c['formula']} = {c['display']}"})
    for p in pack.passages:
        items.append({"id": p["id"], "kind": "table" if p.get("kind") == "table" else p.get("kind"),
                      "company": p.get("company"), "text": p.get("text", ""), "table_id": None,
                      "filing_year": p.get("fiscal_year")})
    return items


# ============================================================
# SCORING (identical for every version)
# ============================================================

def gold_values(item: dict) -> list[tuple[Decimal, str]]:
    if item["type"] == "numeric":
        return [(e["value"], "money") for e in item["expected"]]
    if item["type"] == "calculation":
        return [(Decimal(i[3]), "money") for i in item["calc"]["inputs"]]
    return []


def table_requirements(item: dict) -> list[dict]:
    if item["type"] != "numeric":
        return []
    out = []
    for e in item["expected"]:
        table = re.match(r"T(\d+):", e["cell"])
        filing = re.search(r"-(\d{4})-10k", e["filing"])
        out.append({"company": e["company"], "table_id": int(table.group(1)) if table else None,
                    "filing_year": int(filing.group(1)) if filing else None, "raw": e["raw"]})
    return out


def answer_correct(item: dict, text: str, refused: bool, cited: list) -> tuple[bool, str]:
    numbers = extract_numbers(text)
    if item["type"] == "unsupported":
        ok = refused and not numbers
        return ok, "" if ok else ("stated figures" if numbers else "not refused")
    if refused and not numbers:
        return False, "refused an answerable question"
    if item["type"] == "numeric":
        missing = [e for e in item["expected"] if not any(money_match(n, e["value"]) for n in numbers)]
        if missing:
            return False, f"missing {len(missing)} gold figure(s)"
        if item["category"] == "year_comparison":
            new, old = sorted(item["expected"], key=lambda e: e["year"])[::-1][:2]
            if not (UP_RE if new["value"] > old["value"] else DOWN_RE).search(text):
                return False, "wrong or missing direction"
        return True, ""
    if item["type"] == "calculation":
        ok = any(value_match(n, item["calc"]["value"], item["calc"]["kind"]) for n in numbers)
        return ok, "" if ok else "expected result not stated"
    keywords = item["keywords"]
    need = len(keywords) if len(keywords) <= 2 else math.ceil(len(keywords) / 2)
    found = sum(bool(keyword_hit(text, k)) for k in keywords)
    ok = found >= need and bool(cited)
    return ok, "" if ok else f"keywords {found}/{len(keywords)}" + ("" if cited else ", no citation")


def score(item: dict, out: dict, systems: Systems, metrics: RagasStyleMetrics) -> dict:
    text, contexts, cited = out["answer"], out["contexts"], out["citations"]
    correct, reason = answer_correct(item, text, out["refused"], cited)

    report = systems.verifier.verify(text, question=item["question"]) if extract_numbers(text) else None
    claims = report.claims if report else []
    golds = gold_values(item) + ([(item["calc"]["value"], item["calc"]["kind"])] if item["type"] == "calculation" else [])
    contradicted = [c for c in claims if c.status == "MISMATCH"
                    and not any(value_match(c.claim.number, v, k if k != "money" else "money") for v, k in golds)]
    hallucinated = bool(contradicted) or (item["type"] == "unsupported" and bool(extract_numbers(text)))

    faith = metrics.faithfulness(text, contexts) if not out["refused"] else {"score": None}
    citations = metrics.citation_accuracy(text, contexts)
    recall = metrics.context_recall(gold_values(item), item.get("keywords") or [], contexts, keyword_hit) \
        if item["type"] != "unsupported" else None

    return {
        "answer_correct": correct, "reason": reason, "refused": out["refused"],
        "numeric_claims": len(claims), "numeric_verified": sum(c.status == "VERIFIED" for c in claims),
        "hallucinated": hallucinated, "faithfulness": faith["score"],
        "answer_relevancy": metrics.answer_relevancy(item["question"], text) if text and not out["refused"] else None,
        "context_recall": recall, "citation_correct": citations["correct"], "citation_total": citations["total"],
        "table_retrieved": table_retrieved(table_requirements(item), contexts),
        "latency_s": round(out["latency_ms"] / 1000, 2), "answer": text, "decision": out.get("decision"),
        "contexts": len(contexts),
    }


# ============================================================
# AGGREGATION + REPORT
# ============================================================

def mean(values):
    values = [v for v in values if v is not None]
    return (sum(values) / len(values)) if values else None


def ratio(k, n):
    return (k / n) if n else None


def aggregate(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["type"] != "unsupported"]
    unsupported = [r for r in rows if r["type"] == "unsupported"]
    claims = sum(r["numeric_claims"] for r in rows)
    cites = sum(r["citation_total"] for r in rows)
    tables = [r["table_retrieved"] for r in rows if r["table_retrieved"] is not None]
    k = sum(r["answer_correct"] for r in rows)
    low, high = wilson(k, len(rows))
    return {
        "n": len(rows),
        "faithfulness": mean(r["faithfulness"] for r in rows),
        "context_recall": mean(r["context_recall"] for r in answerable),
        "answer_relevancy": mean(r["answer_relevancy"] for r in rows),
        "numeric_accuracy": ratio(sum(r["numeric_verified"] for r in rows), claims),
        "numeric_claims": claims,
        "citation_accuracy": ratio(sum(r["citation_correct"] for r in rows), cites),
        "citations": cites,
        "table_retrieval_accuracy": ratio(sum(tables), len(tables)),
        "answer_accuracy": ratio(k, len(rows)), "answer_accuracy_ci95": [round(low, 3), round(high, 3)],
        "hallucinated_answers": sum(r["hallucinated"] for r in rows),
        "rejection_accuracy": ratio(sum(r["answer_correct"] for r in unsupported), len(unsupported)),
        "mean_latency_s": mean(r["latency_s"] for r in rows),
    }


def fmt(value, percent=True) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%" if percent else f"{value:.3f}"


def write_report(per_version: dict, summary: dict, meta: dict, log) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "version_comparison.json").write_text(
        json.dumps({"meta": meta, "summary": summary, "questions": per_version}, indent=2, default=str,
                   ensure_ascii=False), encoding="utf-8")
    with (OUT_DIR / "version_comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["version", "system", "n", "faithfulness", "context_recall", "answer_relevancy",
                         "numeric_accuracy", "citation_accuracy", "table_retrieval_accuracy", "answer_accuracy",
                         "hallucinated_answers", "rejection_accuracy", "mean_latency_s"])
        for v, s in summary.items():
            writer.writerow([v, VERSIONS[v][0], s["n"]] + [s[k] for k in (
                "faithfulness", "context_recall", "answer_relevancy", "numeric_accuracy", "citation_accuracy",
                "table_retrieval_accuracy", "answer_accuracy", "hallucinated_answers", "rejection_accuracy",
                "mean_latency_s")])

    header = ("| System | n | Faithfulness | Context Recall | Answer Relevancy | Numeric Accuracy | "
              "Citation Accuracy | Table Retrieval | Answer Accuracy | Hallucinated | Rejection | Latency |")
    lines = ["# FinSage version comparison (POC section 20)", "",
             f"Run {meta['finished_at']} | LLM `{meta['provider']}` / `{meta['model']}` | split `{meta['split']}` | "
             f"paired questions: {meta['paired_questions']}", "",
             "Same questions, same LLM and same metrics for every version. Faithfulness / Context Recall / Answer "
             "Relevancy are RAGAS-style deterministic metrics (src/evaluation/ragas_metrics.py).", "",
             header, "|" + "---|" * 12]
    for v, s in summary.items():
        latency = f"{s['mean_latency_s']:.1f} s" if s["mean_latency_s"] is not None else "n/a"
        lines.append(f"| {v} {VERSIONS[v][0]} | {s['n']} | {fmt(s['faithfulness'])} | {fmt(s['context_recall'])} | "
                     f"{fmt(s['answer_relevancy'], False)} | {fmt(s['numeric_accuracy'])} ({s['numeric_claims']}) | "
                     f"{fmt(s['citation_accuracy'])} ({s['citations']}) | {fmt(s['table_retrieval_accuracy'])} | "
                     f"{fmt(s['answer_accuracy'])} | {s['hallucinated_answers']} | {fmt(s['rejection_accuracy'])} | "
                     f"{latency} |")
    if meta["provider"] == "offline":
        lines += ["", "**Offline provider: harness check only.** The template writer cannot read raw passages, so "
                      "the V1-V4 rows do not measure those systems. Run with an LLM provider for results."]
    if meta.get("incomplete"):
        lines += ["", f"**Incomplete:** {meta['incomplete']}"]
    (OUT_DIR / "version_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for line in lines:
        log(line)


class Log:
    def __init__(self, path: Path, quiet: bool):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file, self.quiet = path.open("w", encoding="utf-8"), quiet

    def __call__(self, text: str = "", console: bool = True) -> None:
        self.file.write(text + "\n")
        self.file.flush()
        if console and not self.quiet:
            print(text, flush=True)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="FinSage version comparison (POC section 20)")
    parser.add_argument("--versions", nargs="+", default=list(VERSIONS), choices=list(VERSIONS))
    parser.add_argument("--split", choices=["all", "tuning", "heldout", "e2e"], default="all")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--provider", choices=["groq", "ollama", "claude", "offline"])
    parser.add_argument("--max-new", type=int, help="cap on NEW LLM calls this run (default FINSAGE_EVAL_MAX_NEW)")
    parser.add_argument("--replay-only", action="store_true", help="score only cached answers (0 tokens)")
    parser.add_argument("--fresh", action="store_true", help="ignore the LLM replay cache")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    items = load_benchmark()
    if args.split != "all":
        items = [i for i in items if split_group(i) == args.split]
    if args.ids:
        wanted = {x.upper() for x in args.ids}
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No questions selected.")

    log = Log(LOG_PATH, args.quiet)
    max_new = args.max_new if args.max_new is not None else int(os.environ.get("FINSAGE_EVAL_MAX_NEW") or 0)
    systems = Systems(args.provider, max_new or None, args.replay_only, args.fresh)
    metrics = RagasStyleMetrics()
    started_at = datetime.now().isoformat(timespec="seconds")
    log(f"FinSage version comparison | {started_at} | {systems.provider}/{systems.model} | versions "
        f"{' '.join(args.versions)} | {len(items)} questions | cap {max_new or 'none'}")

    rows: dict[str, list[dict]] = {v: [] for v in args.versions}
    skipped: dict[str, set] = {v: set() for v in args.versions}
    incomplete = None
    try:
        for index, item in enumerate(items, start=1):
            log(f"\nQuestion {index:02d} [{item['id']} | {item['category']}] {item['question']}")
            log(f"  expected: {expected_text(item)}")
            for version in args.versions:
                try:
                    out = systems.answer(version, item["question"])
                except LLMUnavailable as error:
                    skipped[version].add(item["id"])
                    log(f"  {version}: SKIPPED ({str(error)[:120]})")
                    if "daily limit" in str(error):
                        incomplete = str(error)
                    continue
                except Exception as error:                     # llm_client.LLMError from the cache cap / provider
                    if type(error).__name__ == "LLMError":
                        skipped[version].add(item["id"])
                        log(f"  {version}: SKIPPED ({str(error)[:120]})")
                        continue
                    raise
                record = {"id": item["id"], "split": item["split"], "category": item["category"], "type": item["type"],
                          "question": item["question"], **score(item, out, systems, metrics)}
                rows[version].append(record)
                log(f"  {version} {VERSIONS[version][0]:<16} {'CORRECT' if record['answer_correct'] else 'wrong  '}"
                    f" faith {fmt(record['faithfulness'])} recall {fmt(record['context_recall'])} "
                    f"num {record['numeric_verified']}/{record['numeric_claims']} "
                    f"cite {record['citation_correct']}/{record['citation_total']}"
                    + (" HALLUCINATED" if record["hallucinated"] else "") + f" | {record['answer'][:110]}")
            if incomplete:
                log(f"\n[STOP] {incomplete} - rerun later; cached answers replay for free.")
                break
    finally:
        systems.close()

    # paired: only questions every selected version answered
    common = set.intersection(*({r["id"] for r in rows[v]} for v in args.versions)) if rows else set()
    summary = {v: aggregate([r for r in rows[v] if r["id"] in common]) for v in args.versions}
    missing = len(items) - len(common)
    meta = {"provider": systems.provider, "model": systems.model, "split": args.split, "versions": args.versions,
            "questions": len(items), "paired_questions": len(common), "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "incomplete": (f"{missing} question(s) not answered by every version (cap / limit) - run again to complete"
                           if missing else None) or incomplete}
    log("")
    write_report(rows, summary, meta, log)
    log(f"\nSaved data/evaluation/version_comparison.(md|csv|json) and {LOG_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
