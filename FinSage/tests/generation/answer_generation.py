"""
FinSage - Answer Generation (POC: end-to-end question answering)

Purpose
-------
Run the full FinSage pipeline for one question and return an auditable answer.

    question
       |
    1. retrieval      FAISS + BM25 + Neo4j (RRF) -> evidence-aware cross-encoder
       |                                            (reranking/cross_encoder_reranker.py)
    2. reasoning      numerical_reasoning.py -> calculation_engine.py
       |              (lookup / calculation / qualitative; validated facts)
    3. evidence pack  generation/evidence_formatter.py (verified facts, calculations,
       |              passages, gaps, allowed numbers)
    4. prompt         generation/prompt_builder.py (rules, CoT procedure, few-shot, schema)
       |
    5. LLM            generation/llm_client.py (Claude Opus 5.5, or offline template)
       |
    6. guards         citation ids exist; numbers stay inside <allowed_numbers>; an open
       |              change / comparison question states its base figures
       |
    7. verification   reasoning/numeric_verifier.py: every number re-checked against
       |              the filings (VERIFIED / MISMATCH / UNVERIFIED / NO_NUMERIC_CLAIMS)
       v
    FinSageAnswer     answer + decision (ACCEPT / FLAG) + annotated answer + sources

Decision policy (no automatic regeneration yet - by design, so "with" and
"without" verification can be compared in the evaluation):
    ACCEPT        verification VERIFIED, or a qualitative answer without figures
    INSUFFICIENT  the model said the evidence does not answer the question and
                  stated no figure (a correct abstention, e.g. a company outside the corpus)
    FLAG          UNVERIFIED numbers, numbers outside the allowed list, unknown
                  citations, a numeric question answered without figures, an open
                  change / comparison answer without its base figures, or MISMATCH
                  (the answer is returned with a visible warning and the annotation)

Run from the FinSage root (Neo4j running):

    python src/generation/answer_generation.py --question "What was Apple's revenue growth from 2024 to 2025?"
    python src/generation/answer_generation.py --question "..." --provider offline
    python src/generation/answer_generation.py --test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
for sub in ("", "graph", "reasoning", "reranking", "generation"):
    sys.path.insert(0, str(SRC_DIR / sub) if sub else str(SRC_DIR))

from evidence_formatter import EvidencePack, build_evidence_pack, money_forms  # noqa: E402
from llm_client import LLMError, LLMResponse, OfflineProvider, get_provider  # noqa: E402
from numeric_verifier import NumericVerifier, VerificationReport, extract_numbers  # noqa: E402
from numerical_reasoning import NumericalReasoner  # noqa: E402
from prompt_builder import build_request  # noqa: E402

DEFAULT_TOP_K = 10


# ============================================================
# RESULT
# ============================================================

@dataclass
class FinSageAnswer:
    question: str
    answer: str                         # final text shown to the user (with warning if flagged)
    draft: str                          # LLM answer as generated
    decision: str                       # ACCEPT | INSUFFICIENT | FLAG
    verification: VerificationReport
    pack: EvidencePack
    llm: LLMResponse
    issues: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    generation_fallback: bool = False

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "decision": self.decision,
            "verification_status": self.verification.overall_status,
            "verification": self.verification.to_dict(),
            "issues": self.issues,
            "sources": self.sources,
            "insufficient_evidence": self.llm.parsed.get("insufficient_evidence"),
            "reasoning_summary": self.llm.parsed.get("reasoning_summary"),
            "llm": {"provider": self.llm.provider, "model": self.llm.model, "usage": self.llm.usage,
                    "latency_ms": self.llm.latency_ms, "served_by_fallback": self.llm.served_by_fallback,
                    "request_id": self.llm.request_id, "generation_fallback": self.generation_fallback},
            "evidence_pack": self.pack.to_dict(),
            "timings_ms": self.timings_ms,
        }

    def print(self) -> None:
        print("\n" + "=" * 90)
        print(f"Q: {self.question}")
        print("=" * 90)
        print(self.answer)
        print("-" * 90)
        print(f"Decision: {self.decision}   verification: {self.verification.overall_status} {self.verification.counts}"
              f"   model: {self.llm.model}" + ("  (offline fallback)" if self.generation_fallback else ""))
        if self.issues:
            print("Issues  : " + " | ".join(self.issues))
        print("Sources :")
        for s in self.sources:
            print(f"  [{s['id']}] {s['description']}")
        if self.verification.claims:
            print(f"Checked : {self.verification.annotated}")
        print(f"Timing  : {self.timings_ms}")


# ============================================================
# PIPELINE
# ============================================================

def _normalize_number(text: str) -> str:
    return re.sub(r"[^\d.]", "", text).rstrip(".")


# Open change / comparison questions ("How did X change ...", "Compare A and B ...") need the
# figures the change is computed from; a question asking for the derived number itself
# ("What was the revenue growth?", "By how much ...?") is answered completely by that number.
OPEN_CHANGE_QUESTION = r"\bhow (?:did|does|has|have)\b.*\b(?:change|compare|evolve|develop)\b|\bcompare\b"
SPECIFIC_DERIVED_QUESTION = r"\bby (?:what|how much)\b"
BASE_FIGURE_OPERATIONS = {"percentage_change", "difference", "percentage_point_change", "compare", "growth_series"}


def missing_base_figures(answer: str, pack: EvidencePack) -> list[str]:
    """Verified input facts of a change / comparison that an open question's answer leaves out."""

    question = (pack.question or "").lower()
    if not re.search(OPEN_CHANGE_QUESTION, question) or re.search(SPECIFIC_DERIVED_QUESTION, question):
        return []

    stated = {_normalize_number(n.text) for n in extract_numbers(answer)}
    facts = {f["id"]: f for f in pack.facts}
    missing = []
    for calc in pack.calculations:
        if calc["operation"] not in BASE_FIGURE_OPERATIONS:
            continue
        for ref in calc["inputs"]:
            fact = facts.get(ref)
            if fact is None or ref in missing:
                continue
            _, forms = money_forms(fact["value"], fact.get("unit"))
            if not stated & {_normalize_number(form) for form in forms}:
                missing.append(ref)
    return [f"{facts[ref]['company']} {facts[ref]['metric']} FY{facts[ref]['period_year']} [{ref}]" for ref in missing]


class FinSageAnswerer:

    def __init__(self, retriever, reasoner: NumericalReasoner, verifier: NumericVerifier, llm):
        self.retriever = retriever          # reranking.cross_encoder_reranker.RerankedRetriever
        self.reasoner = reasoner
        self.verifier = verifier
        self.llm = llm

    @classmethod
    def load(cls, provider: str | None = None) -> "FinSageAnswerer":
        from cross_encoder_reranker import RerankedRetriever

        retriever = RerankedRetriever.load()
        graph = retriever.retriever.hybrid.graph
        if graph is None:
            raise RuntimeError("Neo4j is not reachable: start it before running the full pipeline.")

        reasoner = NumericalReasoner(graph)        # share one Neo4j connection
        return cls(retriever, reasoner, NumericVerifier(reasoner), get_provider(provider))

    def close(self) -> None:
        self.reasoner.graph.close()

    # ---------- guards ----------

    @staticmethod
    def _guards(parsed: dict, pack: EvidencePack) -> list[str]:
        issues = []

        cited = set(re.findall(r"\[([FCE]\d+)\]", parsed.get("answer", ""))) | set(parsed.get("citations", []))
        unknown = sorted(cited - pack.ids)
        if unknown:
            issues.append(f"cites unknown evidence ids {unknown}")

        allowed = {_normalize_number(a) for a in pack.allowed_numbers}
        outside = []
        for n in extract_numbers(parsed.get("answer", "")):
            if _normalize_number(n.text) and _normalize_number(n.text) not in allowed:
                outside.append(n.text)
        if outside:
            issues.append(f"numbers outside the allowed list: {outside}")

        if pack.intent != "qualitative" and pack.facts and not extract_numbers(parsed.get("answer", "")):
            issues.append("numeric question answered without any figure")
        else:
            missing = missing_base_figures(parsed.get("answer", ""), pack)
            if missing:
                issues.append(f"incomplete: the change / comparison omits its base figures {missing}")

        return issues

    # ---------- evidence (steps 1-3) ----------

    def evidence(self, question: str, top_k: int = DEFAULT_TOP_K, timings: dict | None = None):
        """retrieve + rerank -> numerical reasoning -> evidence pack."""

        timings = {} if timings is None else timings

        started = time.perf_counter()
        retrieval = self.retriever.retrieve(question, top_k=top_k)
        timings["retrieval_rerank"] = round((time.perf_counter() - started) * 1000)

        started = time.perf_counter()
        reasoning = self.reasoner.reason(question, retrieval=retrieval)
        pack = build_evidence_pack(question, retrieval, reasoning)
        timings["reasoning_evidence"] = round((time.perf_counter() - started) * 1000)

        return retrieval, reasoning, pack

    # ---------- answer ----------

    def answer(self, question: str, top_k: int = DEFAULT_TOP_K) -> FinSageAnswer:

        timings = {}
        _retrieval, reasoning, pack = self.evidence(question, top_k, timings)

        started = time.perf_counter()
        request = build_request(pack)
        generation_fallback = False
        issues: list[str] = []
        try:
            llm_response = self.llm.generate(request)
        except LLMError as error:
            # Keep the system usable: answer from the evidence without an LLM, and say so.
            issues.append(f"LLM unavailable ({error}); template answer used")
            llm_response = OfflineProvider().generate(request)
            generation_fallback = True
        timings["generation"] = round((time.perf_counter() - started) * 1000)

        draft = llm_response.parsed.get("answer", "").strip()
        issues += self._guards(llm_response.parsed, pack)

        started = time.perf_counter()
        report = self.verifier.verify(draft, context=reasoning)
        timings["verification"] = round((time.perf_counter() - started) * 1000)

        # ---------- decision ----------
        status = report.overall_status
        accept = (
            (status == "VERIFIED" or (status == "NO_NUMERIC_CLAIMS" and pack.intent == "qualitative"))
            and not issues
        )
        abstained = (llm_response.parsed.get("insufficient_evidence") and status == "NO_NUMERIC_CLAIMS" and not issues)
        decision = "ACCEPT" if accept else "INSUFFICIENT" if abstained else "FLAG"

        final = draft
        if status == "MISMATCH":
            wrong = [f"{c.claim.number.text} (filings: {c.authoritative_value})" for c in report.claims if c.status == "MISMATCH"]
            final += "\n\n⚠ Verification failed for: " + "; ".join(wrong) + ". Use the figures from the cited filing cells."
        elif decision == "FLAG":
            reasons = issues + ([f"{report.counts['UNVERIFIED']} figure(s) could not be verified"]
                                if report.counts.get("UNVERIFIED") else [])
            if status == "NO_NUMERIC_CLAIMS" and pack.intent != "qualitative":
                reasons.append("no verified figure in the answer")
            final += "\n\n⚠ Not fully verified: " + "; ".join(reasons) + "."

        # ---------- sources ----------
        sources = []
        cited = []
        for ref in re.findall(r"\[([FCE]\d+)\]", draft) + llm_response.parsed.get("citations", []):
            if ref not in cited:
                cited.append(ref)
        for ref in cited:
            item = pack.source_of(ref)
            if item is None:
                continue
            if ref.startswith("F"):
                desc = (f"{item['company']} {item['metric']} FY{item['period_year']} = {item['value']} {item['unit']} "
                        f"- {item['filing']}, cell {item['cell']}, chunk {item['chunk']}")
            elif ref.startswith("C"):
                desc = f"{item['label']}: {item['formula']}" + (f" (inputs {', '.join(item['inputs'])})" if item["inputs"] else "")
            else:
                desc = f"{item['kind']} {item['source']} ({item['company'] or '-'} FY{item['fiscal_year'] or '-'}) {item['title'][:60]}"
            sources.append({"id": ref, "description": desc})

        return FinSageAnswer(
            question=question, answer=final, draft=draft, decision=decision, verification=report,
            pack=pack, llm=llm_response, issues=issues, sources=sources, timings_ms=timings,
            generation_fallback=generation_fallback,
        )


# ============================================================
# CLI / SMOKE TEST
# ============================================================

TEST_QUESTIONS = [
    "What was Apple's revenue in fiscal 2025?",
    "What was Apple's revenue growth from 2024 to 2025?",
    "Compare Apple and Microsoft net income in 2025",
    "What was Amazon's gross margin percentage in 2025?",
    "Which companies did Microsoft acquire?",
    "What cybersecurity risks does Microsoft describe?",
    "What was Tesla's revenue in 2025?",
]


def main():

    parser = argparse.ArgumentParser(description="FinSage end-to-end answer generation")
    parser.add_argument("--question")
    parser.add_argument("--provider", choices=["groq", "ollama", "claude", "offline"],
                        help="default: FINSAGE_LLM_PROVIDER in .env, else the first provider with a key, else offline")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--test", action="store_true", help="run the smoke-test questions")
    args = parser.parse_args()

    answerer = FinSageAnswerer.load(args.provider)
    print(f"[INFO] LLM provider: {answerer.llm.name} ({answerer.llm.model})")

    questions = [args.question] if args.question else []
    if args.test or not questions:
        questions += TEST_QUESTIONS

    try:
        decisions = []
        for question in questions:
            result = answerer.answer(question, top_k=args.top_k)
            decisions.append((question, result.decision, result.verification.overall_status))
            if args.json:
                print(json.dumps(result.to_dict(), indent=2, default=str, ensure_ascii=False))
            else:
                result.print()

        if len(questions) > 1:
            print("\nSummary:")
            for question, decision, status in decisions:
                print(f"  {decision:<12} {status:<18} {question}")
    finally:
        answerer.close()


if __name__ == "__main__":
    main()
