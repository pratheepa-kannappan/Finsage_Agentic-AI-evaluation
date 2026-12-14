"""
FinSage - agents/common.py

Adapters between agent results (AgentResult.output) and the EXISTING FinSage
types, so every agent reuses the original modules instead of re-implementing
them:

    operand_from_result()   fact / calculation result -> calculation_engine.Operand
    engine_inputs()         a task's operands + keyword arguments for engine.calculate()
    reasoning_context()     verified facts + calculations -> numerical_reasoning.ReasoningResult
                            (what evidence_formatter and numeric_verifier already accept)
    retrieval_context()     verified passages / graph relations -> the RerankedRetriever
                            "reranked" candidate format (what evidence_formatter accepts)
    filing_year()           "apple-2025-10k" -> 2025

No financial value is created here: values only move between types.
"""

from __future__ import annotations

import sys
from pathlib import Path

AGENTS_DIR = Path(__file__).resolve().parent
SRC_DIR = AGENTS_DIR.parent
for sub in ("", "graph", "reasoning", "generation", "reranking", "retrieval"):
    path = str(SRC_DIR / sub) if sub else str(SRC_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

from calculation_engine import Operand  # noqa: E402
from numerical_reasoning import Calculation, Check, QueryPlan, ReasoningResult  # noqa: E402


def filing_year(filing_id: str | None) -> int | None:
    try:
        return int(str(filing_id).rsplit("-", 2)[-2])
    except (ValueError, IndexError):
        return None


def operand_from_result(result, period=None) -> Operand:
    """Operand for the engine from a fetched fact or from an earlier calculation."""
    out = result.output
    if result.action == "fetch_fact":
        return Operand.from_fact(out["fact"])
    engine_result = out["engine_result"]
    return Operand(engine_result.value, unit=engine_result.unit,
                   scale=(engine_result.details or {}).get("scale", 1) or 1,
                   label=out.get("label", ""), company=out.get("company"),
                   period=period if period is not None else out.get("period"))


def engine_inputs(task, inputs: dict) -> tuple[str, list[Operand], dict]:
    """(operation, operands in the planned order, kwargs) for calculation_engine.calculate()."""
    operation = task.params["operation"]
    operands = [operand_from_result(inputs[tid]) for tid in task.params["inputs"]]
    kwargs = {}
    if operation == "cagr":
        years = task.params.get("years") or []
        kwargs["years"] = years[-1] - years[0]
        operands = [operands[0], operands[-1]]
    return operation, operands, kwargs


def calculation_label(task) -> str:
    text = task.description
    for prefix in ("Calculate ", "Compare "):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def reasoning_context(question: str, plan: QueryPlan, results: list, reasoner) -> ReasoningResult:
    """ReasoningResult holding only the VERIFIED facts and calculations given."""
    context = ReasoningResult(question=question, plan=plan)
    for result in results:
        if result.action == "fetch_fact":
            reasoner._record_fact(context, result.output["fact"], True)       # same fact format as the pipeline
    for result in results:
        if result.action in ("calculate", "compare"):
            context.calculations.append(Calculation(
                result.output.get("label", result.task_id), result.output["engine_result"],
                [Check("verified_by_agent", True, "passed verify_evidence")]))
    return context


def retrieval_context(results: list, verdicts: dict) -> dict:
    """Verified passages in the reranked-candidate format evidence_formatter reads."""
    candidates = []
    for result in results:
        if result.action not in ("retrieve_passages", "graph_relations"):
            continue
        keep = set((verdicts.get(result.task_id) or {}).get("verified_items") or [])
        for item in result.output.get("items", []):
            if item["id"] not in keep:
                continue
            candidates.append({
                "candidate_type": item.get("kind") or ("graph_relation" if result.action == "graph_relations" else "chunk_text"),
                "content": item.get("text", ""),
                "company_id": item.get("company"),
                "fiscal_year": item.get("fiscal_year"),
                "section": item.get("section") or "",
                "table_title": item.get("title") or "",
                "chunk_id": item.get("chunk_id"),
                "citations": item.get("chunk_ids") or ([item["chunk_id"]] if item.get("chunk_id") else []),
            })
    return {"reranked": candidates}
