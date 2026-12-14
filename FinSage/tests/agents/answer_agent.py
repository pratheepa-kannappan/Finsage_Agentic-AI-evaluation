"""
FinSage - Answer Agent (POC Phase 7: Answer Generator)

Writes the final answer from VERIFIED evidence only, with the existing
generation stack (no new prompt, no new formatter):

    verified facts + calculations  -> numerical_reasoning.ReasoningResult
    verified passages / relations  -> reranked-candidate list
    -> generation/evidence_formatter.build_evidence_pack()   (F#, C#, E#, gaps, allowed numbers)
    -> generation/prompt_builder.build_request()              (rules, CoT steps, few-shot, JSON schema)
    -> generation/llm_client provider                         (groq | ollama | claude | offline)

Gaps from the plan (missing, out-of-scope, not-in-corpus) and items that failed
verification are added to the pack's gaps, so the answer states its limits.
On a retry the answer-gate failures are appended to the user message.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import reasoning_context, retrieval_context  # noqa: E402

from agent_orchestrator import AgentResult  # noqa: E402


def _limit_note(item: dict, context) -> str:
    """
    A limitation the answer must state, WITHOUT internal counts or ids: digits in a
    note (e.g. "0 of 2 passages") would reach the answer as unverified numbers.
    Plan gaps (missing / out-of-scope / not-in-corpus) are passed through unchanged.
    """
    if item.get("task_id") is None:
        return item["detail"]
    description = context.plan.task(item["task_id"]).description
    reason = {"unverified": "could not be verified against the filing text",
              "out_of_scope": "is outside the dataset scope",
              "task_failed": "could not be retrieved",
              "task_skipped": "was not available because a required input failed"}.get(item["kind"], "is not available")
    return f"{description} {reason}"


class AnswerAgent:

    name = "answer"

    def __init__(self, reasoner, provider: str | None = None):
        from llm_client import get_provider
        self.reasoner = reasoner
        self.llm = get_provider(provider)

    @classmethod
    def load(cls, planner, provider: str | None = None, **_options) -> "AnswerAgent":
        return cls(planner.reasoner, provider)

    def run(self, task, inputs, context) -> AgentResult:
        from evidence_formatter import build_evidence_pack
        from llm_client import LLMError, OfflineProvider
        from prompt_builder import build_request

        verified = [r for r in inputs.values() if r.task_id in context.verified]
        rplan = self.reasoner.plan(context.question)
        reasoning = reasoning_context(context.question, rplan, verified, self.reasoner)
        retrieval = retrieval_context(verified, context.verdicts)
        pack = build_evidence_pack(context.question, retrieval, reasoning)

        limits = list(task.params.get("gaps") or []) + [_limit_note(u, context) for u in context.unsupported]
        pack.gaps = list(dict.fromkeys(pack.gaps + limits))
        if pack.intent != "qualitative" and not (pack.facts or pack.calculations):
            pack.gaps = [g for g in pack.gaps if g != "No verified figure is available for this question."] \
                + ["No verified figure is available for this question."]

        request = build_request(pack)
        feedback = task.params.get("feedback")
        if feedback:
            request["user"] += ("\n\nYour previous answer failed verification: " + "; ".join(feedback)
                                + ". Write it again using only the verified figures and evidence ids above.")
        fallback = None
        try:
            response = self.llm.generate(request)
        except LLMError as error:
            fallback = str(error)
            response = OfflineProvider().generate(request)

        return AgentResult(task.id, self.name, task.action, "ok", {
            "answer": response.parsed.get("answer", "").strip(),
            "citations": response.parsed.get("citations", []),
            "insufficient_evidence": response.parsed.get("insufficient_evidence"),
            "parsed": response.parsed, "pack": pack, "reasoning": reasoning,
            "llm": {"provider": response.provider, "model": response.model, "usage": response.usage,
                    "latency_ms": response.latency_ms, "fallback_reason": fallback},
            "sources": {ref: pack.source_of(ref) for ref in pack.ids},
        })
