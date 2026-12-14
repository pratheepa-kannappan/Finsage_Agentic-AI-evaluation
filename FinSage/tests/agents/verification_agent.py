"""
FinSage - Verification Agent (POC Phase 7)

The only component that can mark evidence or an answer as verified. It checks
INDEPENDENTLY of the agent that produced each item, with the existing modules:

verify_evidence (gate BEFORE the answer) - one verdict per item task
    fetch_fact        NumericalReasoner.validate(): fact found, company and
                      fiscal year match, consolidated (or the requested segment),
                      value appears in its cited chunk, the printed figure equals
                      the graph value and the reported value; plus the corpus scope
                      (own fiscal-year filing unless comparatives are included)
    calculate/compare every input already verified, then RECOMPUTED with
                      calculation_engine from those inputs; must equal the
                      agent's result exactly (value and unit)
    passages/graph    each passage's chunk exists in the corpus graph and its
                      text (or the relation's evidence sentence) is found in
                      that chunk; failing passages are dropped
                      (verdict.verified_items), the task passes if one survives

verify_answer (gate AFTER the answer)
    guards            citation ids exist, numbers stay inside the allowed list,
                      a numeric answer states a figure (answer_generation guards)
    numbers           numeric_verifier.NumericVerifier on the written answer,
                      against ONLY the verified facts and calculations
    passed            no guard issue and VERIFIED (or no figures where none
                      were verified); otherwise failures are listed for a retry
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calculation_engine as engine  # noqa: E402
from common import engine_inputs, filing_year  # noqa: E402

from agent_orchestrator import ITEM_ACTIONS, AgentResult  # noqa: E402


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


class VerificationAgent:

    name = "verification"

    def __init__(self, reasoner):
        self.reasoner = reasoner
        self._verifier = None

    @classmethod
    def load(cls, planner, **_options) -> "VerificationAgent":
        return cls(planner.reasoner)

    @property
    def verifier(self):
        if self._verifier is None:
            from numeric_verifier import NumericVerifier
            self._verifier = NumericVerifier(self.reasoner)
        return self._verifier

    def run(self, task, inputs, context) -> AgentResult:
        if task.action == "verify_evidence":
            return self._verify_evidence(task, inputs, context)
        return self._verify_answer(task, inputs, context)

    # ================= evidence gate =================

    def _verify_evidence(self, task, inputs, context) -> AgentResult:
        verdicts: dict[str, dict] = {}
        for tid in task.depends_on:                       # sequential ids: inputs before the items using them
            result = inputs.get(tid)
            if result is None or result.action not in ITEM_ACTIONS:
                continue
            planned = context.plan.task(tid)
            if result.action == "fetch_fact":
                verdicts[tid] = self._check_fact(result, context)
            elif result.action in ("calculate", "compare"):
                verdicts[tid] = self._check_calculation(planned, result, inputs, verdicts)
            else:
                verdicts[tid] = self._check_passages(result)
        passed = sum(v["passed"] for v in verdicts.values())
        return AgentResult(task.id, self.name, task.action, "ok",
                           {"items": verdicts, "passed": passed, "failed": len(verdicts) - passed})

    def _check_fact(self, result, context) -> dict:
        out = result.output
        fact = out.get("fact")
        checks, _ = self.reasoner.validate(
            [("value", out.get("company"), out.get("period_year"), out.get("concepts") or [], fact)],
            same_metric=False, entities=out.get("entities") or None)
        checks = [c.to_dict() for c in checks]
        checks.append(self._check_consistent(out, fact))
        source_year = filing_year(out.get("filing"))
        in_scope = (out.get("period_year") in context.scope.get(out.get("company"), set())
                    and (source_year == out.get("period_year") or context.include_comparative))
        checks.append({"check": "corpus_scope", "passed": in_scope,
                       "detail": f"FY{out.get('period_year')} from {out.get('filing')}"})
        failed = [c for c in checks if not c["passed"]]
        return {"passed": not failed, "checks": checks,
                "reason": "; ".join(f"{c['check']}: {c['detail']}" for c in failed) or "all fact checks passed"}

    @staticmethod
    def _check_consistent(out: dict, fact: dict | None) -> dict:
        """
        The printed figure (raw) must be the graph's numeric value and the value the
        agent reports: value_in_source only finds raw somewhere in the chunk, so a
        short raw ("1") would otherwise pass for any table.
        """
        if not fact or fact.get("raw") is None or fact.get("value") is None:
            return {"check": "value_consistent", "passed": False, "detail": "fact has no raw / numeric value"}
        try:
            raw = engine.parse_amount(fact["raw"])
            same = abs(raw) == abs(engine.parse_amount(fact["value"])) \
                and (out.get("value") is None or engine.parse_amount(out["value"]) == raw)
        except engine.CalculationError as error:
            return {"check": "value_consistent", "passed": False, "detail": str(error)}
        return {"check": "value_consistent", "passed": same,
                "detail": f"raw {fact['raw']} = value {fact['value']}" if same else
                          f"raw {fact['raw']} / value {fact['value']} / reported {out.get('value')} disagree"}

    @staticmethod
    def _check_calculation(planned, result, inputs, verdicts) -> dict:
        input_ids = list(planned.params.get("inputs") or [])
        unverified = [tid for tid in input_ids if not (verdicts.get(tid) or {}).get("passed")]
        if unverified:
            return {"passed": False, "checks": [], "reason": f"inputs not verified: {', '.join(unverified)}"}
        try:
            operation, operands, kwargs = engine_inputs(planned, inputs)
            if planned.params.get("operation") == "ratio":
                operands = sorted(operands, key=lambda o: o.base_value, reverse=True)[:2]
            expected = engine.calculate(operation, *operands, **kwargs)
        except engine.CalculationError as error:
            return {"passed": False, "checks": [], "reason": f"cannot recompute: {error}"}
        got = result.output.get("engine_result")
        same = got is not None and got.value == expected.value and got.unit == expected.unit
        return {"passed": same,
                "checks": [{"check": "recomputed", "passed": same,
                            "detail": f"expected {expected.display}, agent {getattr(got, 'display', None)}"}],
                "reason": "recomputed from verified inputs" if same else
                          f"recomputed {expected.display} != reported {getattr(got, 'display', None)}"}

    def _check_passages(self, result) -> dict:
        kept, rejected = [], []
        for item in result.output.get("items", []):
            chunk_ids = [c for c in item.get("chunk_ids") or [item.get("chunk_id")] if c]
            source = _norm(self.reasoner.source_text(chunk_ids)) if chunk_ids else ""
            # graph passages: only their filing words (risk title, relation evidence) must be in the chunk,
            # and those words must be part of the passage text that is passed on to the answer
            evidence = item.get("evidence")
            probe = _norm(evidence if result.action == "graph_relations" or evidence else item.get("text"))[:120]
            ok = bool(source) and bool(probe) and probe[:80] in source \
                and (not evidence or result.action == "graph_relations" or probe[:80] in _norm(item.get("text")))
            (kept if ok else rejected).append(item["id"])
        return {"passed": bool(kept), "verified_items": kept, "rejected_items": rejected,
                "checks": [{"check": "passage_has_source", "passed": bool(kept),
                            "detail": f"{len(kept)} found in their source chunk, {len(rejected)} not"}],
                "reason": f"{len(kept)} of {len(kept) + len(rejected)} passages verified in their source chunks"}

    # ================= answer gate =================

    def _verify_answer(self, task, inputs, context) -> AgentResult:
        answer = next((r for r in inputs.values() if r.action == "generate_answer"), None)
        if answer is None:
            return AgentResult(task.id, self.name, task.action, "failed", error="no answer to verify")

        from answer_generation import FinSageAnswerer          # reuse the pipeline's guards

        parsed, pack, reasoning = answer.output["parsed"], answer.output["pack"], answer.output["reasoning"]
        text = parsed.get("answer", "")
        issues = FinSageAnswerer._guards(parsed, pack)
        report = self.verifier.verify(text, context=reasoning)

        failures = list(issues)
        failures += [f"{c.claim.number.text}: {c.status}" + (f" ({c.reason})" if c.reason else "")
                     for c in report.claims if c.status != "VERIFIED"]
        numbers_ok = report.overall_status == "VERIFIED" or (
            report.overall_status == "NO_NUMERIC_CLAIMS" and not (pack.facts or pack.calculations))
        if report.overall_status == "NO_NUMERIC_CLAIMS" and (pack.facts or pack.calculations) \
                and not any("without any figure" in i for i in issues):
            failures.append("verified figures exist but the answer states none")
        passed = numbers_ok and not issues

        return AgentResult(task.id, self.name, task.action, "ok", {
            "passed": passed, "failures": [] if passed else failures,
            "details": {"status": report.overall_status, "verdict": report.verdict, "counts": report.counts,
                        "annotated": report.annotated, "guard_issues": issues},
        })
