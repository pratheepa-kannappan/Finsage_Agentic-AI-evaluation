"""
FinSage - Agent Orchestrator tests (coordination rules only)

The real agents are not implemented yet, so these tests use small STAND-IN
agents defined here (test-only; they return fixed placeholder outputs and do
not contain any FinSage logic). The real Query Planner is used (Neo4j running).

Rules tested
    1. happy path: dependency order respected, ANSWERED, only verified items reach the answer
    2. an item the Verification Agent fails is excluded from the answer (PARTIAL)
    3. a MISSING verdict is treated as not verified (never assumed)
    4. an agent crash fails the task; dependants are SKIPPED, not run
    5. a prior-year comparison column (FY2024 from the FY2025 10-K) is REJECTED (scope)
    6. answer gate fails once -> regenerated with feedback -> passes
    7. answer gate keeps failing -> FLAGGED with the failures shown
    8. verify_answer returns no 'passed' -> FLAGGED (never assumed)
    9. verify_evidence crashes -> no answer is generated (ERROR)
   10. invalid plan (cycle / unknown agent) -> REJECTED before any agent runs
   11. unsupported company -> INSUFFICIENT, no retrieval
   12. out-of-scope year -> PARTIAL with out_of_scope parts listed
   13. missing agent modules -> load() refuses to run

Run from the FinSage root:  python tests/test_agent_orchestrator.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "agents"))

from agent_orchestrator import AgentOrchestrator, AgentResult  # noqa: E402
from query_planner import QueryPlanner  # noqa: E402

GROWTH_Q = "Compare Amazon's revenue growth in FY2024 and FY2025."


# ---------------- stand-in agents (test only) ----------------

class StandIn:
    def __init__(self, name):
        self.name = name
        self.calls = []

    def result(self, task, output=None, status="ok", error=None):
        return AgentResult(task.id, self.name, task.action, status, output or {}, error)


class Retrieval(StandIn):
    def __init__(self, crash_on=(), comparative_for=()):
        super().__init__("retrieval")
        self.crash_on, self.comparative_for = set(crash_on), set(comparative_for)

    def run(self, task, inputs, context):
        self.calls.append(task.id)
        if task.id in self.crash_on:
            raise RuntimeError("retrieval backend down")
        if task.action == "fetch_fact":
            company, year = task.params["company"], task.params["year"]
            filing_year = year + 1 if task.id in self.comparative_for else year
            return self.result(task, {"company": company, "period_year": year, "value": "<placeholder>",
                                      "unit": "USD millions", "filing": f"{company}-{filing_year}-10k",
                                      "cell": "T1:R1C1", "chunk": f"{company}-{filing_year}-table-0001"})
        return self.result(task, {"items": [{"id": "E1", "text": "placeholder", "chunk_id": "c-1"}]})


class Financial(StandIn):
    def __init__(self):
        super().__init__("financial")

    def run(self, task, inputs, context):
        self.calls.append((task.id, sorted(inputs)))
        return self.result(task, {"result": "<engine result>", "inputs": sorted(inputs)})


class Comparison(StandIn):
    def __init__(self):
        super().__init__("comparison")

    def run(self, task, inputs, context):
        self.calls.append((task.id, sorted(inputs)))
        return self.result(task, {"result": "<ranking>", "inputs": sorted(inputs)})


class Verification(StandIn):
    def __init__(self, fail_items=(), omit_items=(), answer_failures=0, answer_no_verdict=False, crash_evidence=False):
        super().__init__("verification")
        self.fail_items, self.omit_items = set(fail_items), set(omit_items)
        self.answer_failures, self.answer_no_verdict, self.crash_evidence = answer_failures, answer_no_verdict, crash_evidence
        self.answer_checks = 0

    def run(self, task, inputs, context):
        self.calls.append((task.id, task.action, sorted(inputs)))
        if task.action == "verify_evidence":
            if self.crash_evidence:
                raise RuntimeError("verifier crashed")
            return self.result(task, {"items": {tid: {"passed": tid not in self.fail_items, "reason": "stand-in"}
                                                for tid in inputs if tid not in self.omit_items}})
        self.answer_checks += 1
        if self.answer_no_verdict:
            return self.result(task, {"failures": []})
        if self.answer_checks <= self.answer_failures:
            return self.result(task, {"passed": False, "failures": ["number 7.0% not verified"]})
        return self.result(task, {"passed": True, "failures": []})


class Answer(StandIn):
    def __init__(self):
        super().__init__("answer")
        self.received = []

    def run(self, task, inputs, context):
        self.received.append({"inputs": sorted(inputs), "feedback": task.params.get("feedback")})
        return self.result(task, {"answer": "<answer text>", "citations": sorted(inputs)})


def agents(**kwargs):
    return {"retrieval": kwargs.get("retrieval") or Retrieval(), "financial": Financial(), "comparison": Comparison(),
            "verification": kwargs.get("verification") or Verification(), "answer": kwargs.get("answer") or Answer()}


# ---------------- tests ----------------

class OrchestratorTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.planner = QueryPlanner.load()

    @classmethod
    def tearDownClass(cls):
        cls.planner.close()

    def run_q(self, question, **kwargs):
        team = agents(**kwargs)
        return AgentOrchestrator(self.planner, team).run(question), team

    def test_01_happy_path(self):
        response, team = self.run_q(GROWTH_Q)
        self.assertEqual(response.status, "ANSWERED")
        order = [step["task_id"] for step in response.trace]
        self.assertEqual(order, sorted(order, key=lambda x: int(x[1:])))           # levels respected
        self.assertEqual(team["financial"].calls, [("T3", ["T1", "T2"])])         # facts passed to calculation
        self.assertEqual(team["answer"].received[0]["inputs"], ["T1", "T2", "T3", "T4"])
        self.assertEqual(len(response.facts), 2)
        self.assertEqual(len(response.calculations), 1)

    def test_02_failed_item_excluded(self):
        response, team = self.run_q(GROWTH_Q, verification=Verification(fail_items={"T1"}))
        self.assertEqual(response.status, "PARTIAL")
        self.assertNotIn("T1", team["answer"].received[0]["inputs"])
        self.assertTrue(any(u["task_id"] == "T1" and u["kind"] == "unverified" for u in response.unsupported))

    def test_03_missing_verdict_not_verified(self):
        response, team = self.run_q(GROWTH_Q, verification=Verification(omit_items={"T3"}))
        self.assertNotIn("T3", team["answer"].received[0]["inputs"])
        self.assertIn("T3", response.verification["evidence_gate"]["unverified_items"])

    def test_04_crash_skips_dependants(self):
        response, team = self.run_q(GROWTH_Q, retrieval=Retrieval(crash_on={"T1"}))
        status = {s["task_id"]: s["status"] for s in response.trace}
        self.assertEqual(status["T1"], "failed")
        self.assertEqual(status["T3"], "skipped")
        self.assertEqual(team["financial"].calls, [])                            # calculation never ran
        self.assertEqual(response.status, "PARTIAL")

    def test_05_comparative_column_rejected(self):
        response, team = self.run_q(GROWTH_Q, retrieval=Retrieval(comparative_for={"T1"}))
        status = {s["task_id"]: s["status"] for s in response.trace}
        self.assertEqual(status["T1"], "rejected")
        self.assertEqual(status["T3"], "skipped")
        self.assertTrue(any(u["kind"] == "out_of_scope" and u["task_id"] == "T1" for u in response.unsupported))

    def test_06_answer_retry_then_pass(self):
        response, team = self.run_q(GROWTH_Q, verification=Verification(answer_failures=1))
        self.assertEqual(response.status, "ANSWERED")
        self.assertEqual(len(response.verification["answer_gate"]["attempts"]), 2)
        self.assertEqual(team["answer"].received[1]["feedback"], ["number 7.0% not verified"])

    def test_07_answer_keeps_failing_flagged(self):
        response, _ = self.run_q(GROWTH_Q, verification=Verification(answer_failures=5))
        self.assertEqual(response.status, "FLAGGED")
        self.assertIn("Not verified", response.answer)

    def test_08_answer_gate_without_verdict_flagged(self):
        response, _ = self.run_q(GROWTH_Q, verification=Verification(answer_no_verdict=True))
        self.assertEqual(response.status, "FLAGGED")

    def test_09_evidence_gate_crash_no_answer(self):
        response, team = self.run_q(GROWTH_Q, verification=Verification(crash_evidence=True))
        self.assertEqual(response.status, "ERROR")
        self.assertEqual(team["answer"].received, [])
        self.assertEqual(response.facts, [])

    def test_10_invalid_plan_rejected(self):
        team = agents()
        orchestrator = AgentOrchestrator(self.planner, team)
        original = self.planner.plan

        def broken(question):
            plan = original(question)
            plan.tasks[0].depends_on = [plan.tasks[-1].id]       # cycle
            plan.tasks[1].agent = "astrology"                     # unknown agent
            return plan

        self.planner.plan = broken
        try:
            response = orchestrator.run(GROWTH_Q)
        finally:
            self.planner.plan = original
        self.assertEqual(response.status, "REJECTED")
        self.assertTrue(response.verification["problems"])
        self.assertEqual(response.trace, [])                     # nothing executed

    def test_11_unsupported_company(self):
        response, team = self.run_q("What was Tesla's revenue in 2025?")
        self.assertEqual(response.status, "INSUFFICIENT")
        self.assertEqual(team["retrieval"].calls, [])
        self.assertTrue(any(u["kind"] == "not_in_corpus" for u in response.unsupported))

    def test_12_out_of_scope_year(self):
        response, team = self.run_q("How did Microsoft's revenue change from 2023 to 2025?")
        self.assertEqual(response.status, "PARTIAL")
        self.assertTrue(any(u["kind"] == "out_of_scope" for u in response.unsupported))
        self.assertTrue(all(c != "T0" for c in team["retrieval"].calls))

    def test_13_missing_agents_refused(self):
        import agent_orchestrator
        original = dict(agent_orchestrator.AGENT_MODULES)
        agent_orchestrator.AGENT_MODULES["financial"] = (("no_such_financial_agent",), "FinancialAgent")
        try:
            with self.assertRaises(RuntimeError):                # a missing agent module is refused, not skipped
                AgentOrchestrator.load(self.planner, provider="offline")
        finally:
            agent_orchestrator.AGENT_MODULES.clear()
            agent_orchestrator.AGENT_MODULES.update(original)


if __name__ == "__main__":
    unittest.main(verbosity=2)
