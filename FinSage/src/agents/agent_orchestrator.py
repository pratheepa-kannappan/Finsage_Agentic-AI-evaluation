"""
FinSage - Agent Orchestrator (POC Phase 7: agentic layer)

Purpose
-------
The central coordinator. It turns one question into one structured, verified
response by running the Query Planner's task plan through the agents:

    question
       |
    1. run context            run id, timings, trace
    2. query_planner.plan()   TaskPlan (intent, tasks, dependencies, gaps, policy)
    3. validate the plan      unknown agents/actions, unknown dependencies, cycles,
                              order, gates present, scope of every fetch
    4. execute in levels      each task -> its agent; a task runs only when all
                              of its dependencies succeeded (otherwise SKIPPED)
    5. share results          dependency results are passed to the next agent
                              (facts -> calculations -> comparison -> verification)
    6. verification gates     verify_evidence decides which items are VERIFIED;
                              only those reach the answer. verify_answer checks the
                              written answer; on failure: retry, then FLAG
    7. structured response    answer, verified facts / calculations / comparisons,
                              citations, verification status, unsupported and
                              out-of-scope parts, plan and trace

What it does NOT do (by design)
-------------------------------
- It never marks anything verified: only the Verification Agent's per-item
  verdicts do. A missing verdict counts as NOT verified.
- It never computes or rewrites a financial number (Financial Agent /
  calculation_engine do), never retrieves evidence or invents a citation
  (Retrieval Agent does), never writes answer text (Answer Agent does).
- It never continues past a failed dependency or a failed gate as if it passed.

Agent contract (what every agent module implements)
---------------------------------------------------
    class RetrievalAgent / FinancialAgent / ComparisonAgent / VerificationAgent / AnswerAgent:
        name = "retrieval" | "financial" | "comparison" | "verification" | "answer"
        def run(self, task: Task, inputs: dict[str, AgentResult], context: RunContext) -> AgentResult

    AgentResult.output keys the orchestrator relies on:
        fetch_fact       company, period_year, value, unit, filing, cell, chunk
                         (filing = "<company>-<fiscal year>-10k": the source filing)
        retrieve_passages / graph_relations
                         items: [{id, text, chunk_id | chunk_ids, ...}]
        calculate        result (engine output), formula, inputs
        compare          result (ranking / gap from the engine)
        verify_evidence  items: {task_id: {"passed": bool, "reason": str, "checks": [...]}}
        generate_answer  answer, citations
        verify_answer    passed: bool, failures: [str], details: {...}

Corpus scope rule (enforced here, independently of the agents)
---------------------------------------------------------------
A fact is in scope only if its fiscal year AND its source filing's fiscal year
are in the dataset scope, and (unless FINSAGE_INCLUDE_COMPARATIVE_YEARS=1) the
source filing is that same fiscal year's own 10-K - a prior-year comparison
column inside a later filing is not independent support.

Module names: agents are loaded from retrieval_agent.py (or the existing
retrival_agent.py), financial_agent.py, comparison_agent.py,
verification_agent.py and answer_agent.py. Missing agents are reported by
--dry-run and before any execution.

Run from the FinSage root (Neo4j running):

    python src/agents/agent_orchestrator.py --question "Compare Amazon's revenue growth in FY2024 and FY2025." --dry-run
    python src/agents/agent_orchestrator.py --question "..."            # needs all agents implemented
    python src/agents/agent_orchestrator.py --question "..." --json
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

AGENTS_DIR = Path(__file__).resolve().parent
SRC_DIR = AGENTS_DIR.parent
for path in (str(AGENTS_DIR), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from query_planner import QueryPlanner, Task, TaskPlan  # noqa: E402

# agent name -> (candidate modules, class name)
AGENT_MODULES = {
    "retrieval": (("retrieval_agent", "retrival_agent"), "RetrievalAgent"),
    "financial": (("financial_agent",), "FinancialAgent"),
    "comparison": (("comparison_agent",), "ComparisonAgent"),
    "verification": (("verification_agent",), "VerificationAgent"),
    "answer": (("answer_agent",), "AnswerAgent"),
}
AGENT_ACTIONS = {
    "retrieval": {"fetch_fact", "retrieve_passages", "graph_relations"},
    "financial": {"calculate"},
    "comparison": {"compare"},
    "verification": {"verify_evidence", "verify_answer"},
    "answer": {"generate_answer"},
}
ITEM_ACTIONS = {"fetch_fact", "retrieve_passages", "graph_relations", "calculate", "compare"}


# ============================================================
# CONTRACT
# ============================================================

@dataclass
class AgentResult:
    task_id: str
    agent: str
    action: str
    status: str = "ok"                 # ok | failed | skipped | rejected
    output: dict = field(default_factory=dict)
    error: str | None = None
    duration_ms: int = 0

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        return {"task_id": self.task_id, "agent": self.agent, "action": self.action, "status": self.status,
                "output": self.output, "error": self.error, "duration_ms": self.duration_ms}


class Agent(Protocol):
    name: str

    def run(self, task: Task, inputs: dict[str, AgentResult], context: "RunContext") -> AgentResult: ...


@dataclass
class RunContext:
    run_id: str
    question: str
    started_at: str
    plan: TaskPlan | None = None
    results: dict[str, AgentResult] = field(default_factory=dict)
    verified: set[str] = field(default_factory=set)          # item task ids the Verification Agent passed
    verdicts: dict[str, dict] = field(default_factory=dict)   # task id -> verdict from verify_evidence
    unsupported: list[dict] = field(default_factory=list)     # failed / unverified / out-of-scope parts
    feedback: list[str] = field(default_factory=list)         # answer-gate failures for a retry
    trace: list[dict] = field(default_factory=list)
    scope: dict[str, set[int]] = field(default_factory=dict)
    include_comparative: bool = False

    def verified_results(self) -> dict[str, AgentResult]:
        return {tid: r for tid, r in self.results.items() if tid in self.verified}

    def note_unsupported(self, task_id: str | None, kind: str, detail: str) -> None:
        self.unsupported.append({"task_id": task_id, "kind": kind, "detail": detail})


@dataclass
class OrchestratorResponse:
    question: str
    status: str               # ANSWERED | PARTIAL | INSUFFICIENT | FLAGGED | REJECTED | ERROR
    answer: str | None
    facts: list[dict]
    calculations: list[dict]
    comparisons: list[dict]
    evidence: list[dict]
    citations: list
    verification: dict
    unsupported: list[dict]
    plan: dict
    trace: list[dict]
    run_id: str
    timings_ms: dict

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def print(self) -> None:
        print("=" * 90)
        print(f"Q: {self.question}")
        print(f"Status: {self.status}    run {self.run_id}    {self.timings_ms}")
        print("=" * 90)
        print(self.answer or "(no answer)")
        print("-" * 90)
        for label, items in (("Facts", self.facts), ("Calculations", self.calculations),
                             ("Comparisons", self.comparisons)):
            for item in items:
                print(f"{label[:-1]:<12}: {item['task_id']} {json.dumps(item['output'], default=str)[:150]}")
        print(f"Verification: {json.dumps(self.verification, default=str)}")
        for item in self.unsupported:
            print(f"Unsupported : [{item['kind']}] {item['detail']}")
        print("Trace:")
        for step in self.trace:
            print(f"  {step['task_id']:<4} {step['agent']:<12} {step['action']:<18} {step['status']:<8} "
                  f"{step['duration_ms']:>6} ms  {step.get('note') or ''}")


# ============================================================
# ORCHESTRATOR
# ============================================================

class PlanValidationError(Exception):
    pass


class AgentOrchestrator:

    def __init__(self, planner: QueryPlanner, agents: dict[str, Agent]):
        self.planner = planner
        self.agents = agents
        self.last_context: RunContext | None = None      # for inspection (tests, UI)

    @classmethod
    def load(cls, planner: QueryPlanner | None = None, agents: dict[str, Agent] | None = None,
             strict: bool = True, **options) -> "AgentOrchestrator":
        """options are passed to every agent's load(), e.g. provider="offline" for the Answer Agent."""
        planner = planner or QueryPlanner.load()
        if agents is None:
            agents, missing = load_agents(planner, **options)
            if missing and strict:
                raise RuntimeError("Agents not implemented yet: " + "; ".join(missing)
                                   + " (use --dry-run to inspect the plan)")
        return cls(planner, agents)

    def close(self) -> None:
        self.planner.close()

    # ---------- 3. validation ----------

    def validate(self, plan: TaskPlan, context: RunContext) -> list[str]:
        problems = list(plan.validate())                                  # unknown deps, cycles
        ids = [t.id for t in plan.tasks]
        position = {tid: i for i, tid in enumerate(ids)}
        for task in plan.tasks:
            if task.agent not in AGENT_ACTIONS:
                problems.append(f"{task.id}: unknown agent '{task.agent}'")
            elif task.action not in AGENT_ACTIONS[task.agent]:
                problems.append(f"{task.id}: agent '{task.agent}' has no action '{task.action}'")
            if task.agent not in self.agents:
                problems.append(f"{task.id}: no '{task.agent}' agent is available")
            if any(position.get(d, -1) >= position[task.id] for d in task.depends_on):
                problems.append(f"{task.id}: depends on a task that is not earlier in the plan")
            if task.action == "fetch_fact":
                year, company = task.params.get("year"), task.params.get("company")
                if year not in context.scope.get(company, set()):
                    problems.append(f"{task.id}: fetches FY{year} for {company}, outside the dataset scope")

        actions = {t.action: t for t in plan.tasks}
        if "generate_answer" not in actions or "verify_answer" not in actions:
            problems.append("plan has no generate_answer + verify_answer gate")
        else:
            if plan.final_task != actions["verify_answer"].id:
                problems.append("final_task must be the verify_answer gate")
            items = [t.id for t in plan.tasks if t.action in ITEM_ACTIONS]
            gate = actions.get("verify_evidence")
            if items and (gate is None or gate.id not in actions["generate_answer"].depends_on):
                problems.append("answer does not wait for verify_evidence although the plan has evidence")
            if gate and set(items) - set(gate.depends_on):
                problems.append(f"verify_evidence does not cover {sorted(set(items) - set(gate.depends_on))}")
        return problems

    # ---------- 1-7. run ----------

    def run(self, question: str) -> OrchestratorResponse:

        started = time.perf_counter()
        context = RunContext(run_id=uuid.uuid4().hex[:10], question=question,
                             started_at=datetime.now().isoformat(timespec="seconds"),
                             scope={c: self.planner.coverage.in_scope(c) for c in self.planner.coverage.filing_years},
                             include_comparative=self.planner.coverage.include_comparative)
        timings = {}
        self.last_context = context

        t0 = time.perf_counter()
        plan = self.planner.plan(question)
        context.plan = plan
        timings["planning"] = round((time.perf_counter() - t0) * 1000)
        for gap in plan.gaps:
            context.note_unsupported(None, "out_of_scope" if "outside the dataset scope" in gap
                                     else "not_in_corpus" if "not in the FinSage corpus" in gap else "missing", gap)

        problems = self.validate(plan, context)
        if problems:
            timings["total"] = round((time.perf_counter() - started) * 1000)
            return self._response(context, "REJECTED", None, timings,
                                  {"plan_valid": False, "problems": problems})

        t0 = time.perf_counter()
        for level in plan.execution_levels():
            for task_id in level:                        # sequential within a level (deterministic)
                task = plan.task(task_id)
                if task.action == "verify_answer":
                    continue                             # handled with the retry loop below
                self._execute(task, context)
        final = self._answer_gate(plan, context)
        timings["execution"] = round((time.perf_counter() - t0) * 1000)
        timings["total"] = round((time.perf_counter() - started) * 1000)
        return self._finish(context, final, timings)

    # ---------- 4-5. one task ----------

    def _execute(self, task: Task, context: RunContext, task_override: Task | None = None) -> AgentResult:
        task_to_run = task_override or task

        # dependencies must have succeeded (verify_evidence checks whatever succeeded)
        failed = [d for d in task.depends_on if not context.results.get(d) or not context.results[d].ok]
        if failed and task.action != "verify_evidence":
            return self._record(context, AgentResult(task.id, task.agent, task.action, "skipped",
                                                     error=f"dependency failed or skipped: {', '.join(failed)}"))

        if task.action == "generate_answer":
            gate = next((d for d in task.depends_on if context.plan.task(d).action == "verify_evidence"), None)
            inputs = {gate: context.results[gate]} if gate else {}
            inputs.update(context.verified_results())   # ONLY verified items reach the answer
        else:
            inputs = {d: context.results[d] for d in task.depends_on if d in context.results and context.results[d].ok}

        t0 = time.perf_counter()
        try:
            result = self.agents[task.agent].run(task_to_run, inputs, context)
            if not isinstance(result, AgentResult):
                raise TypeError(f"{task.agent} agent returned {type(result).__name__}, expected AgentResult")
            result.task_id, result.agent, result.action = task.id, task.agent, task.action
        except Exception as error:                      # an agent crash is a failed task, never a success
            result = AgentResult(task.id, task.agent, task.action, "failed", error=f"{type(error).__name__}: {error}")
        result.duration_ms = round((time.perf_counter() - t0) * 1000)

        if result.ok and task.action == "fetch_fact":
            scope_error = self._scope_violation(task, result, context)
            if scope_error:
                result.status, result.error = "rejected", scope_error

        if task.action == "verify_evidence":
            self._apply_evidence_verdicts(task, result, context)
        return self._record(context, result)

    def _record(self, context: RunContext, result: AgentResult) -> AgentResult:
        context.results[result.task_id] = result
        context.trace.append({"task_id": result.task_id, "agent": result.agent, "action": result.action,
                              "status": result.status, "duration_ms": result.duration_ms, "note": result.error})
        if result.status in ("failed", "rejected", "skipped") and result.action in ITEM_ACTIONS:
            kind = "out_of_scope" if result.status == "rejected" else f"task_{result.status}"
            context.note_unsupported(result.task_id, kind,
                                     f"{context.plan.task(result.task_id).description}: {result.error}")
        return result

    @staticmethod
    def _scope_violation(task: Task, result: AgentResult, context: RunContext) -> str | None:
        out = result.output
        company, year = out.get("company"), out.get("period_year")
        if company != task.params.get("company") or year != task.params.get("year"):
            return (f"returned {company} FY{year}, but the task asked for "
                    f"{task.params.get('company')} FY{task.params.get('year')}")
        filing = str(out.get("filing") or "")
        try:
            filing_year = int(filing.rsplit("-", 2)[-2])
        except (ValueError, IndexError):
            return f"source filing '{filing}' cannot be identified"
        scope = context.scope.get(company, set())
        if year not in scope or filing_year not in scope:
            return f"FY{year} from {filing} is outside the dataset scope"
        if filing_year != year and not context.include_comparative:
            return (f"FY{year} value comes from a prior-year comparison column of {filing}; it must be supported "
                    f"by the FY{year} filing itself")
        return None

    # ---------- 6. gates ----------

    @staticmethod
    def _apply_evidence_verdicts(task: Task, result: AgentResult, context: RunContext) -> None:
        """Only explicit 'passed': True verdicts from the Verification Agent make an item verified."""
        items = [d for d in task.depends_on if context.plan.task(d).action in ITEM_ACTIONS]
        verdicts = (result.output or {}).get("items", {}) if result.ok else {}
        for tid in items:
            dep = context.results.get(tid)
            if dep is None or not dep.ok:
                continue                                  # already recorded as failed / skipped / rejected
            verdict = verdicts.get(tid)
            context.verdicts[tid] = verdict or {"passed": False, "reason": "no verdict from the Verification Agent"}
            if verdict and verdict.get("passed") is True:
                context.verified.add(tid)
            else:
                reason = (verdict or {}).get("reason") or (result.error if not result.ok else "no verdict returned")
                context.note_unsupported(tid, "unverified",
                                         f"{context.plan.task(tid).description}: not verified ({reason})")

    def _answer_gate(self, plan: TaskPlan, context: RunContext) -> dict:
        """verify_answer; on failure regenerate with feedback (policy), then FLAG. Never assumes success."""
        answer_task = next(t for t in plan.tasks if t.action == "generate_answer")
        gate_task = plan.task(plan.final_task)
        retries = int(plan.policy.get("max_answer_retries", 0))
        attempts = []

        for attempt in range(retries + 1):
            answer = context.results.get(answer_task.id)
            if answer is None or not answer.ok:
                attempts.append({"attempt": attempt + 1, "passed": False,
                                 "failures": [f"answer generation {answer.status if answer else 'missing'}: "
                                              f"{answer.error if answer else ''}"]})
                break
            gate = self._execute(gate_task, context)
            passed = gate.ok and gate.output.get("passed") is True
            failures = list(gate.output.get("failures") or ([] if passed else [gate.error or "no verdict returned"]))
            attempts.append({"attempt": attempt + 1, "passed": passed, "failures": failures})
            if passed or attempt == retries:
                break
            # retry: regenerate the answer, telling the Answer Agent exactly what failed
            context.feedback = failures
            retry_task = Task(answer_task.id, answer_task.agent, answer_task.action, answer_task.description,
                              {**answer_task.params, "feedback": failures, "attempt": attempt + 2},
                              answer_task.depends_on)
            self._execute(answer_task, context, task_override=retry_task)
        return {"attempts": attempts, "passed": bool(attempts and attempts[-1]["passed"])}

    # ---------- 7. response ----------

    def _finish(self, context: RunContext, final: dict, timings: dict) -> OrchestratorResponse:
        plan = context.plan
        answer_task = next(t for t in plan.tasks if t.action == "generate_answer")
        answer = context.results.get(answer_task.id)
        evidence_gate = next((t for t in plan.tasks if t.action == "verify_evidence"), None)

        if answer is None or not answer.ok:
            status = "ERROR"
        elif not final["passed"]:
            status = "FLAGGED"
        elif plan.status == "unanswerable" or (not context.verified and evidence_gate is not None):
            status = "INSUFFICIENT"
        elif plan.status == "partial" or context.unsupported:
            status = "PARTIAL"
        else:
            status = "ANSWERED"

        verification = {
            "evidence_gate": None if evidence_gate is None else {
                "status": context.results[evidence_gate.id].status if evidence_gate.id in context.results else "not run",
                "verified_items": sorted(context.verified, key=lambda x: int(x[1:])),
                "unverified_items": sorted((t for t in context.verdicts if t not in context.verified),
                                           key=lambda x: int(x[1:])),
            },
            "answer_gate": final,
            "policy": plan.policy,
        }
        text = answer.output.get("answer") if answer and answer.ok else None
        if status == "FLAGGED" and text:
            failures = final["attempts"][-1]["failures"] if final["attempts"] else []
            text += "\n\n⚠ Not verified: " + "; ".join(failures)
        return self._response(context, status, text, timings, verification,
                              citations=(answer.output.get("citations", []) if answer and answer.ok else []))

    @staticmethod
    def _response(context: RunContext, status: str, text: str | None, timings: dict, verification: dict,
                  citations: list | None = None) -> OrchestratorResponse:
        def verified_items(actions):
            return [context.results[t].to_dict() for t in sorted(context.verified, key=lambda x: int(x[1:]))
                    if context.results[t].action in actions]

        return OrchestratorResponse(
            question=context.question, status=status, answer=text,
            facts=verified_items({"fetch_fact"}),
            calculations=verified_items({"calculate"}),
            comparisons=verified_items({"compare"}),
            evidence=verified_items({"retrieve_passages", "graph_relations"}),
            citations=citations or [], verification=verification, unsupported=context.unsupported,
            plan=_plan_dict(context.plan), trace=context.trace,
            run_id=context.run_id, timings_ms=timings,
        )


def _plan_dict(plan: TaskPlan | None) -> dict:
    """Plan for the response; an invalid plan (e.g. a cycle) is still reported, without execution levels."""
    if plan is None:
        return {}
    try:
        return plan.to_dict()
    except ValueError as error:
        return {"question": plan.question, "intent": plan.intent, "status": plan.status,
                "tasks": [t.to_dict() for t in plan.tasks], "gaps": plan.gaps, "invalid": str(error)}


# ============================================================
# AGENT LOADING
# ============================================================

def load_agents(planner: QueryPlanner, **options) -> tuple[dict[str, Agent], list[str]]:
    """Instantiate the agent classes that exist; report the ones that are missing."""
    agents, missing = {}, []
    for name, (modules, class_name) in AGENT_MODULES.items():
        cls = None
        for module_name in modules:
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError:
                continue
            cls = getattr(module, class_name, None)
            if cls:
                break
        if cls is None:
            missing.append(f"{name} ({class_name} in {' / '.join(m + '.py' for m in modules)})")
            continue
        loader = getattr(cls, "load", None)
        agents[name] = loader(planner, **options) if callable(loader) else cls()
    return agents, missing


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="FinSage agent orchestrator")
    parser.add_argument("--question", required=True)
    parser.add_argument("--dry-run", action="store_true", help="plan + validate + show execution order; no agents run")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--provider", choices=["groq", "ollama", "claude", "offline"],
                        help="LLM for the Answer Agent (default: FINSAGE_LLM_PROVIDER in .env)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):              # Windows console (cp1252) cannot print "⚠"
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    planner = QueryPlanner.load()
    try:
        if args.dry_run:
            agents, missing = load_agents(planner)
            orchestrator = AgentOrchestrator(planner, agents)
            plan = planner.plan(args.question)
            context = RunContext("dry-run", args.question, datetime.now().isoformat(timespec="seconds"),
                                 scope={c: planner.coverage.in_scope(c) for c in planner.coverage.filing_years})
            problems = [p for p in orchestrator.validate(plan, context) if "agent is available" not in p]
            print(plan.describe())
            print("\nExecution order : " + " -> ".join("[" + ", ".join(level) + "]" for level in plan.execution_levels()))
            print("Plan validation : " + ("OK" if not problems else "; ".join(problems)))
            print("Agents available: " + (", ".join(sorted(agents)) or "none"))
            if missing:
                print("Agents missing  : " + "; ".join(missing))
            return
        orchestrator = AgentOrchestrator.load(planner, provider=args.provider)
        response = orchestrator.run(args.question)
        if args.json:
            print(json.dumps(response.to_dict(), indent=2, default=str, ensure_ascii=False))
        else:
            response.print()
    finally:
        planner.close()


if __name__ == "__main__":
    # Run through the importable module so the agents and the orchestrator share one AgentResult class.
    import agent_orchestrator
    agent_orchestrator.main()
