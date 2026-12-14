"""
FinSage - Comparison Agent (POC Phase 7)

Compares companies, years or changes using the calculation engine's own
comparison operations (no new arithmetic):

    compare   basis "value"   reported figures of several companies (rank + gap)
              basis "growth"  growth rates calculated by the Financial Agent
              basis <metric>  derived metrics (margins, ratios) across companies
              operation "ratio" for "how many times larger" questions

Each operand is labelled with its company and period, so the ranking says who
leads and by how much (engine.compare -> leader, ranking, gap, gap_percent).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calculation_engine as engine  # noqa: E402
from common import calculation_label, engine_inputs  # noqa: E402
from financial_agent import engine_output  # noqa: E402

from agent_orchestrator import AgentResult  # noqa: E402


class ComparisonAgent:

    name = "comparison"

    @classmethod
    def load(cls, planner=None, **_options) -> "ComparisonAgent":
        return cls()

    def run(self, task, inputs, context) -> AgentResult:
        try:
            operation, operands, kwargs = engine_inputs(task, inputs)
            if len(operands) < 2:
                raise engine.CalculationError("a comparison needs at least two verified inputs")
            if operation == "ratio":
                operands = sorted(operands, key=lambda o: o.base_value, reverse=True)[:2]
            result = engine.calculate(operation, *operands, **kwargs)
        except (engine.CalculationError, KeyError, TypeError) as error:
            return AgentResult(task.id, self.name, task.action, "failed", error=f"compare: {error}")
        output = engine_output(task, result, calculation_label(task))
        output.update({"basis": task.params.get("basis"),
                       "ranking": (result.details or {}).get("ranking"),
                       "leader": (result.details or {}).get("leader")})
        return AgentResult(task.id, self.name, task.action, "ok", output)
