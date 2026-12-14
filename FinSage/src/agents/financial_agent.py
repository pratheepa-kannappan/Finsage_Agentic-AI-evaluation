"""
FinSage - Financial Agent (POC Phase 7)

Computes financial metrics from facts the Retrieval Agent fetched (or from
earlier calculations), ONLY through the deterministic calculation engine
(reasoning/calculation_engine.py). It never estimates or rounds a value
itself and never fetches data.

    calculate   difference, percentage_change, percentage_point_change, cagr,
                growth_series, margin, share_of_total, gross_profit,
                free_cash_flow, effective_tax_rate, return_on_equity,
                return_on_assets, current_ratio, debt_to_equity, ratio ...
                (every operation in calculation_engine.OPERATIONS)

Output: engine result (value, unit, display, formula, direction, warnings)
plus the input task ids, so verification can recompute it independently.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import calculation_engine as engine  # noqa: E402
from common import calculation_label, engine_inputs  # noqa: E402

from agent_orchestrator import AgentResult  # noqa: E402


def engine_output(task, engine_result, label: str) -> dict:
    return {
        "operation": engine_result.operation, "label": label,
        "value": str(engine_result.value) if engine_result.value is not None else None,
        "unit": engine_result.unit, "display": engine_result.display, "formula": engine_result.formula,
        "direction": engine_result.direction, "warnings": list(engine_result.warnings),
        "company": task.params.get("company"),
        "period": task.params.get("year") or "-".join(str(y) for y in task.params.get("years") or []) or None,
        "inputs": list(task.params.get("inputs") or []), "engine_result": engine_result,
    }


class FinancialAgent:

    name = "financial"

    @classmethod
    def load(cls, planner=None, **_options) -> "FinancialAgent":
        return cls()

    def run(self, task, inputs, context) -> AgentResult:
        try:
            operation, operands, kwargs = engine_inputs(task, inputs)
            result = engine.calculate(operation, *operands, **kwargs)
        except (engine.CalculationError, KeyError, TypeError) as error:
            return AgentResult(task.id, self.name, task.action, "failed",
                               error=f"{task.params.get('operation')}: {error}")
        return AgentResult(task.id, self.name, task.action, "ok",
                           engine_output(task, result, calculation_label(task)))
