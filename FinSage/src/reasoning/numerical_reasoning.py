"""
FinSage - Numerical Reasoning Orchestrator (POC Phase 6)

Purpose
-------
Decide WHAT to calculate and WITH WHICH FACTS, validate those facts, and
let calculation_engine.py do the arithmetic. The LLM later only explains
the verified result.

    Query -> retrieval (FAISS + BM25 + Neo4j) -> evidence-aware cross-encoder
                                 |
                                 v
                    numerical_reasoning.py                    <- this module
        1. understand the question   (mode: none | lookup | calculation)
        2. identify metric(s), companies, periods, entities
        3. select the operation      (growth, difference, margin, CAGR, ...)
        4. fetch the facts           (Neo4j facts with cell + chunk provenance)
        5. validate the facts        (company, metric, period, consolidation,
                                      units, value present in the cited chunk)
        6. call calculation_engine   (deterministic, Decimal)
        7. return a calculation trace (inputs, formula, result, sources, checks)
                                 |
                                 v
                    llm_generator.py (explains)  ->  verification layer

Modes
-----
    none         qualitative question ("What cybersecurity risks ...?")
                 -> evidence goes to the LLM unchanged
    lookup       one reported figure ("Apple's net income in 2025?")
                 -> verified fact, no arithmetic
    calculation  derived figure (growth, change, comparison, margin, ratio, ...)
                 -> verified facts + calculation_engine result

Operations
----------
    percentage_change   growth / % change / YoY                 (one company, two periods)
    difference          how much more / increased by             (periods or companies)
    change              "how did X change" -> difference + percentage_change
    compare             which is higher / compare A and B       (companies or periods)
    ratio               how many times / ratio of A to B
    cagr                compound annual growth                  (start + end period)
    growth_series       trend over three or more periods
    derived metrics     gross / operating / net margin, R&D intensity,
                        effective tax rate, ROE, ROA, current ratio,
                        debt-to-equity, free cash flow, share of revenue
                        (+ "change in <derived metric>" -> percentage points)

Validation (nothing is calculated unless every check passes)
-----------------------------------------------------------
    fact_found          every required figure was found
    company_match       each fact belongs to the requested company
    period_match        each fact is for the requested fiscal year
    metric_consistent   operands of a change / comparison share one metric
    consolidated        no segment/product figure unless one was asked for
    units_compatible    enforced again by the engine (USD vs shares ...)
    value_in_source     the figure appears in the text of its cited chunk

Run from the FinSage root (Neo4j running):

    python src/reasoning/numerical_reasoning.py --test
    python src/reasoning/numerical_reasoning.py --query "What was Apple's revenue growth from 2024 to 2025?"

Use from code:

    from reasoning.numerical_reasoning import NumericalReasoner
    reasoner = NumericalReasoner.load()
    result = reasoner.reason("What was Apple's revenue growth from 2024 to 2025?")
    result.to_dict()        # structured trace (for the verifier / logs)
    result.for_llm()        # compact verified block for the LLM prompt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))
sys.path.insert(0, str(SRC_DIR / "reasoning"))

import calculation_engine as engine  # noqa: E402
from calculation_engine import CalculationError, CalculationResult, Operand  # noqa: E402


# ============================================================
# KNOWLEDGE: concepts used by derived metrics
# ============================================================

REVENUE = ["us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:Revenues"]
COST_OF_SALES = ["us-gaap:CostOfGoodsAndServicesSold", "us-gaap:CostOfRevenue"]
GROSS_PROFIT = ["us-gaap:GrossProfit"]
OPERATING_INCOME = ["us-gaap:OperatingIncomeLoss"]
NET_INCOME = ["us-gaap:NetIncomeLoss"]
RND = ["us-gaap:ResearchAndDevelopmentExpense"]
INCOME_TAX = ["us-gaap:IncomeTaxExpenseBenefit"]
PRETAX_INCOME = [
    "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
]
EQUITY = ["us-gaap:StockholdersEquity"]
ASSETS = ["us-gaap:Assets"]
CURRENT_ASSETS = ["us-gaap:AssetsCurrent"]
CURRENT_LIABILITIES = ["us-gaap:LiabilitiesCurrent"]
LONG_TERM_DEBT = ["us-gaap:LongTermDebt", "us-gaap:LongTermDebtNoncurrent"]
OPERATING_CASH_FLOW = ["us-gaap:NetCashProvidedByUsedInOperatingActivities"]
CAPEX = ["us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", "us-gaap:PaymentsToAcquireProductiveAssets"]

# name -> (question pattern, engine operation, components, result kind)
# components: list of (role, concept candidates); "gross_profit" may be derived.
DERIVED_METRICS = {
    "gross_margin_percent": (
        r"gross (?:profit )?margin (?:percentage|percent|rate|ratio|%)|gross margin as a percent|gross profit margin|gross margin %",
        "margin", [("part", "gross_profit"), ("whole", REVENUE)], "percent"),
    "operating_margin": (
        r"\boperating (?:profit )?margin\b",
        "margin", [("part", OPERATING_INCOME), ("whole", REVENUE)], "percent"),
    "net_margin": (
        r"\bnet (?:profit )?margin\b|\bprofit margin\b|\bnet income margin\b",
        "margin", [("part", NET_INCOME), ("whole", REVENUE)], "percent"),
    "rd_intensity": (
        r"(?:r&d|research and development)\s+(?:intensity|as a (?:percent|percentage|share) of (?:revenue|net sales|sales))",
        "margin", [("part", RND), ("whole", REVENUE)], "percent"),
    "effective_tax_rate": (
        r"\beffective tax rate\b|\btax rate\b",
        "effective_tax_rate", [("tax", INCOME_TAX), ("pretax", PRETAX_INCOME)], "percent"),
    "return_on_equity": (
        r"\breturn on (?:shareholders'?|stockholders'?|common )?\s*equity\b|\broe\b",
        "return_on_equity", [("income", NET_INCOME), ("base", EQUITY)], "percent"),
    "return_on_assets": (
        r"\breturn on (?:total )?assets\b|\broa\b",
        "return_on_assets", [("income", NET_INCOME), ("base", ASSETS)], "percent"),
    "current_ratio": (
        r"\bcurrent ratio\b|\bliquidity ratio\b",
        "current_ratio", [("assets", CURRENT_ASSETS), ("liabilities", CURRENT_LIABILITIES)], "ratio"),
    "debt_to_equity": (
        r"\bdebt[- ]to[- ]equity\b|\bleverage ratio\b",
        "debt_to_equity", [("debt", LONG_TERM_DEBT), ("equity", EQUITY)], "ratio"),
    "free_cash_flow": (
        r"\bfree cash flow\b|\bfcf\b",
        "free_cash_flow", [("ocf", OPERATING_CASH_FLOW), ("capex", CAPEX)], "amount"),
}

SHARE_OF_REVENUE_RE = re.compile(
    r"(?:share|percent(?:age)?|proportion|portion|contribution) of (?:[\w'.]+\s+){0,2}?(?:revenue|net sales|sales)"
    r"|as a percent(?:age)? of (?:total )?(?:revenue|net sales|sales)"
    r"|what percent(?:age)? of (?:total )?(?:revenue|net sales|sales)"
)

# Order matters: first match wins (more specific operations first).
OPERATION_RULES = [
    ("cagr", r"\bcagr\b|\bcompound(?:ed)? annual growth"),
    ("growth_series", r"\btrend\b|\bover the (?:last|past) \w+ years\b|\beach year\b|\byear by year\b"),
    ("ratio", r"\bhow many times\b|\btimes (?:larger|bigger|higher|more|greater)\b|\bratio (?:of|between)\b"),
    ("percentage_change", r"\bgrowth\b|\bgr[eo]w\b|\bgrown\b|\bpercent(?:age)?\s+(?:change|increase|decrease|growth|decline)\b"
                          r"|\bby what percent|\b(?:yoy|year[- ]over[- ]year)\b|\brate of (?:change|growth)\b"
                          r"|\b% (?:change|increase|decrease)\b"),
    ("difference", r"\bhow much (?:more|less|higher|lower|larger|smaller|bigger|greater)\b|\bdifference\b"
                   r"|\bby how much\b|\bgap\b|\b(?:increase|decrease|decline|rise|fall|drop)d? by\b"),
    ("change", r"\bchange[ds]?\b|\bincrease[ds]?\b|\bdecrease[ds]?\b|\bdeclin\w*\b|\bimprov\w*\b|\bevolv\w*\b"
               r"|\bfrom (?:fiscal |fy\s?)?\d{4} to\b|\bbetween (?:fiscal |fy\s?)?\d{4} and\b"),
    ("compare", r"\bcompar\w*\b|\bwhich\b.*\b(?:higher|lower|more|less|larger|smaller|bigger|greater|most|least)\b"
                r"|\bhigher\b|\blower\b|\bversus\b|\bvs\.?\b|\boutperform"),
]


# ============================================================
# DATA CLASSES
# ============================================================

@dataclass
class QueryPlan:
    question: str
    mode: str                                 # none | lookup | calculation
    operation: str | None = None
    companies: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    metric_keys: list[str] = field(default_factory=list)
    metric_phrases: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    derived: str | None = None
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "mode": self.mode, "operation": self.operation, "companies": self.companies,
            "years": self.years, "metric_keys": self.metric_keys, "metric_phrases": self.metric_phrases,
            "entities": [f"{e['label']}:{e['name']}" for e in self.entities],
            "derived": self.derived, "reason": self.reason,
        }


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict:
        return {"check": self.name, "passed": self.passed, "detail": self.detail}


@dataclass
class Calculation:
    label: str
    result: CalculationResult | None
    checks: list[Check]
    error: str | None = None

    @property
    def verified(self) -> bool:
        return self.result is not None and all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "verified": self.verified,
            "error": self.error,
            "checks": [c.to_dict() for c in self.checks],
            "result": self.result.to_dict() if self.result else None,
        }


@dataclass
class ReasoningResult:
    question: str
    plan: QueryPlan
    facts: list[dict] = field(default_factory=list)
    calculations: list[Calculation] = field(default_factory=list)
    status: str = "ok"                        # ok | not_numerical | insufficient_evidence | failed_validation
    messages: list[str] = field(default_factory=list)

    @property
    def requires_calculation(self) -> bool:
        return self.plan.mode == "calculation"

    @property
    def verified(self) -> bool:
        if self.plan.mode == "none":
            return False
        if self.plan.mode == "lookup":
            return bool(self.facts) and all(f["checks_passed"] for f in self.facts)
        return bool(self.calculations) and all(c.verified for c in self.calculations)

    @property
    def sources(self) -> dict:
        chunks, cells, filings = [], [], []
        for fact in self.facts:
            for chunk in fact.get("chunk_ids", []):
                if chunk not in chunks:
                    chunks.append(chunk)
            for cell in fact.get("cells", []):
                ref = f"{fact.get('filing_id')}:{cell}"
                if ref not in cells:
                    cells.append(ref)
            if fact.get("filing_id") and fact["filing_id"] not in filings:
                filings.append(fact["filing_id"])
        return {"filings": filings, "chunks": chunks, "cells": cells}

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "status": self.status,
            "mode": self.plan.mode,
            "verified": self.verified,
            "plan": self.plan.to_dict(),
            "facts": self.facts,
            "calculations": [c.to_dict() for c in self.calculations],
            "sources": self.sources,
            "messages": self.messages,
        }

    def for_llm(self) -> str:
        """
        Compact, verified block for the LLM prompt. The LLM must use these
        numbers as given and must not recompute them.
        """

        if self.plan.mode == "none":
            return ""

        lines = ["VERIFIED FINANCIAL FACTS (from the filings; use exactly as given):"]
        for fact in self.facts:
            lines.append(
                f"- {fact['company']} | {fact['metric']}{fact['dims']} | FY{fact['period_year']} = "
                f"{fact['raw']} {fact['unit'] or ''}  [source: {fact['filing_id']}, cell {fact['cells'][0] if fact['cells'] else '?'}, "
                f"chunk {fact['chunk_ids'][0] if fact['chunk_ids'] else '?'}]"
            )

        for calc in self.calculations:
            if calc.result is None:
                lines.append(f"- {calc.label}: NOT CALCULATED ({calc.error})")
                continue
            r = calc.result
            lines.append(f"CALCULATION ({'verified' if calc.verified else 'NOT verified'}): {calc.label}")
            lines.append(f"  formula: {r.formula}")
            lines.append(f"  result: {r.display}" + (f" ({r.direction})" if r.direction else ""))
            for warning in r.warnings:
                lines.append(f"  note: {warning}")

        if self.status != "ok":
            lines.append(f"STATUS: {self.status} - {'; '.join(self.messages)}")

        return "\n".join(lines)


# ============================================================
# REASONER
# ============================================================

class NumericalReasoner:
    """
    Plans, fetches and validates facts, and calls calculation_engine.
    Facts come from the Neo4j graph (the same store the retriever uses).
    """

    def __init__(self, graph):
        self.graph = graph                    # graph_retriever.GraphRetriever
        self._chunk_text: dict[str, str] = {}

    @classmethod
    def load(cls, graph=None) -> "NumericalReasoner":
        if graph is None:
            from graph_retriever import GraphRetriever
            graph = GraphRetriever.load()
        return cls(graph)

    # ---------------- 1-3. plan ----------------

    def plan(self, question: str) -> QueryPlan:

        analysis = self.graph.analyze(question)
        q = question.lower().replace("’", "'")

        plan = QueryPlan(
            question=question,
            mode="none",
            companies=analysis["companies"],
            years=sorted(analysis["years"]),
            metric_keys=analysis["metric_keys"],
            metric_phrases=analysis["metric_phrases"],
            entities=[e for e in analysis["entities"] if e["label"] in ("Segment", "Product", "Geography")],
        )

        operation = next((name for name, pattern in OPERATION_RULES if re.search(pattern, q)), None)

        # Derived metrics (margins, ratios ...) take precedence over raw metrics.
        for name, (pattern, _op, _components, _kind) in DERIVED_METRICS.items():
            if re.search(pattern, q):
                plan.mode, plan.derived = "calculation", name
                plan.operation = operation if operation in ("change", "percentage_change", "difference", "compare", "growth_series") else None
                plan.reason = f"derived metric '{name}'"
                return plan

        if plan.entities and SHARE_OF_REVENUE_RE.search(q):
            plan.mode, plan.derived, plan.operation = "calculation", "share_of_revenue", None
            plan.reason = "share of revenue for a segment/product"
            return plan

        if not plan.metric_keys:
            plan.reason = "no financial metric in the question (qualitative)"
            return plan

        if operation is None and len(plan.companies) > 1:
            operation = "compare"

        if operation is None:
            plan.mode, plan.reason = "lookup", "single reported figure"
            return plan

        plan.mode, plan.operation = "calculation", operation
        plan.reason = f"operation '{operation}' on {plan.metric_phrases}"
        return plan

    # ---------------- 4. facts ----------------

    def fetch_fact(self, company: str, concepts: list[str], year: int, entities: list[dict] | None = None) -> dict | None:
        """
        Best fact for (company, metric, fiscal year): consolidated unless
        an entity is given; prefers the filing of that same year and
        primary statements (graph_retriever.metric_facts ranking).
        """

        for concept in concepts:
            facts = self.graph.metric_facts({
                "metric_keys": [concept], "companies": [company], "years": [year],
                "entities": entities or [],
            })
            facts = [f for f in facts if f["company_id"] == company and f["period_year"] == year]
            if entities:
                names = {e["name"] for e in entities}
                facts = [f for f in facts if set(f["dimensions"]) & names]
            if facts:
                return facts[0]
        return None

    def source_text(self, chunk_ids: list[str]) -> str:
        missing = [c for c in chunk_ids if c not in self._chunk_text]
        if missing:
            for row in self.graph._run("MATCH (c:Chunk) WHERE c.key IN $ids RETURN c.key AS k, c.content AS t", ids=missing):
                self._chunk_text[row["k"]] = row["t"] or ""
        return " ".join(self._chunk_text.get(c, "") for c in chunk_ids)

    # ---------------- 5. validation ----------------

    def validate(self, slots: list[tuple[str, str, int, list[str], dict | None]], same_metric: bool,
                 entities: list[dict] | None = None) -> tuple[list[Check], list[Operand]]:
        """
        slots: (role, company, year, concepts, fact). Returns checks and the
        operands built from facts (in slot order).
        """

        checks: list[Check] = []
        operands: list[Operand] = []

        missing = [f"{c} {k[0].split(':')[-1]} FY{y}" for _role, c, y, k, f in slots if f is None]
        checks.append(Check("fact_found", not missing, "missing: " + ", ".join(missing) if missing else "all facts found"))
        if missing:
            return checks, operands

        facts = [f for *_rest, f in slots]

        wrong_company = [f"{f['company_id']}!={c}" for _r, c, _y, _k, f in slots if f["company_id"] != c]
        checks.append(Check("company_match", not wrong_company, ", ".join(wrong_company) or "ok"))

        wrong_year = [f"{f['period_year']}!={y}" for _r, _c, y, _k, f in slots if f["period_year"] != y]
        checks.append(Check("period_match", not wrong_year, ", ".join(wrong_year) or "ok"))

        if same_metric:
            metrics = {f["metric_key"] for f in facts}
            checks.append(Check("metric_consistent", len(metrics) == 1, ", ".join(sorted(metrics))))

        if entities:
            names = {e["name"] for e in entities}
            ok = all(not f["dimensions"] or set(f["dimensions"]) & names for f in facts)
            checks.append(Check("dimension_match", ok, f"requested {sorted(names)}"))
        else:
            dims = [f"{f['metric']} [{', '.join(f['dimensions'])}]" for f in facts if f["dimensions"]]
            checks.append(Check("consolidated", not dims, ", ".join(dims) or "consolidated figures"))

        not_in_source = []
        for f in facts:
            text = self.source_text(f.get("chunk_ids") or [])
            if not _contains_figure(text, f["raw"]):
                not_in_source.append(f"{f['company_id']} {f['metric']} FY{f['period_year']} {f['raw']}")
        checks.append(Check("value_in_source", not not_in_source,
                            "not found in cited chunk: " + ", ".join(not_in_source) if not_in_source else "every value appears in its cited chunk"))

        for f in facts:
            operands.append(Operand.from_fact(f))

        return checks, operands

    # ---------------- 6. execute ----------------

    def reason(self, question: str, retrieval: dict | None = None) -> ReasoningResult:
        """
        Full numerical reasoning for a question. `retrieval` (optional) is
        the RerankedRetriever.retrieve() output; facts whose evidence chunk
        is among the reranked candidates are marked `in_retrieved_context`.
        """

        plan = self.plan(question)
        result = ReasoningResult(question=question, plan=plan)

        if plan.mode == "none":
            result.status = "not_numerical"
            result.messages.append(plan.reason)
            return result

        if not plan.companies:
            result.status = "insufficient_evidence"
            result.messages.append("No company identified in the question.")
            return result

        latest = max(self.graph.years) if self.graph.years else None
        context_chunks = {c.get("chunk_id") for c in (retrieval or {}).get("reranked_chunks", [])}

        if plan.derived:
            self._run_derived(plan, result, latest)
        elif plan.mode == "lookup":
            self._run_lookup(plan, result, latest)
        else:
            self._run_operation(plan, result, latest)

        for fact in result.facts:
            fact["in_retrieved_context"] = bool(set(fact.get("chunk_ids", [])) & context_chunks) if retrieval else None

        if result.status == "ok":
            if plan.mode == "calculation" and not result.calculations:
                result.status = "insufficient_evidence"
            elif not result.verified:
                result.status = "failed_validation"

        return result

    # -- helpers --

    def _record_fact(self, result: ReasoningResult, fact: dict, checks_passed: bool) -> None:
        if any(f["fact_id"] == fact["fact_id"] for f in result.facts):
            return
        result.facts.append({
            "fact_id": fact["fact_id"],
            "company_id": fact["company_id"],
            "company": fact["company"],
            "metric": fact["metric"],
            "metric_key": fact["metric_key"],
            "dims": f" [{', '.join(fact['dimensions'])}]" if fact["dimensions"] else "",
            "period_year": fact["period_year"],
            "raw": fact["raw"],
            "unit": fact["unit"],
            "label": fact["label"],
            "statement_type": fact["statement_type"],
            "filing_id": fact["filing_id"],
            "cells": fact["cells"],
            "chunk_ids": fact["chunk_ids"],
            "checks_passed": checks_passed,
        })

    def _calculate(self, result: ReasoningResult, label: str, operation: str, slots: list, same_metric: bool,
                   entities: list[dict] | None = None, **kwargs) -> Calculation | None:

        checks, operands = self.validate(slots, same_metric, entities)
        passed = all(c.passed for c in checks)

        for *_rest, fact in slots:
            if fact is not None:
                self._record_fact(result, fact, passed)

        if not passed:
            failed = [f"{c.name}: {c.detail}" for c in checks if not c.passed]
            calc = Calculation(label, None, checks, error="validation failed - " + "; ".join(failed))
            result.calculations.append(calc)
            return calc

        try:
            calc = Calculation(label, engine.calculate(operation, *operands, **kwargs), checks)
        except CalculationError as error:
            calc = Calculation(label, None, checks + [Check("calculable", False, str(error))], error=str(error))

        result.calculations.append(calc)
        return calc

    def _metric_name(self, plan: QueryPlan) -> str:
        info = self.graph.metric_info.get(plan.metric_keys[0], {}) if plan.metric_keys else {}
        return info.get("name") or (plan.metric_phrases[0] if plan.metric_phrases else "metric")

    def _years_for_change(self, plan: QueryPlan, latest: int | None) -> tuple[int, int] | None:
        if len(plan.years) >= 2:
            return plan.years[0], plan.years[-1]
        if len(plan.years) == 1:
            return plan.years[0] - 1, plan.years[0]          # YoY vs prior year
        return (latest - 1, latest) if latest else None

    # -- lookup --

    def _run_lookup(self, plan: QueryPlan, result: ReasoningResult, latest: int | None) -> None:
        years = plan.years or ([latest] if latest else [])
        for company in plan.companies:
            for year in years:
                fact = self.fetch_fact(company, plan.metric_keys, year, plan.entities)
                checks, _ = self.validate([("value", company, year, plan.metric_keys, fact)], False, plan.entities)
                if fact is None:
                    result.messages.append(f"No {self._metric_name(plan)} for {company} FY{year}.")
                    result.status = "insufficient_evidence"
                    continue
                self._record_fact(result, fact, all(c.passed for c in checks))
                if not all(c.passed for c in checks):
                    result.messages += [f"{c.name}: {c.detail}" for c in checks if not c.passed]

    # -- operations on one metric --

    def _run_operation(self, plan: QueryPlan, result: ReasoningResult, latest: int | None) -> None:

        name = self._metric_name(plan)
        keys = plan.metric_keys[:1] + [k for k in plan.metric_keys[1:] if self.graph.metric_info.get(k, {}).get("name") == name]
        entities = plan.entities
        op = plan.operation

        cross_company = len(plan.companies) > 1 and op in ("compare", "difference", "ratio", "percentage_change") \
            and len(plan.years) <= 1

        if cross_company:
            year = plan.years[0] if plan.years else latest
            slots = [("value", c, year, keys, self.fetch_fact(c, keys, year, entities)) for c in plan.companies]
            self._calculate(result, f"{name} FY{year}: {' vs '.join(plan.companies)}", "compare", slots, True, entities)
            if op == "ratio" and len(slots) == 2:
                self._calculate(result, f"{name} FY{year}: ratio {plan.companies[0]} / {plan.companies[1]}",
                                "ratio", slots, True, entities)
            return

        for company in plan.companies:

            if op in ("cagr", "growth_series"):
                years = plan.years if len(plan.years) >= 2 else ([plan.years[0] - 2, plan.years[0]] if plan.years else [latest - 2, latest])
                span = list(range(years[0], years[-1] + 1)) if op == "growth_series" else [years[0], years[-1]]
                slots = [("value", company, y, keys, self.fetch_fact(company, keys, y, entities)) for y in span]
                if op == "cagr":
                    self._calculate(result, f"{company} {name} CAGR FY{span[0]}-FY{span[-1]}", "cagr", slots, True,
                                    entities, years=span[-1] - span[0])
                else:
                    self._calculate(result, f"{company} {name} YoY FY{span[0]}-FY{span[-1]}", "growth_series",
                                    slots, True, entities)
                continue

            pair = self._years_for_change(plan, latest)
            if pair is None:
                result.messages.append("No periods identified.")
                continue

            old_year, new_year = pair
            slots = [
                ("old", company, old_year, keys, self.fetch_fact(company, keys, old_year, entities)),
                ("new", company, new_year, keys, self.fetch_fact(company, keys, new_year, entities)),
            ]
            label = f"{company} {name} FY{old_year} -> FY{new_year}"

            if op in ("difference", "change", "compare"):
                self._calculate(result, f"{label}: change", "difference", slots, True, entities)
            if op in ("percentage_change", "change", "compare"):
                self._calculate(result, f"{label}: % change", "percentage_change", slots, True, entities)
            if op == "ratio":
                self._calculate(result, f"{label}: ratio", "ratio", slots[::-1], True, entities)

    # -- derived metrics --

    def _derived_for(self, plan: QueryPlan, result: ReasoningResult, company: str, year: int) -> Calculation | None:
        """One derived metric for one company and year."""

        if plan.derived == "share_of_revenue":
            part = self.fetch_fact(company, REVENUE, year, plan.entities)
            whole = self.fetch_fact(company, REVENUE, year, None)
            name = ", ".join(e["name"] for e in plan.entities)
            return self._calculate(result, f"{company} {name} share of revenue FY{year}", "share_of_total",
                                   [("part", company, year, REVENUE, part), ("whole", company, year, REVENUE, whole)],
                                   False, plan.entities)

        _pattern, operation, components, _kind = DERIVED_METRICS[plan.derived]
        slots = []

        for role, concepts in components:
            if concepts == "gross_profit":
                fact = self.fetch_fact(company, GROSS_PROFIT, year)
                if fact is None:
                    # Filers without a gross-profit line (Amazon): revenue - cost of sales.
                    revenue = self.fetch_fact(company, REVENUE, year)
                    cost = self.fetch_fact(company, COST_OF_SALES, year)
                    gp = self._calculate(result, f"{company} gross profit FY{year} (revenue - cost of sales)",
                                         "gross_profit", [("revenue", company, year, REVENUE, revenue),
                                                          ("cost", company, year, COST_OF_SALES, cost)], False)
                    if gp is None or not gp.verified:
                        return None
                    slots.append(("derived", company, year, GROSS_PROFIT, {
                        "_operand": Operand(gp.result.value, unit=gp.result.unit,
                                            scale=gp.result.details.get("scale", 1),
                                            label="Gross profit (derived)", company=company, period=year)}))
                    continue
                slots.append((role, company, year, GROSS_PROFIT, fact))
            else:
                slots.append((role, company, year, concepts, self.fetch_fact(company, concepts, year)))

        derived_inputs = [s for s in slots if s[4] and "_operand" in s[4]]
        if derived_inputs:
            # Validate the reported facts only; the derived operand was verified above.
            reported = [s for s in slots if not (s[4] and "_operand" in s[4])]
            checks, operands = self.validate(reported, False)
            for *_r, fact in reported:
                if fact:
                    self._record_fact(result, fact, all(c.passed for c in checks))
            ordered = []
            it = iter(operands)
            for s in slots:
                ordered.append(s[4]["_operand"] if "_operand" in s[4] else next(it))
            if not all(c.passed for c in checks):
                calc = Calculation(f"{company} {plan.derived} FY{year}", None, checks, error="validation failed")
                result.calculations.append(calc)
                return calc
            try:
                calc = Calculation(f"{company} {plan.derived} FY{year}", engine.calculate(operation, *ordered), checks)
            except CalculationError as error:
                calc = Calculation(f"{company} {plan.derived} FY{year}", None, checks, error=str(error))
            result.calculations.append(calc)
            return calc

        return self._calculate(result, f"{company} {plan.derived} FY{year}", operation, slots, False)

    def _run_derived(self, plan: QueryPlan, result: ReasoningResult, latest: int | None) -> None:

        kind = DERIVED_METRICS[plan.derived][3] if plan.derived in DERIVED_METRICS else "percent"
        changing = plan.operation in ("change", "percentage_change", "difference", "compare", "growth_series")

        if changing and len(plan.companies) == 1 and len(plan.years) >= 2 or (changing and len(plan.years) == 1 and len(plan.companies) == 1):
            old_year, new_year = self._years_for_change(plan, latest)
            company = plan.companies[0]
            old = self._derived_for(plan, result, company, old_year)
            new = self._derived_for(plan, result, company, new_year)
            if old and new and old.verified and new.verified:
                change_op = "percentage_point_change" if kind == "percent" else "difference"
                a = Operand(old.result.value, unit="percent" if kind == "percent" else old.result.unit,
                            label=plan.derived, company=company, period=old_year)
                b = Operand(new.result.value, unit="percent" if kind == "percent" else new.result.unit,
                            label=plan.derived, company=company, period=new_year)
                result.calculations.append(Calculation(
                    f"{company} {plan.derived} FY{old_year} -> FY{new_year}",
                    engine.calculate(change_op, a, b),
                    [Check("inputs_verified", True, "both periods verified above")],
                ))
            return

        year = plan.years[-1] if plan.years else latest
        per_company = [self._derived_for(plan, result, company, year) for company in plan.companies]

        # Several companies: rank the derived values as well.
        verified = [c for c in per_company if c and c.verified]
        if len(verified) > 1:
            unit = "percent" if kind == "percent" else verified[0].result.unit
            operands = [Operand(c.result.value, unit=unit, label=plan.derived, company=company, period=year)
                        for c, company in zip(per_company, plan.companies) if c and c.verified]
            result.calculations.append(Calculation(
                f"{plan.derived} FY{year}: {' vs '.join(plan.companies)}",
                engine.compare(*operands),
                [Check("inputs_verified", True, "each company verified above")],
            ))


# ============================================================
# HELPERS
# ============================================================

def _contains_figure(text: str, raw: str) -> bool:
    figure = (raw or "").strip("()$ ").rstrip("%")
    if not figure:
        return False
    return re.search(rf"(?<![\d.,]){re.escape(figure)}(?![\d,]|\.\d)", text or "") is not None


def requires_numerical_reasoning(question: str, reasoner: NumericalReasoner) -> bool:
    """True when the question needs a lookup or a calculation (not purely qualitative)."""
    return reasoner.plan(question).mode != "none"


# ============================================================
# SELF-TEST
# ============================================================

# (question, expected mode, expected primary value or None)
TEST_CASES = [
    ("What cybersecurity risks does Microsoft describe?", "none", None),
    ("What was Apple's net income in fiscal 2025?", "lookup", "112,010"),
    ("What was Apple's revenue growth from 2024 to 2025?", "calculation", 6.43),
    ("How did Microsoft's net income change from fiscal 2024 to 2025?", "calculation", 13696),
    ("How much higher was Apple's net income than Microsoft's in 2025?", "calculation", 10178),
    ("Compare Amazon and Microsoft revenue in 2025", "calculation", 435200),
    ("What was Amazon's operating income CAGR from 2023 to 2025?", "calculation", 47.31),
    ("What was Apple's gross margin percentage in fiscal 2025?", "calculation", 46.91),
    ("What was Amazon's gross margin percentage in 2025?", "calculation", None),
    ("What was Microsoft's operating margin in fiscal 2025?", "calculation", 45.62),
    ("What share of Apple's net sales came from iPhone in 2025?", "calculation", 50.36),
    ("What was Amazon's free cash flow in 2024?", "calculation", 32878),
    ("What was Apple's return on equity in 2025?", "calculation", 151.91),
    ("What was Microsoft's current ratio at the end of fiscal 2025?", "calculation", None),
    ("How did Apple's gross margin percentage change from 2024 to 2025?", "calculation", None),
]


def _primary_value(result: ReasoningResult):
    if result.plan.mode == "lookup":
        return result.facts[0]["raw"] if result.facts else None
    if result.plan.operation == "change" or (result.calculations and result.plan.derived is None):
        first = next((c for c in result.calculations if c.result), None)
        return float(first.result.value) if first else None
    last = next((c for c in reversed(result.calculations) if c.result and c.result.operation not in ("gross_profit",)), None)
    if result.plan.derived and len(result.plan.companies) == 1 and result.calculations:
        first = next((c for c in result.calculations if c.result and c.result.operation != "gross_profit"), None)
        return float(first.result.value) if first else None
    return float(last.result.value) if last else None


def run_tests(reasoner: NumericalReasoner) -> bool:

    passed = 0

    for question, expected_mode, expected_value in TEST_CASES:

        result = reasoner.reason(question)
        value = _primary_value(result)

        ok = result.plan.mode == expected_mode
        if expected_value is not None:
            if isinstance(expected_value, str):
                ok = ok and value == expected_value
            else:
                ok = ok and value is not None and abs(value - expected_value) < 0.01
        if expected_mode != "none":
            ok = ok and result.verified

        passed += ok
        print(f"\n{'PASS' if ok else 'FAIL'}  {question}")
        print(f"      mode={result.plan.mode} op={result.plan.operation} derived={result.plan.derived} "
              f"status={result.status} verified={result.verified}")
        for calc in result.calculations:
            if calc.result:
                print(f"      {calc.label}: {calc.result.display}   [{calc.result.formula}]")
            else:
                print(f"      {calc.label}: NOT CALCULATED - {calc.error}")
        if result.plan.mode == "lookup":
            for fact in result.facts:
                print(f"      {fact['company']} {fact['metric']} FY{fact['period_year']} = {fact['raw']} {fact['unit']}")

    # Guard: mismatched metrics must be rejected before any arithmetic.
    revenue_2024 = reasoner.fetch_fact("apple", REVENUE, 2024)
    income_2025 = reasoner.fetch_fact("apple", NET_INCOME, 2025)
    checks, _ = reasoner.validate([("old", "apple", 2024, REVENUE, revenue_2024),
                                   ("new", "apple", 2025, NET_INCOME, income_2025)], same_metric=True)
    guard = not all(c.passed for c in checks) and any(c.name == "metric_consistent" and not c.passed for c in checks)
    passed += guard
    print(f"\n{'PASS' if guard else 'FAIL'}  rejects 'revenue 2024 vs net income 2025' (metric_consistent check)")

    total = len(TEST_CASES) + 1
    print(f"\n{passed}/{total} reasoning checks passed")
    return passed == total


def main():

    parser = argparse.ArgumentParser(description="FinSage numerical reasoning")
    parser.add_argument("--query")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--json", action="store_true", help="print the full trace as JSON")
    args = parser.parse_args()

    reasoner = NumericalReasoner.load()

    try:
        if args.query:
            result = reasoner.reason(args.query)
            print(json.dumps(result.to_dict(), indent=2, default=str) if args.json else result.for_llm() or
                  f"[{result.status}] {'; '.join(result.messages)}")
        if args.test or not args.query:
            ok = run_tests(reasoner)
            raise SystemExit(0 if ok else 1)
    finally:
        reasoner.graph.close()


if __name__ == "__main__":
    main()
