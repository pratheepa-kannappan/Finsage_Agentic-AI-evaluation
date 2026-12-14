"""
FinSage - Query Planner Agent (POC Phase 7: agentic layer)

Purpose
-------
The "brain" of the agentic layer. It UNDERSTANDS the question and returns a
structured, dependency-ordered TASK PLAN that agent_orchestrator.py executes.
It does NOT retrieve evidence, calculate, verify or write the answer.

                         USER QUESTION
                               |
                       query_planner.py   <- this file
                               |
            +------------------+------------------+
            v                  v                  v
     Retrieval Agent     Financial Agent    Comparison Agent
    (facts, passages,   (calculation_engine  (rank / compare
     graph relations)    via the reasoner)    results)
            +------------------+------------------+
                               v
                      Verification Agent
                               v
                       Answer Generator

What the planner decides
------------------------
1. Intent      lookup | change | comparison | comparison_of_change |
               derived_metric | qualitative | relationship | unanswerable
2. Slots       companies, metric (phrase + XBRL concepts, or a derived metric
               such as operating margin), fiscal years, operation, whether an
               explanation is requested ("explain", "why", "drivers" ...)
3. Data check  every (company, metric, fiscal year) it needs is checked against
               the facts actually extracted from the filings
               (data/tables/*/*/facts.jsonl) AND the dataset scope: the fiscal
               years of the filings (FY2024, FY2025). Prior-year comparison
               columns (e.g. FY2023 inside the FY2024 10-K) are out of scope
               unless FINSAGE_INCLUDE_COMPARATIVE_YEARS=1. Missing or
               out-of-scope data becomes a GAP and no task is created for it -
               the planner never invents values.
4. Tasks       one task per unit of work, with the agent that owns it, its
               parameters and the tasks it depends on (a DAG). Independent
               tasks share an execution level and may run in parallel.

Understanding is NOT re-implemented here: the planner reuses
NumericalReasoner.plan() (operation and derived-metric rules) and
GraphRetriever.analyze() (companies, years, metrics, entities, relation
intents) - the same logic the existing pipeline uses.

Plan shape (agent_orchestrator.py contract)
-------------------------------------------
    TaskPlan.status      ready | partial | unanswerable
    TaskPlan.tasks       [Task(id, agent, action, params, depends_on, description)]
    TaskPlan.gaps        human-readable missing data (passed to the answer)
    TaskPlan.execution_levels()  -> [[task ids runnable together], ...]

    TaskPlan.final_task  the post-answer verification task (its output is the result)
    TaskPlan.policy      retry / flag policy when verification fails

    agents  : retrieval | financial | comparison | verification | answer
    actions : fetch_fact, retrieve_passages, graph_relations      (retrieval)
              calculate                                           (financial)
              compare                                             (comparison)
              verify_evidence  (gate BEFORE the answer: facts vs filing cells,
                                calculations recomputed, passage sources)
              verify_answer    (gate AFTER the answer: numbers via numeric_verifier,
                                citation ids resolve, numbers cited)   (verification)
              generate_answer                                     (answer)

    Task ids are sequential in execution order (T1 runs first).

Run from the FinSage root (Neo4j running):

    python src/agents/query_planner.py --question "Compare Apple's and Microsoft's revenue growth between fiscal 2024 and 2025 and explain which company grew faster"
    python src/agents/query_planner.py --question "..." --json
    python src/agents/query_planner.py --test
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_DIR.parent
for sub in ("", "graph", "reasoning"):
    path = str(SRC_DIR / sub) if sub else str(SRC_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

import numerical_reasoning as nr  # noqa: E402
from graph_retriever import COMPANY_ALIASES  # noqa: E402
from numerical_reasoning import DERIVED_METRICS, NumericalReasoner, QueryPlan  # noqa: E402

FACTS_GLOB = "data/tables/*/*/facts.jsonl"

COMPANY_NAMES = {"apple": "Apple Inc.", "microsoft": "Microsoft Corporation", "amazon": "Amazon.com, Inc."}
SHORT_NAMES = {"apple": "Apple", "microsoft": "Microsoft", "amazon": "Amazon"}
FISCAL_YEAR_END = {"apple": "late September", "microsoft": "30 June", "amazon": "31 December"}

# Readable labels for derived metrics whose key is not a phrase ("rd_intensity").
DERIVED_LABELS = {"rd_intensity": "R&D as a percentage of revenue"}
# Derived metrics a filer may report itself (non-GAAP line): use that line when the
# company's own filing has it, compute the generic definition only otherwise.
# Amazon's FCF nets proceeds from property sales; OCF - capex would contradict it.
REPORTED_DERIVED = {"free_cash_flow": "label:free cash flow"}

# Companies people ask about that are NOT in the corpus (name -> display name).
OUT_OF_CORPUS = {
    "tesla": "Tesla", "alphabet": "Alphabet", "google": "Alphabet (Google)", "meta": "Meta Platforms",
    "facebook": "Meta Platforms", "nvidia": "Nvidia", "netflix": "Netflix", "ibm": "IBM", "oracle": "Oracle",
    "intel": "Intel", "samsung": "Samsung", "salesforce": "Salesforce", "adobe": "Adobe", "walmart": "Walmart",
    "berkshire": "Berkshire Hathaway", "jpmorgan": "JPMorgan Chase", "sony": "Sony", "openai": "OpenAI",
    "cisco": "Cisco", "qualcomm": "Qualcomm", "amd": "AMD",
}

# Capitalised words that take "'s" but are not company names ("What's", "Company's").
NOT_COMPANY_WORDS = {"what", "that", "it", "here", "there", "who", "where", "how", "let", "he", "she", "company",
                     "today", "year", "fiscal", "which", "this", "everyone", "nobody", "management", "board"}

ALL_COMPANIES_RE = re.compile(
    r"\bwhich (?:company|firm|of the (?:three|3|companies))\b|\ball (?:three |3 )?companies\b|\beach company\b"
    r"|\bamong (?:the )?(?:three|3|these) companies\b|\bthe three companies\b")
EXPLAIN_RE = re.compile(
    r"\bexplain\w*\b|\bwhy\b|\breasons?\b|\bdrivers?\b|\bdr[io]ve\b|\bdriven\b|\bwhat caused\b|\bbecause\b"
    r"|\bfactors?\b|\bcontribut\w*\b|\baccount(?:s|ed)? for\b")
# What the orchestrator does when the post-answer verification fails.
DEFAULT_POLICY = {
    "max_answer_retries": 1,            # regenerate once, telling the generator which numbers / citations failed
    "on_final_failure": "FLAG",         # then return the answer flagged, with the failures listed (never silently)
    "on_evidence_failure": "drop_item_and_record_gap",
}

PEER_RE = re.compile(r"\b(?:its|their|the) (?:peers?|competitors?|rivals?)\b|\bpeer group\b"
                     r"|\bagainst (?:its )?(?:peers|competitors|rivals)\b|\bversus (?:its )?(?:peers|competitors)\b")

RELATION_INTENTS = ("acquisitions", "competitors", "subsidiaries", "investments", "peers", "segments")
CHANGE_OPERATIONS = ("percentage_change", "change", "difference", "cagr", "growth_series")


# ============================================================
# PLAN DATA STRUCTURES
# ============================================================

@dataclass
class Task:
    id: str
    agent: str              # retrieval | financial | comparison | verification | answer
    action: str
    description: str
    params: dict = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "agent": self.agent, "action": self.action, "description": self.description,
                "params": self.params, "depends_on": self.depends_on}


@dataclass
class TaskPlan:
    question: str
    intent: str
    status: str                                   # ready | partial | unanswerable
    companies: list[str] = field(default_factory=list)
    unsupported_companies: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    years_assumed: bool = False
    metric: dict = field(default_factory=dict)    # phrases, concepts, derived, label
    operation: str | None = None
    needs_explanation: bool = False
    relation: str | None = None
    tasks: list[Task] = field(default_factory=list)
    availability: list[dict] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    reasoner_plan: dict = field(default_factory=dict)
    fetched: dict = field(default_factory=dict, repr=False)   # (company, year, concepts, entities) -> task id
    final_task: str | None = None                             # the orchestrator's result comes from this task
    peer_basis: dict | None = None                            # graph-guided peer comparison (peers, relation, basis)
    policy: dict = field(default_factory=lambda: dict(DEFAULT_POLICY))

    # ---------- orchestration helpers ----------

    def task(self, task_id: str) -> Task:
        return next(t for t in self.tasks if t.id == task_id)

    def validate(self) -> list[str]:
        """Problems in the DAG (unknown dependencies, cycles); empty when valid."""
        ids = {t.id for t in self.tasks}
        problems = [f"{t.id} depends on unknown {d}" for t in self.tasks for d in t.depends_on if d not in ids]
        try:
            self.execution_levels()
        except ValueError as error:
            problems.append(str(error))
        return problems

    def execution_levels(self) -> list[list[str]]:
        """Topological levels: every task in a level only depends on earlier levels."""
        remaining = {t.id: set(t.depends_on) for t in self.tasks}
        done: set[str] = set()
        levels = []
        while remaining:
            ready = sorted((tid for tid, deps in remaining.items() if deps <= done), key=lambda x: int(x[1:]))
            if not ready:
                raise ValueError(f"dependency cycle among {sorted(remaining)}")
            levels.append(ready)
            done.update(ready)
            for tid in ready:
                remaining.pop(tid)
        return levels

    def to_dict(self) -> dict:
        return {
            "question": self.question, "intent": self.intent, "status": self.status,
            "companies": self.companies, "unsupported_companies": self.unsupported_companies,
            "years": self.years, "years_assumed": self.years_assumed, "metric": self.metric,
            "operation": self.operation, "needs_explanation": self.needs_explanation, "relation": self.relation,
            "tasks": [t.to_dict() for t in self.tasks], "execution_levels": self.execution_levels(),
            "availability": self.availability, "gaps": self.gaps, "notes": self.notes,
            "final_task": self.final_task, "policy": self.policy, "peer_basis": self.peer_basis,
            "reasoner_plan": self.reasoner_plan,
        }

    def describe(self) -> str:
        lines = [
            f"Question : {self.question}",
            f"Intent   : {self.intent}    status: {self.status.upper()}",
            f"Companies: {', '.join(self.companies) or '-'}"
            + (f"    not in corpus: {', '.join(self.unsupported_companies)}" if self.unsupported_companies else ""),
            f"Years    : {', '.join(f'FY{y}' for y in self.years) or '-'}" + ("  (assumed)" if self.years_assumed else ""),
            f"Metric   : {self.metric.get('label') or '-'}" + (f"   operation: {self.operation}" if self.operation else "")
            + ("   + explanation" if self.needs_explanation else "")
            + (f"   relation: {self.relation}" if self.relation else ""),
        ]
        if self.availability:
            lines.append("Data     : " + "; ".join(
                f"{a['company']} {a['metric']} FY{a['year']} {a['status']}" for a in self.availability))
        lines.append("Tasks:")
        for level, ids in enumerate(self.execution_levels(), start=1):
            for tid in ids:
                t = self.task(tid)
                deps = f"  <- {', '.join(t.depends_on)}" if t.depends_on else ""
                lines.append(f"  L{level} {t.id:<4} {t.agent:<12} {t.action:<18} {t.description}{deps}")
        lines.append(f"Result   : {self.final_task} (answer gate); on failure retry x{self.policy['max_answer_retries']}"
                     f" then {self.policy['on_final_failure']}")
        for gap in self.gaps:
            lines.append(f"Gap      : {gap}")
        for note in self.notes:
            lines.append(f"Note     : {note}")
        return "\n".join(lines)


# ============================================================
# DATA COVERAGE (what the filings actually contain)
# ============================================================

class DataCoverage:
    """
    Index of (company, XBRL concept) -> fiscal years with an extracted fact,
    and which filing each comes from. Metadata only - no values are used.

    Dataset scope: the fiscal years of the filings in the corpus
    (data/tables/<company>/<filing year>/ -> FY2024 and FY2025). A 10-K also
    prints prior-year comparison columns (e.g. FY2023 in the FY2024 filing);
    those years are OUT OF SCOPE unless explicitly included with
    include_comparative=True or FINSAGE_INCLUDE_COMPARATIVE_YEARS=1.
    """

    def __init__(self, root: Path = PROJECT_ROOT, include_comparative: bool | None = None):
        if include_comparative is None:
            include_comparative = os.environ.get("FINSAGE_INCLUDE_COMPARATIVE_YEARS", "").lower() in ("1", "true", "yes")
        self.include_comparative = include_comparative
        self.concept_years: dict[tuple[str, str], dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.fiscal_years: dict[str, set[int]] = defaultdict(set)      # years with income-statement results
        self.filing_years: dict[str, set[int]] = defaultdict(set)      # fiscal years of the filings themselves
        for path in sorted(root.glob(FACTS_GLOB)):
            company, filing = path.parts[-3], path.parts[-2]
            if filing.isdigit():
                self.filing_years[company].add(int(filing))
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    fact = json.loads(line)
                    year = fact.get("period_year")
                    if not isinstance(year, int):
                        continue
                    if fact.get("statement_type") == "income_statement":
                        self.fiscal_years[company].add(year)
                    if fact.get("xbrl_concept"):
                        self.concept_years[(company, fact["xbrl_concept"])][year].add(f"{company}-{filing}-10k")

    def in_scope(self, company: str) -> set[int]:
        return (self.fiscal_years.get(company, set()) | self.filing_years.get(company, set())) \
            if self.include_comparative else set(self.filing_years.get(company, set()))

    def check(self, company: str, concepts: list[str], year: int) -> tuple[str, list[str]]:
        """
        available     in a filing of the dataset scope
        out_of_scope  only in a prior-year comparison column (not included by default)
        missing       not in the filings at all
        unknown       metric not tracked by XBRL concept (retrieval decides)
        """
        exists, tracked, filings = False, False, []
        for concept in concepts:
            years = self.concept_years.get((company, concept))
            if years:
                tracked = True
                if year in years:
                    exists, filings = True, sorted(years[year])
                    break
        if not tracked:
            exists = year in self.fiscal_years.get(company, set()) | self.filing_years.get(company, set())
        if not exists:
            return "missing", []
        if year not in self.in_scope(company):
            return "out_of_scope", filings
        return ("available" if tracked else "unknown"), filings

    def latest_year(self, company: str | None = None) -> int | None:
        years = self.in_scope(company) if company else set().union(*(self.in_scope(c) for c in self.filing_years))
        return max(years) if years else None

    def scope_text(self) -> str:
        years = sorted(set().union(*self.filing_years.values())) if self.filing_years else []
        return (f"FY{years[0]}-FY{years[-1]} filings" if years else "no filings") \
            + (" + prior-year columns" if self.include_comparative else "")


def concept_family(keys: list[str]) -> list[str]:
    """Expand a concept to its alternatives used by the reasoner (e.g. both revenue concepts)."""
    families = [v for v in vars(nr).values()
                if isinstance(v, list) and v and all(isinstance(x, str) and x.startswith("us-gaap:") for x in v)]
    out: list[str] = []
    for key in keys:
        for family in families:
            if key in family:
                out += [k for k in family if k not in out]
        if key not in out:
            out.append(key)
    return out


# ============================================================
# QUERY PLANNER
# ============================================================

class QueryPlanner:

    def __init__(self, reasoner: NumericalReasoner, coverage: DataCoverage | None = None):
        self.reasoner = reasoner                    # shares the Neo4j connection with the pipeline
        self.graph = reasoner.graph
        self.coverage = coverage or DataCoverage()

    @classmethod
    def load(cls, reasoner: NumericalReasoner | None = None) -> "QueryPlanner":
        return cls(reasoner or NumericalReasoner.load())

    def close(self) -> None:
        self.graph.close()

    # ---------- understanding ----------

    @staticmethod
    def _unsupported(question: str, companies: list[str], relation: str | None) -> list[str]:
        """Companies outside the corpus that the question asks ABOUT (not as a competitor/entity)."""
        q = question.lower().replace("’", "'")
        found = [name for key, name in OUT_OF_CORPUS.items() if re.search(rf"\b{re.escape(key)}\b", q)]
        # possessive proper nouns: "Tesla's revenue"
        corpus_names = {alias for aliases in COMPANY_ALIASES.values() for alias in aliases}
        for match in re.finditer(r"\b([A-Z][A-Za-z0-9&-]{2,})'s\b", question.replace("’", "'")):
            name = match.group(1)
            if name.lower() in corpus_names or name.lower() in NOT_COMPANY_WORDS or name in found:
                continue        # "AMZN's", "What's", "Company's" are not outside companies
            found.append(name)
        found = list(dict.fromkeys(found))
        if relation and companies:
            return []          # "Does Microsoft compete with Google?" - Google is a graph entity, not a subject
        return found

    def _years(self, rplan: QueryPlan, intent: str) -> tuple[list[int], bool]:
        latest = self.coverage.latest_year()
        years = sorted(rplan.years)
        if intent in ("change", "comparison_of_change") or (intent == "derived_metric" and rplan.operation in CHANGE_OPERATIONS):
            if rplan.operation in ("growth_series", "cagr"):
                return (years, False) if len(years) >= 2 else ([latest - 2, latest - 1, latest], True)
            if len(years) >= 2:
                return [years[0], years[-1]], False
            if len(years) == 1:
                return [years[0] - 1, years[0]], True        # "growth in 2025" = FY2024 -> FY2025
            return [latest - 1, latest], True
        if years:
            return years, False
        return ([latest], True) if latest else ([], True)

    def _peer_set(self, company: str, competitors_only: bool = False) -> dict:
        """
        Corpus peers of a company from Neo4j.
            "competitors / rivals": competitors STATED in the filings (COMPETES_WITH,
                                    with evidence chunks); curated PEER_OF only if none
            "peers / peer group":   curated PEER_OF group plus stated competitors
        """
        rows = self.graph._run(
            """
            MATCH (c:Company {key: $company})-[r:COMPETES_WITH|PEER_OF]-(p:Company)
            WHERE p.key <> $company
            RETURN DISTINCT p.key AS peer, type(r) AS relation
            """, company=company)
        stated = sorted({r["peer"] for r in rows if r["relation"] == "COMPETES_WITH"})
        curated = sorted({r["peer"] for r in rows if r["relation"] == "PEER_OF"})
        if competitors_only and stated:
            return {"peers": stated, "relation": "competitors", "stated": stated,
                    "basis": "COMPETES_WITH stated in the 10-K filings"}
        if not competitors_only and (curated or stated):
            return {"peers": sorted(set(curated) | set(stated)), "relation": "peers", "stated": stated,
                    "basis": "curated PEER_OF group" + (" + COMPETES_WITH stated in the filings" if stated else "")}
        if curated:
            return {"peers": curated, "relation": "peers", "stated": [], "basis": "curated PEER_OF peer group"}
        others = [c for c in COMPANY_NAMES if c != company]
        return {"peers": others, "relation": "peers", "stated": [],
                "basis": "no graph peer edge; the other corpus companies"}

    # ---------- planning ----------

    def plan(self, question: str) -> TaskPlan:

        rplan = self.reasoner.plan(question)
        analysis = self.graph.analyze(question)
        intents = analysis.get("intents", [])
        relation = next((i for i in intents if i in RELATION_INTENTS), None)

        companies = list(rplan.companies)
        if not companies and ALL_COMPANIES_RE.search(question.lower()):
            companies = list(COMPANY_NAMES)
        unsupported = self._unsupported(question, companies, relation)

        # Graph-guided peer comparison: "Apple's net income vs its peers" -> peers from Neo4j.
        peer_info = None
        if len(companies) == 1 and rplan.mode != "none" and PEER_RE.search(question.lower()):
            peer_info = self._peer_set(companies[0],
                                       competitors_only=bool(re.search(r"competitor|rival", question.lower())))
            companies += [c for c in peer_info["peers"] if c not in companies]
            unsupported = []

        # ---- intent ----
        if rplan.mode == "none":
            intent = "relationship" if relation else "qualitative"
        elif rplan.derived:
            intent = "derived_metric"
        elif rplan.operation in CHANGE_OPERATIONS:
            intent = "comparison_of_change" if len(companies) > 1 else "change"
        elif rplan.operation in ("compare", "ratio") or len(companies) > 1:
            intent = "comparison"
        else:
            intent = "lookup"

        years, assumed = self._years(rplan, intent) if intent not in ("qualitative", "relationship") \
            else (sorted(rplan.years), False)

        plan = TaskPlan(
            question=question, intent=intent, status="ready", companies=companies,
            unsupported_companies=unsupported, years=years, years_assumed=assumed and bool(years),
            operation=rplan.operation, needs_explanation=bool(EXPLAIN_RE.search(question.lower())),
            relation=relation, reasoner_plan=rplan.to_dict(),
            metric={"phrases": rplan.metric_phrases, "concepts": concept_family(rplan.metric_keys),
                    "derived": rplan.derived,
                    "label": (rplan.derived or "").replace("_", " ") or ", ".join(rplan.metric_phrases),
                    "entities": [f"{e['label']}:{e['name']}" for e in rplan.entities]},
        )

        for name in unsupported:
            plan.gaps.append(f"{name} is not in the FinSage corpus (10-K filings of Apple, Microsoft and Amazon only).")
        if not companies:
            plan.intent, plan.status = "unanswerable", "unanswerable"
            if not unsupported:
                plan.gaps.append("No company from the corpus (Apple, Microsoft, Amazon) is named in the question.")
            self._finish(plan, numeric=[], evidence=[])
            return plan

        if plan.years_assumed:
            plan.notes.append(f"No fiscal year given: planned for {', '.join(f'FY{y}' for y in years)}.")
        if len(companies) > 1 and intent != "qualitative":
            plan.notes.append("Fiscal years end on different dates ("
                              + ", ".join(f"{SHORT_NAMES[c]}: {FISCAL_YEAR_END[c]}" for c in companies)
                              + "); figures are compared as each company's reported fiscal year.")

        builder = {
            "lookup": self._plan_values, "comparison": self._plan_values,
            "change": self._plan_change, "comparison_of_change": self._plan_change,
            "derived_metric": self._plan_derived,
            "qualitative": self._plan_qualitative, "relationship": self._plan_relationship,
        }[intent]
        numeric, evidence = builder(plan, rplan)

        if plan.needs_explanation and intent not in ("qualitative", "relationship"):
            evidence += self._explanation_tasks(plan)

        if peer_info:
            plan.peer_basis = peer_info
            plan.notes.append(f"Peer set from the Neo4j graph ({peer_info['basis']}): "
                              + ", ".join(SHORT_NAMES[c] for c in peer_info["peers"]) + ".")
            if peer_info.get("stated"):
                # Evidence only for competitors STATED in the filings (verifiable against filing text);
                # a curated peer group has no filing text, so it is reported as a note, not as evidence.
                evidence.append(self._add(plan, "retrieval", "graph_relations",
                                          f"Query Neo4j for {companies[0]} competitors (peer-set evidence)",
                                          {"company": companies[0], "relation": "competitors", "years": plan.years}))
            else:
                plan.notes.append("The peer group is curated (not stated in the filings), so it is not cited as evidence.")

        self._finish(plan, numeric, evidence)
        return plan

    # ---------- task helpers ----------

    def _add(self, plan: TaskPlan, agent: str, action: str, description: str, params: dict,
             depends_on: list[str] | None = None) -> str:
        task = Task(f"T{len(plan.tasks) + 1}", agent, action, description, params, depends_on or [])
        plan.tasks.append(task)
        return task.id

    def _fetch(self, plan: TaskPlan, company: str, year: int, concepts: list[str], label: str,
               entities: list[str] | None = None) -> str | None:
        """Retrieval task for one reported figure - only when the filings contain it (one task per figure)."""
        key = (company, year, tuple(concepts), tuple(entities or []))
        cache = plan.fetched
        if key in cache:
            return cache[key]
        status, filings = self.coverage.check(company, concepts, year) if concepts else ("unknown", [])
        plan.availability.append({"company": company, "metric": label, "year": year, "status": status,
                                  "filings": filings})
        if status in ("missing", "out_of_scope"):
            if status == "out_of_scope":
                plan.gaps.append(f"{COMPANY_NAMES[company]} {label} for fiscal {year} is outside the dataset scope "
                                 f"({self.coverage.scope_text()}; FY{year} appears only as a prior-year comparison "
                                 f"column, which is not included).")
            else:
                plan.gaps.append(f"{COMPANY_NAMES[company]} {label} for fiscal {year} is not in the filings "
                                 f"(years in scope: {self._years_with(company, concepts)}).")
            cache[key] = None
            return None
        cache[key] = self._add(plan, "retrieval", "fetch_fact", f"Retrieve {company} {label} FY{year}",
                               {"company": company, "year": year, "metric": label, "concepts": concepts,
                                "entities": entities or [], "expected_filings": filings,
                                "availability": status})
        return cache[key]

    def _years_with(self, company: str, concepts: list[str]) -> str:
        years = set()
        for concept in concepts:
            years |= set(self.coverage.concept_years.get((company, concept), {}).keys())
        scope = self.coverage.in_scope(company)
        years = (years & scope) if years else scope
        return ", ".join(f"FY{y}" for y in sorted(years)) or "none"

    # ---------- intents ----------

    def _plan_values(self, plan: TaskPlan, rplan: QueryPlan) -> tuple[list[str], list[str]]:
        """Reported figure(s); compare when several companies or an explicit comparison."""
        concepts, label = plan.metric["concepts"], plan.metric["label"]
        fetched: dict[tuple[str, int], str] = {}
        for company in plan.companies:
            for year in plan.years:
                tid = self._fetch(plan, company, year, concepts, label, plan.metric["entities"])
                if tid:
                    fetched[(company, year)] = tid
        numeric = list(fetched.values())
        if plan.intent == "comparison":
            for year in plan.years:
                inputs = [fetched[(c, year)] for c in plan.companies if (c, year) in fetched]
                if len(inputs) >= 2:
                    numeric.append(self._add(plan, "comparison", "compare",
                                             f"Compare {label} FY{year} across {', '.join(plan.companies)}",
                                             {"basis": "value", "metric": label, "year": year,
                                              "operation": "ratio" if rplan.operation == "ratio" else "compare",
                                              "inputs": inputs}, inputs))
                elif len(plan.companies) > 1:
                    plan.gaps.append(f"Comparison of {label} FY{year} needs at least two companies with data.")
        return numeric, []

    def _plan_change(self, plan: TaskPlan, rplan: QueryPlan) -> tuple[list[str], list[str]]:
        """Change over years per company; compare the changes when several companies."""
        concepts, label = plan.metric["concepts"], plan.metric["label"]
        operations = {"change": ["difference", "percentage_change"]}.get(rplan.operation, [rplan.operation])
        numeric, growth_by_company = [], {}

        for company in plan.companies:
            inputs = [self._fetch(plan, company, year, concepts, label) for year in plan.years]
            numeric += [t for t in inputs if t]
            if not all(inputs):
                plan.gaps.append(f"{COMPANY_NAMES[company]} {label} change "
                                 f"FY{plan.years[0]}->FY{plan.years[-1]} cannot be calculated (a required year is not available).")
                continue
            for operation in operations:
                tid = self._add(plan, "financial", "calculate",
                                f"Calculate {company} {label} {operation.replace('_', ' ')} "
                                f"FY{plan.years[0]}->FY{plan.years[-1]}",
                                {"operation": operation, "company": company, "metric": label,
                                 "years": plan.years, "inputs": inputs}, inputs)
                numeric.append(tid)
                if operation in ("percentage_change", "cagr") or operation == operations[-1]:
                    growth_by_company[company] = tid

        if plan.intent == "comparison_of_change":
            inputs = list(growth_by_company.values())
            if len(inputs) >= 2:
                numeric.append(self._add(plan, "comparison", "compare",
                                         f"Compare {label} growth FY{plan.years[0]}->FY{plan.years[-1]} "
                                         f"across {', '.join(growth_by_company)}",
                                         {"basis": "growth", "metric": label, "years": plan.years,
                                          "operation": "compare", "inputs": inputs}, inputs))
            else:
                plan.gaps.append("Growth comparison needs growth for at least two companies.")
        return numeric, []

    def _plan_derived(self, plan: TaskPlan, rplan: QueryPlan) -> tuple[list[str], list[str]]:
        """Derived metric (margin, ratio ...) per company and year, then change / comparison."""
        name = rplan.derived
        label = DERIVED_LABELS.get(name, name.replace("_", " "))
        if name not in DERIVED_METRICS:                       # share_of_revenue (segment / product)
            components = [("part", concept_family(rplan.metric_keys)), ("whole", nr.REVENUE)]
            operation, kind = "share_of_total", "percent"
        else:
            _pattern, operation, components, kind = DERIVED_METRICS[name]

        numeric, results = [], {}
        for company in plan.companies:
            for year in plan.years:
                reported = self._reported_derived(plan, name, company, year, label)
                if reported:
                    numeric.append(reported)
                    results[(company, year)] = reported
                    continue
                inputs, ok = [], True
                for role, concepts in components:
                    if concepts == "gross_profit":
                        tid = self._gross_profit(plan, company, year)
                    else:
                        tid = self._fetch(plan, company, year, concept_family(concepts),
                                          _concept_label(concepts), plan.metric["entities"])
                    ok = ok and bool(tid)
                    if tid:
                        inputs.append(tid)
                numeric += inputs
                if not ok:
                    plan.gaps.append(f"{COMPANY_NAMES[company]} {label} FY{year} cannot be calculated (missing input).")
                    continue
                tid = self._add(plan, "financial", "calculate", f"Calculate {company} {label} FY{year}",
                                {"operation": operation, "derived": name, "company": company, "year": year,
                                 "result_kind": kind, "inputs": inputs}, inputs)
                numeric.append(tid)
                results[(company, year)] = tid

        # change of the derived metric over years (per company)
        if rplan.operation in CHANGE_OPERATIONS and len(plan.years) >= 2:
            change_op = "percentage_point_change" if kind == "percent" else "difference"
            for company in plan.companies:
                pair = [results.get((company, y)) for y in (plan.years[0], plan.years[-1])]
                if all(pair):
                    numeric.append(self._add(plan, "financial", "calculate",
                                             f"Calculate {company} {label} {change_op.replace('_', ' ')} "
                                             f"FY{plan.years[0]}->FY{plan.years[-1]}",
                                             {"operation": change_op, "derived": name, "company": company,
                                              "years": [plan.years[0], plan.years[-1]], "inputs": pair}, pair))
        # comparison across companies (latest planned year)
        if len(plan.companies) > 1:
            year = plan.years[-1]
            inputs = [results[(c, year)] for c in plan.companies if (c, year) in results]
            if len(inputs) >= 2:
                numeric.append(self._add(plan, "comparison", "compare",
                                         f"Compare {label} FY{year} across {', '.join(plan.companies)}",
                                         {"basis": name, "metric": label, "year": year, "operation": "compare",
                                          "inputs": inputs}, inputs))
        return numeric, []

    def _reported_derived(self, plan: TaskPlan, name: str, company: str, year: int, label: str) -> str | None:
        """The company's own reported line for a derived metric (REPORTED_DERIVED), from that year's filing."""
        key = REPORTED_DERIVED.get(name)
        if not key:
            return None
        fact = self.reasoner.fetch_fact(company, [key], year)
        if not fact or not (fact.get("filing_year") == year or self.coverage.include_comparative):
            return None
        plan.notes.append(f"{COMPANY_NAMES[company]} reports its own {label} for FY{year} "
                          f"({fact.get('label')}); that figure is used instead of the generic calculation.")
        return self._fetch(plan, company, year, [key], label)

    def _gross_profit(self, plan: TaskPlan, company: str, year: int) -> str | None:
        """Reported gross profit, or revenue - cost of sales for filers without that line (Amazon)."""
        status, _ = self.coverage.check(company, nr.GROSS_PROFIT, year)
        if status == "available":
            return self._fetch(plan, company, year, nr.GROSS_PROFIT, "gross profit")
        revenue = self._fetch(plan, company, year, concept_family(nr.REVENUE), "revenue", plan.metric["entities"])
        cost = self._fetch(plan, company, year, concept_family(nr.COST_OF_SALES), "cost of sales", plan.metric["entities"])
        if not (revenue and cost):
            return None
        return self._add(plan, "financial", "calculate", f"Calculate {company} gross profit FY{year} (revenue - cost of sales)",
                         {"operation": "gross_profit", "company": company, "year": year, "inputs": [revenue, cost]},
                         [revenue, cost])

    def _plan_qualitative(self, plan: TaskPlan, rplan: QueryPlan) -> tuple[list[str], list[str]]:
        evidence = []
        for company in plan.companies:
            evidence.append(self._add(plan, "retrieval", "retrieve_passages",
                                      f"Retrieve {company} passages for the question",
                                      {"query": plan.question, "company": company, "years": plan.years,
                                       "purpose": "qualitative answer", "top_k": 8}))
        return [], evidence

    def _plan_relationship(self, plan: TaskPlan, rplan: QueryPlan) -> tuple[list[str], list[str]]:
        evidence = []
        for company in plan.companies:
            graph_task = self._add(plan, "retrieval", "graph_relations",
                                   f"Query Neo4j for {company} {plan.relation}",
                                   {"company": company, "relation": plan.relation, "years": plan.years})
            evidence.append(graph_task)
            evidence.append(self._add(plan, "retrieval", "retrieve_passages",
                                      f"Retrieve filing text supporting {company} {plan.relation}",
                                      {"query": plan.question, "company": company, "years": plan.years,
                                       "purpose": f"evidence for {plan.relation}", "top_k": 6}))
        return [], evidence

    def _explanation_tasks(self, plan: TaskPlan) -> list[str]:
        label = plan.metric.get("label") or "results"
        year = plan.years[-1] if plan.years else None
        return [self._add(plan, "retrieval", "retrieve_passages",
                          f"Retrieve {company} explanation of {label} (MD&A)",
                          {"query": f"{COMPANY_NAMES[company]} {label} change drivers fiscal {year}",
                           "company": company, "years": plan.years, "section_hint": "MD&A",
                           "purpose": "explanation", "top_k": 5})
                for company in plan.companies]

    # ---------- verification + answer ----------

    def _finish(self, plan: TaskPlan, numeric: list[str], evidence: list[str]) -> None:
        if plan.intent != "unanswerable":
            has_main_work = bool(numeric) if plan.intent not in ("qualitative", "relationship") else bool(evidence)
            if not has_main_work:
                plan.status = "unanswerable"
            elif plan.gaps:
                plan.status = "partial"

        facts = [t.id for t in plan.tasks if t.agent == "retrieval" and t.action == "fetch_fact"]
        calculations = [t.id for t in plan.tasks if t.agent in ("financial", "comparison")]
        evidence = [t.id for t in plan.tasks if t.agent == "retrieval" and t.action != "fetch_fact"]

        # 1. Evidence gate BEFORE the answer: only items that pass reach the answer generator.
        gate = None
        if facts or calculations or evidence:
            checks = []
            if facts:
                checks.append({"check": "fact_matches_filing_cell", "tasks": facts,
                               "how": "value equals the table cell it was read from (numerical_reasoning checks)"})
            if calculations:
                checks.append({"check": "calculation_recomputed", "tasks": calculations,
                               "how": "recompute with calculation_engine from the verified input facts only"})
            if evidence:
                checks.append({"check": "passage_has_source", "tasks": evidence,
                               "how": "every passage / graph relation carries a chunk id from the corpus"})
            gate = self._add(plan, "verification", "verify_evidence",
                             "Check fetched figures against their filing cells"
                             + (", recompute calculations" if calculations else "")
                             + (", confirm passage sources" if evidence else ""),
                             {"checks": checks,
                              "on_fail": "drop the failed item, record it as a gap, re-plan dependent tasks as gaps"},
                             facts + calculations + evidence)

        # 2. Answer from verified evidence only.
        answer = self._add(plan, "answer", "generate_answer",
                           "Write the cited answer from verified evidence" + (" and state what is missing" if plan.gaps else ""),
                           {"intent": plan.intent, "status": plan.status, "gaps": plan.gaps,
                            "needs_explanation": plan.needs_explanation, "notes": plan.notes,
                            "use_only": "items that passed verify_evidence"},
                           [gate] if gate else [])

        # 3. Answer gate AFTER generation: numbers and citations in the written text.
        answer_checks = [
            {"check": "numbers_verified", "how": "numeric_verifier: every number in the answer matches a filing "
                                                 "cell or a recomputed calculation (VERIFIED)"},
            {"check": "citations_resolve", "how": "every [F#]/[C#]/[E#] id in the answer exists in the evidence pack"},
            {"check": "numbers_cited", "how": "every number is followed by the citation of the fact/calculation it uses"},
        ]
        if not (facts or calculations):
            answer_checks.append({"check": "no_figures_stated",
                                  "how": "an answer without verified figures must not state any number"})
        final = self._add(plan, "verification", "verify_answer",
                          "Check the written answer: numbers match verified evidence and citation ids resolve",
                          {"checks": answer_checks, "on_fail": plan.policy}, [answer])
        plan.final_task = final
        self._renumber(plan)

    @staticmethod
    def _renumber(plan: TaskPlan) -> None:
        """Sequential ids in execution order (T1 runs first), dependencies and parameters updated."""
        order = [tid for level in plan.execution_levels() for tid in level]
        mapping = {old: f"T{i}" for i, old in enumerate(order, start=1)}

        def remap(value):
            if isinstance(value, str):
                return mapping.get(value, value)
            if isinstance(value, list):
                return [remap(v) for v in value]
            if isinstance(value, dict):
                return {k: remap(v) for k, v in value.items()}
            return value

        for task in plan.tasks:
            task.id = mapping[task.id]
            task.depends_on = [mapping[d] for d in task.depends_on]
            task.params = {k: (remap(v) if k in ("inputs", "checks") else v) for k, v in task.params.items()}
        plan.tasks.sort(key=lambda t: int(t.id[1:]))
        plan.final_task = mapping.get(plan.final_task, plan.final_task)
        plan.fetched = {k: mapping.get(v, v) for k, v in plan.fetched.items()}


def _concept_label(concepts) -> str:
    names = {id(nr.REVENUE): "revenue", id(nr.COST_OF_SALES): "cost of sales", id(nr.GROSS_PROFIT): "gross profit",
             id(nr.OPERATING_INCOME): "operating income", id(nr.NET_INCOME): "net income", id(nr.RND): "R&D",
             id(nr.INCOME_TAX): "income tax", id(nr.PRETAX_INCOME): "pretax income", id(nr.EQUITY): "equity",
             id(nr.ASSETS): "total assets", id(nr.CURRENT_ASSETS): "current assets",
             id(nr.CURRENT_LIABILITIES): "current liabilities", id(nr.LONG_TERM_DEBT): "long-term debt",
             id(nr.OPERATING_CASH_FLOW): "operating cash flow", id(nr.CAPEX): "capital expenditure"}
    return names.get(id(concepts), concepts[0].split(":")[-1] if concepts else "?")


# ============================================================
# SELF-TEST / CLI
# ============================================================

def run_tests(planner: QueryPlanner) -> int:
    """The 100-question suite lives in tests/test_query_planner.py (one source of truth)."""
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    from test_query_planner import run_cases
    return run_cases(planner)


def main():
    parser = argparse.ArgumentParser(description="FinSage query planner (plans only; no retrieval or calculation)")
    parser.add_argument("--question")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    planner = QueryPlanner.load()
    try:
        if args.test or not args.question:
            raise SystemExit(1 if run_tests(planner) else 0)
        plan = planner.plan(args.question)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False) if args.json else plan.describe())
    finally:
        planner.close()


if __name__ == "__main__":
    main()
