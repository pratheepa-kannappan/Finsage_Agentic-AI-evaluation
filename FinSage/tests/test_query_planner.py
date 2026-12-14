"""
FinSage - Query Planner test suite (100 questions in different formats)

Formats covered: full questions, fragments, tickers (AAPL / MSFT / AMZN),
short fiscal years (FY25, FY'24), lowercase, uppercase, commands ("Give me",
"Calculate"), yes/no questions, "vs" comparisons, three-company rankings,
explanations, qualitative and graph-relation questions, companies outside the
corpus, years outside the filings and prior-year (out-of-scope) years.

Every plan is also checked STRUCTURALLY:
    - the task graph is valid (no unknown dependency, no cycle)
    - task ids are sequential in execution order (T1 first; deps point backwards)
    - the answer depends on verify_evidence when there is evidence work
    - the last task is verify_answer and is the plan's final_task
    - required agents for the intent are present
    - no fetch_fact task asks for a year outside the dataset scope

Run from the FinSage root (Neo4j running):
    python tests/test_query_planner.py            # table of results
    python -m unittest tests.test_query_planner   # as unit tests
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "agents"))

# (id, format, question, expected intent, expected status)
CASES = [
    # ---------------- lookup: one reported figure ----------------
    ("L01", "full question", "What was Apple's revenue in fiscal 2025?", "lookup", "ready"),
    ("L02", "fragment", "Apple revenue FY2025", "lookup", "ready"),
    ("L03", "ticker + short year", "AAPL net income FY25", "lookup", "ready"),
    ("L04", "lowercase, no punctuation", "how much net income did microsoft make in fiscal year 2024", "lookup", "ready"),
    ("L05", "command", "Tell me Amazon's total net sales for 2025.", "lookup", "ready"),
    ("L06", "polite command", "Give me Microsoft's operating income for FY2025, please.", "lookup", "ready"),
    ("L07", "balance sheet", "What were Amazon's total assets at the end of 2025?", "lookup", "ready"),
    ("L08", "ticker question", "MSFT total revenue fiscal 2024?", "lookup", "ready"),
    ("L09", "expense wording", "What did Apple spend on research and development in 2024?", "lookup", "ready"),
    ("L10", "per-share metric", "What is Apple's diluted earnings per share for fiscal 2025?", "lookup", "ready"),
    ("L11", "fragment, cash flow", "Amazon operating cash flow 2025", "lookup", "ready"),
    ("L12", "no year (assumed latest)", "What was Microsoft's net income?", "lookup", "ready"),
    ("L13", "imperative", "Report Apple's cost of sales in fiscal 2025.", "lookup", "ready"),
    ("L14", "ticker + FY'24", "What was AMZN's net income in FY'24?", "lookup", "ready"),
    ("L15", "indirect question", "Could you tell me Microsoft's research and development expense in fiscal 2025?", "lookup", "ready"),
    ("L16", "comma fragment", "Apple's total assets, fiscal 2024", "lookup", "ready"),
    ("L17", "contraction", "What's Amazon's operating income for 2024?", "lookup", "ready"),
    ("L18", "uppercase", "NET INCOME OF APPLE IN 2025", "lookup", "ready"),
    ("L19", "cash balance", "How much cash and cash equivalents did Microsoft have in fiscal 2025?", "lookup", "ready"),
    ("L20", "relative year (assumed)", "What was Amazon's revenue last year?", "lookup", "ready"),

    # ---------------- change: one company over years ----------------
    ("C01", "full question", "How did Apple's net income change from 2024 to 2025?", "change", "ready"),
    ("C02", "growth wording", "What was Microsoft's revenue growth from fiscal 2024 to fiscal 2025?", "change", "ready"),
    ("C03", "by how much", "By how much did Amazon's operating income increase between 2024 and 2025?", "change", "ready"),
    ("C04", "fragment, FY24 to FY25", "Apple revenue growth FY24 to FY25", "change", "ready"),
    ("C05", "percentage change", "What was the percentage change in Microsoft's net income from 2024 to 2025?", "change", "ready"),
    ("C06", "yes/no, one year (YoY assumed)", "Did Amazon's net sales grow in 2025?", "change", "ready"),
    ("C07", "year-over-year", "Year-over-year change in Apple's operating income for fiscal 2025", "change", "ready"),
    ("C08", "FY prefixed years", "How much did Microsoft's operating income rise from FY2024 to FY2025?", "change", "ready"),
    ("C09", "lowercase yoy", "amazon revenue yoy growth 2025", "change", "ready"),
    ("C10", "command", "Show the change in Apple's research and development spending between 2024 and 2025.", "change", "ready"),
    ("C11", "how much more", "How much more net income did Amazon earn in 2025 than in 2024?", "change", "ready"),
    ("C12", "growth rate, one year", "What was Apple's revenue growth rate in fiscal 2025?", "change", "ready"),

    # ---------------- comparison: several companies, one figure ----------------
    ("P01", "compare", "Compare Apple and Microsoft net income in 2025.", "comparison", "ready"),
    ("P02", "which had higher", "Which had higher operating income in 2025, Apple or Microsoft?", "comparison", "ready"),
    ("P03", "vs fragment", "Apple vs Amazon total assets FY2025", "comparison", "ready"),
    ("P04", "who ... more", "Who reported more revenue in fiscal 2024: Microsoft or Amazon?", "comparison", "ready"),
    ("P05", "no company named (all three)", "Which company had the highest net income in 2025?", "comparison", "ready"),
    ("P06", "compare expenses", "Compare the research and development expenses of Apple and Microsoft in fiscal 2024.", "comparison", "ready"),
    ("P07", "rank three", "Rank Apple, Microsoft and Amazon by operating income for 2025.", "comparison", "ready"),
    ("P08", "yes/no comparison", "Is Microsoft's net income higher than Apple's in fiscal 2025?", "comparison", "ready"),
    ("P09", "tickers vs", "AAPL vs MSFT diluted EPS FY25", "comparison", "ready"),
    ("P10", "possessive pair", "Compare Amazon's and Microsoft's operating cash flow in 2025", "comparison", "ready"),
    ("P11", "which of the three", "Which of the three companies had the largest total assets in 2025?", "comparison", "ready"),
    ("P12", "how many times", "How many times larger was Amazon's revenue than Microsoft's in 2025?", "comparison", "ready"),
    ("P13", "all three companies", "Compare net income across all three companies for fiscal 2024.", "comparison", "ready"),
    ("P14", "whose ... lower", "Between Apple and Amazon, whose operating income was lower in 2024?", "comparison", "ready"),

    # ---------------- comparison of change: growth across companies ----------------
    ("G01", "user example (explain)", "Compare Apple's and Microsoft's revenue growth between fiscal 2024 and 2025 and explain which company grew faster", "comparison_of_change", "ready"),
    ("G02", "which grew faster", "Which grew faster from 2024 to 2025, Apple's revenue or Microsoft's revenue?", "comparison_of_change", "ready"),
    ("G03", "compare growth", "Compare the revenue growth of Amazon and Microsoft between fiscal 2024 and 2025.", "comparison_of_change", "ready"),
    ("G04", "vs fragment, FY24-FY25", "Apple vs Amazon net income growth FY24-FY25", "comparison_of_change", "ready"),
    ("G05", "change wording", "How did the operating income of Apple and Microsoft change from 2024 to 2025?", "comparison_of_change", "ready"),
    ("G06", "three companies, YoY", "Compare year-over-year net income growth for all three companies in 2025.", "comparison_of_change", "ready"),
    ("G07", "whose increased more", "Whose revenue increased more between 2024 and 2025, Apple or Amazon?", "comparison_of_change", "ready"),
    ("G08", "percentage change pair", "Compare Microsoft's and Amazon's percentage change in operating income from 2024 to 2025.", "comparison_of_change", "ready"),
    ("G09", "explain why", "Explain why Microsoft's revenue grew faster than Apple's from 2024 to 2025.", "comparison_of_change", "ready"),
    ("G10", "list fragment", "Revenue growth Apple, Microsoft, Amazon 2024 to 2025", "comparison_of_change", "ready"),

    # ---------------- derived metrics ----------------
    ("D01", "operating margin", "What was Amazon's operating margin in 2025?", "derived_metric", "ready"),
    ("D02", "fragment, gross margin %", "Apple gross margin percentage FY2025", "derived_metric", "ready"),
    ("D03", "net profit margin", "What is Microsoft's net profit margin for fiscal 2025?", "derived_metric", "ready"),
    ("D04", "command, ROE", "Calculate Apple's return on equity for 2025.", "derived_metric", "ready"),
    ("D05", "free cash flow", "What was Amazon's free cash flow in 2025?", "derived_metric", "ready"),
    ("D06", "fragment, current ratio", "Microsoft current ratio fiscal 2025", "derived_metric", "ready"),
    ("D07", "margin change (pp)", "How did Amazon's gross margin percentage change from 2024 to 2025?", "derived_metric", "ready"),
    ("D08", "compare margins", "Compare the operating margin of Apple and Microsoft in fiscal 2025.", "derived_metric", "ready"),
    ("D09", "tax rate", "What was Apple's effective tax rate in 2025?", "derived_metric", "ready"),
    ("D10", "highest margin, all three", "Which company had the highest net margin in 2025?", "derived_metric", "ready"),
    ("D11", "fragment, debt-to-equity", "Microsoft debt-to-equity ratio 2025", "derived_metric", "ready"),
    ("D12", "ROA", "What was Amazon's return on assets in fiscal 2024?", "derived_metric", "ready"),
    ("D13", "R&D intensity", "R&D as a percentage of revenue for Microsoft in 2025", "derived_metric", "ready"),
    ("D14", "margin change wording", "How did Apple's operating margin change between fiscal 2024 and 2025?", "derived_metric", "ready"),

    # ---------------- qualitative ----------------
    ("Q01", "risk question", "What cybersecurity risks does Microsoft describe?", "qualitative", "ready"),
    ("Q02", "competition (graph relation)", "How does Amazon describe its competition?", "relationship", "ready"),
    ("Q03", "mention", "What supply chain risks does Apple mention in its 10-K?", "qualitative", "ready"),
    ("Q04", "command, summarize", "Summarize Microsoft's risks related to artificial intelligence.", "qualitative", "ready"),
    ("Q05", "regulation", "What does Amazon say about regulatory risks?", "qualitative", "ready"),
    ("Q06", "describe", "Describe Apple's human capital disclosures.", "qualitative", "ready"),
    ("Q07", "lowercase", "what are the main risk factors for amazon", "qualitative", "ready"),
    ("Q08", "governance", "How does Microsoft describe its approach to cybersecurity governance?", "qualitative", "ready"),

    # ---------------- graph relations ----------------
    ("R01", "acquisitions", "Which companies did Microsoft acquire?", "relationship", "ready"),
    ("R02", "acquisitions noun", "What acquisitions has Amazon made?", "relationship", "ready"),
    ("R03", "competitors", "Who are Microsoft's competitors?", "relationship", "ready"),
    ("R04", "subsidiaries", "Which subsidiaries does Apple own?", "relationship", "ready"),
    ("R05", "yes/no, competitor outside corpus", "Does Microsoft compete with Google?", "relationship", "ready"),
    ("R06", "segments", "List Amazon's business segments.", "relationship", "ready"),
    ("R07", "identify competitors", "Which companies does Amazon identify as competitors?", "relationship", "ready"),
    ("R08", "bought", "What companies has Microsoft bought?", "relationship", "ready"),

    # ---------------- unanswerable ----------------
    ("U01", "company outside corpus", "What was Tesla's revenue in 2025?", "unanswerable", "unanswerable"),
    ("U02", "company outside corpus, verb", "How much did Nvidia earn in fiscal 2025?", "unanswerable", "unanswerable"),
    ("U03", "two companies outside corpus", "Compare Meta and Alphabet net income in 2025", "unanswerable", "unanswerable"),
    ("U04", "year not in filings (old)", "What was Apple's revenue in fiscal 2015?", "lookup", "unanswerable"),
    ("U05", "year not in filings (future)", "Microsoft net income FY2030", "lookup", "unanswerable"),
    ("U06", "no company named", "What was the revenue in 2025?", "unanswerable", "unanswerable"),
    ("U07", "outside corpus, growth", "Netflix revenue growth 2024 to 2025", "unanswerable", "unanswerable"),
    ("U08", "year not in filings", "What was Amazon's operating income in 2010?", "lookup", "unanswerable"),

    # ---------------- partial / out of scope ----------------
    ("S01", "prior-year columns (2023-2024)", "Compare Apple's and Microsoft's revenue growth between 2023 and 2024 and explain the difference.", "comparison_of_change", "partial"),
    ("S02", "prior-year only", "What was Apple's net income in fiscal 2023?", "lookup", "unanswerable"),
    ("S03", "one year out of scope", "How did Microsoft's revenue change from 2023 to 2025?", "change", "partial"),
    ("S04", "one company outside corpus", "Compare Apple and Tesla net income in 2025", "comparison", "partial"),
    ("S05", "YoY needs FY2023", "What was Amazon's revenue growth in 2024?", "change", "partial"),
    ("S06", "one company outside corpus", "Compare Microsoft and Nvidia operating income in fiscal 2025", "comparison", "partial"),
]

REQUIRED_AGENTS = {
    "lookup": {"retrieval", "verification", "answer"},
    "change": {"retrieval", "financial", "verification", "answer"},
    "comparison": {"retrieval", "comparison", "verification", "answer"},
    "comparison_of_change": {"retrieval", "financial", "comparison", "verification", "answer"},
    "derived_metric": {"retrieval", "financial", "verification", "answer"},
    "qualitative": {"retrieval", "verification", "answer"},
    "relationship": {"retrieval", "verification", "answer"},
}


def check_plan(plan, intent: str, status: str, scope: dict[str, set[int]] | None = None) -> list[str]:
    """Problems with a plan (empty list = pass). scope: company -> fiscal years in the dataset scope."""

    problems = []
    if plan.intent != intent:
        problems.append(f"intent {plan.intent} != {intent}")
    if plan.status != status:
        problems.append(f"status {plan.status} != {status}")
    problems += plan.validate()

    ids = [t.id for t in plan.tasks]
    if ids != [f"T{i}" for i in range(1, len(ids) + 1)]:
        problems.append(f"ids not sequential: {ids}")
    for task in plan.tasks:
        if any(int(d[1:]) >= int(task.id[1:]) for d in task.depends_on):
            problems.append(f"{task.id} depends on a later task {task.depends_on}")

    last = plan.tasks[-1]
    if last.action != "verify_answer" or plan.final_task != last.id:
        problems.append("plan must end with verify_answer as final_task")
    answer = next((t for t in plan.tasks if t.action == "generate_answer"), None)
    gate = next((t for t in plan.tasks if t.action == "verify_evidence"), None)
    if answer is None:
        problems.append("no generate_answer task")
    elif gate and gate.id not in answer.depends_on:
        problems.append("answer does not wait for verify_evidence")

    if status == "ready":       # partial plans cannot contain steps whose inputs are missing
        required = set(REQUIRED_AGENTS.get(plan.intent, set()))
        from query_planner import REPORTED_DERIVED
        if plan.intent == "derived_metric" and any(
                t.action == "fetch_fact" and set(t.params.get("concepts") or []) & set(REPORTED_DERIVED.values())
                for t in plan.tasks):
            required.discard("financial")      # the company REPORTS this metric itself (e.g. Amazon free cash flow)
        missing = required - {t.agent for t in plan.tasks}
        if missing:
            problems.append(f"missing agents {sorted(missing)}")

    for task in plan.tasks:
        if task.action == "fetch_fact" and scope and task.params["year"] not in scope.get(task.params["company"], set()):
            problems.append(f"{task.id} fetches out-of-scope FY{task.params['year']}")
    return problems


def scope_of(planner) -> dict[str, set[int]]:
    return {company: planner.coverage.in_scope(company) for company in ("apple", "microsoft", "amazon")}


def run_cases(planner, verbose: bool = True) -> int:
    failures = 0
    scope = scope_of(planner)
    by_group: dict[str, list[int]] = {}
    for case_id, fmt, question, intent, status in CASES:
        plan = planner.plan(question)
        problems = check_plan(plan, intent, status, scope)
        failures += bool(problems)
        group = by_group.setdefault(case_id[0], [0, 0])
        group[0] += not problems
        group[1] += 1
        if verbose:
            mark = "PASS" if not problems else "FAIL"
            print(f"[{mark}] {case_id} ({fmt}) {question}")
            print(f"        -> {plan.intent}/{plan.status}, {len(plan.tasks)} tasks"
                  + (f"; gaps: {len(plan.gaps)}" if plan.gaps else "")
                  + (f"\n        PROBLEMS: {problems}" if problems else ""))
    names = {"L": "lookup", "C": "change", "P": "comparison", "G": "comparison of change", "D": "derived metric",
             "Q": "qualitative", "R": "relationship", "U": "unanswerable", "S": "partial / out of scope"}
    print("\nBy group:")
    for key, (ok, n) in by_group.items():
        print(f"  {names[key]:<24} {ok}/{n}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} planner tests passed")
    return failures


class QueryPlannerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from query_planner import QueryPlanner
        cls.planner = QueryPlanner.load()

    @classmethod
    def tearDownClass(cls):
        cls.planner.close()

    def test_cases(self):
        for case_id, _fmt, question, intent, status in CASES:
            with self.subTest(case=case_id, question=question):
                plan = self.planner.plan(question)
                self.assertEqual(check_plan(plan, intent, status, scope_of(self.planner)), [])


if __name__ == "__main__":
    from query_planner import QueryPlanner

    assert len(CASES) == 100, len(CASES)
    planner = QueryPlanner.load()
    try:
        raise SystemExit(1 if run_cases(planner) else 0)
    finally:
        planner.close()
