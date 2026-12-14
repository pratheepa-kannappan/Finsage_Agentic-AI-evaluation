"""
FinSage - Retrieval Benchmark Builder

Purpose
-------
Write the evaluation benchmark (45 questions) with AUDITABLE gold
answers. Numeric gold values are never typed by hand: each one is looked
up in the extracted facts (data/tables/<company>/<year>/facts.jsonl) by
company, filing, statement, row label and period, and the source table
cell is recorded. The build fails if a lookup finds nothing or finds two
different values.

    data/evaluation/benchmark.json

Splits
------
    tuning      20 questions  - used while developing the retrievers
                               (the 14 original tuning questions + 6 new)
    heldout     25 questions  - never used to tune retrieval
        heldout_v1   15  the first held-out set (run once blind; two general
                         bug fixes - acronym grounding, deterministic metric
                         order - were made after seeing it)
        heldout_v2   10  new for this benchmark, run blind: the cleanest estimate

Categories
----------
    single_numeric     one company, one figure
    table_specific     a specific table line (segment, product, cash-flow line)
    cross_company      two companies, both figures required
    year_comparison    one company, two years, both figures required
    qualitative        risk-factor / narrative questions
    graph_entity       acquisitions, subsidiaries, competitors

Gold formats
------------
    numeric requirements  [{"company", "period_year", "answers": [raw figure], "source": {...}}]
                          ALL requirements must be retrieved (comparisons need both sides)
    text requirement      {"company", "items": [...] | null, "keywords": [...]}  (any keyword)

Run from the FinSage root:

    python src/evaluation/build_benchmark.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = PROJECT_ROOT / "data" / "tables"
OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "benchmark.json"


# ============================================================
# FACT LOOKUP SPECS
# ============================================================

def fact(company: str, filing: int, statement: str | None, label: str, period: int, parent: str | None = None) -> dict:
    """
    A gold figure: row whose label matches `label` (regex, lowercase),
    optionally under `parent`, in `statement`, for `period`.
    """

    return {"company": company, "filing": filing, "statement": statement,
            "label": label, "parent": parent, "period": period}


F = fact  # short alias for the question table below


# ============================================================
# QUESTIONS
# ============================================================
# (id, split, category, question, gold)
# gold: list of fact specs (all required) or a text spec dict.

QUESTIONS = [

    # ---------------- tuning: original 14 ----------------
    ("T01", "tuning", "single_numeric", "What was Apple's net income in fiscal 2025?",
     [F("apple", 2025, "income_statement", r"^net income$", 2025)]),
    ("T02", "tuning", "single_numeric", "What was Microsoft's total revenue in fiscal year 2025?",
     [F("microsoft", 2025, "income_statement", r"^total revenue$", 2025)]),
    ("T03", "tuning", "table_specific", "How much did Amazon spend on property and equipment in 2024?",
     [F("amazon", 2024, "cash_flow", r"^purchases of property and equipment$", 2024)]),
    ("T04", "tuning", "single_numeric", "What were Apple's total net sales in 2025?",
     [F("apple", 2025, "income_statement", r"^total net sales$", 2025)]),
    ("T05", "tuning", "single_numeric", "What was Apple's diluted earnings per share for fiscal 2025?",
     [F("apple", 2025, "income_statement", r"^diluted$", 2025, parent=r"^earnings per share")]),
    ("T06", "tuning", "single_numeric", "What was Microsoft's net income for fiscal year 2025?",
     [F("microsoft", 2025, "income_statement", r"^net income$", 2025)]),
    ("T07", "tuning", "single_numeric", "What were Microsoft's total assets at the end of fiscal 2025?",
     [F("microsoft", 2025, "balance_sheet", r"^total assets$", 2025)]),
    ("T08", "tuning", "single_numeric", "What was Amazon's operating income in 2025?",
     [F("amazon", 2025, "income_statement", r"^operating income", 2025)]),
    ("T09", "tuning", "single_numeric", "What were Amazon's total net sales in 2025?",
     [F("amazon", 2025, "income_statement", r"^total net sales$", 2025)]),
    ("T10", "tuning", "single_numeric", "How much did Apple spend on research and development in 2024?",
     [F("apple", 2024, "income_statement", r"^research and development$", 2024)]),
    ("T11", "tuning", "single_numeric", "What was Microsoft's revenue in fiscal 2024?",
     [F("microsoft", 2024, "income_statement", r"^total revenue$", 2024)]),
    ("T12", "tuning", "single_numeric", "What was Amazon's net income in 2024?",
     [F("amazon", 2024, "income_statement", r"^net income", 2024)]),
    ("T13", "tuning", "qualitative", "What cybersecurity risks does Microsoft describe?",
     {"company": "microsoft", "items": ["Item 1A", "Item 1C"], "keywords": ["cyber"]}),
    ("T14", "tuning", "qualitative", "How does Amazon describe its competition?",
     {"company": "amazon", "items": ["Item 1", "Item 1A"], "keywords": ["compet"]}),

    # ---------------- tuning: 6 new ----------------
    ("T15", "tuning", "cross_company", "Compare Apple and Microsoft net income in 2025.",
     [F("apple", 2025, "income_statement", r"^net income$", 2025),
      F("microsoft", 2025, "income_statement", r"^net income$", 2025)]),
    ("T16", "tuning", "cross_company", "Compare Amazon and Microsoft revenue in 2025.",
     [F("amazon", 2025, "income_statement", r"^total net sales$", 2025),
      F("microsoft", 2025, "income_statement", r"^total revenue$", 2025)]),
    ("T17", "tuning", "cross_company", "Which had higher operating income in 2025, Apple or Microsoft?",
     [F("apple", 2025, "income_statement", r"^operating income$", 2025),
      F("microsoft", 2025, "income_statement", r"^operating income$", 2025)]),
    ("T18", "tuning", "year_comparison", "How did Apple's net income change from 2024 to 2025?",
     [F("apple", 2025, "income_statement", r"^net income$", 2025),
      F("apple", 2025, "income_statement", r"^net income$", 2024)]),
    ("T19", "tuning", "year_comparison", "How did Microsoft's revenue change from 2024 to 2025?",
     [F("microsoft", 2025, "income_statement", r"^total revenue$", 2025),
      F("microsoft", 2025, "income_statement", r"^total revenue$", 2024)]),
    ("T20", "tuning", "graph_entity", "Which companies did Amazon acquire?",
     {"company": "amazon", "items": None, "keywords": ["1life healthcare", "mgm holdings"]}),

    # ---------------- heldout_v1: original 15 ----------------
    ("H01", "heldout_v1", "single_numeric", "What diluted EPS did Microsoft report for fiscal 2025?",
     [F("microsoft", 2025, "income_statement", r"^diluted$", 2025, parent=r"^earnings per share")]),
    ("H02", "heldout_v1", "single_numeric", "How large were Apple's total assets at the end of fiscal 2025?",
     [F("apple", 2025, "balance_sheet", r"^total assets$", 2025)]),
    ("H03", "heldout_v1", "single_numeric", "What was Amazon's operating cash flow in 2025?",
     [F("amazon", 2025, "cash_flow", r"^net cash provided by \(used in\) operating activities$", 2025)]),
    ("H04", "heldout_v1", "single_numeric", "What operating income did Microsoft earn in fiscal 2024?",
     [F("microsoft", 2024, "income_statement", r"^operating income$", 2024)]),
    ("H05", "heldout_v1", "table_specific", "How much revenue did Apple's services business generate in 2025?",
     # revenue row has no parent; "Cost of sales > Services" is excluded
     [F("apple", 2025, "income_statement", r"^services$", 2025, parent=r"^$")]),
    ("H06", "heldout_v1", "single_numeric", "How much cash and cash equivalents did Microsoft hold at June 30, 2025?",
     [F("microsoft", 2025, "balance_sheet", r"^cash and cash equivalents$", 2025)]),
    ("H07", "heldout_v1", "single_numeric", "What was Apple's gross margin in fiscal 2025?",
     [F("apple", 2025, "income_statement", r"^gross margin$", 2025)]),
    ("H08", "heldout_v1", "single_numeric", "What were Amazon's total assets at December 31, 2025?",
     [F("amazon", 2025, "balance_sheet", r"^total assets$", 2025)]),
    ("H09", "heldout_v1", "single_numeric", "What did Microsoft spend on R&D in fiscal 2025?",
     [F("microsoft", 2025, "income_statement", r"^research and development$", 2025)]),
    ("H10", "heldout_v1", "single_numeric", "What were Amazon's net sales in 2024?",
     [F("amazon", 2024, "income_statement", r"^total net sales$", 2024)]),
    ("H11", "heldout_v1", "single_numeric", "What was Apple's net income for fiscal 2024?",
     [F("apple", 2024, "income_statement", r"^net income$", 2024)]),
    ("H12", "heldout_v1", "table_specific", "How much did Amazon spend on technology and infrastructure in 2025?",
     [F("amazon", 2025, "income_statement", r"^technology and infrastructure$", 2025)]),
    ("H13", "heldout_v1", "graph_entity", "Which companies did Microsoft acquire?",
     {"company": "microsoft", "items": None, "keywords": ["activision blizzard", "nuance communications"]}),
    ("H14", "heldout_v1", "qualitative", "What supply chain risks does Apple describe?",
     {"company": "apple", "items": ["Item 1A"], "keywords": ["supply"]}),
    ("H15", "heldout_v1", "qualitative", "What does Microsoft say about risks from artificial intelligence?",
     {"company": "microsoft", "items": ["Item 1A"], "keywords": [" ai "]}),

    # ---------------- heldout_v2: 10 new, blind ----------------
    ("N01", "heldout_v2", "cross_company", "Compare Apple's and Amazon's total assets in 2025.",
     [F("apple", 2025, "balance_sheet", r"^total assets$", 2025),
      F("amazon", 2025, "balance_sheet", r"^total assets$", 2025)]),
    ("N02", "heldout_v2", "cross_company", "Which company reported higher diluted EPS in fiscal 2025, Apple or Microsoft?",
     [F("apple", 2025, "income_statement", r"^diluted$", 2025, parent=r"^earnings per share"),
      F("microsoft", 2025, "income_statement", r"^diluted$", 2025, parent=r"^earnings per share")]),
    ("N03", "heldout_v2", "cross_company", "Compare research and development spending of Apple and Microsoft in 2024.",
     [F("apple", 2024, "income_statement", r"^research and development$", 2024),
      F("microsoft", 2024, "income_statement", r"^research and development$", 2024)]),
    ("N04", "heldout_v2", "cross_company", "How did Amazon's and Microsoft's operating cash flow compare in 2025?",
     [F("amazon", 2025, "cash_flow", r"^net cash provided by \(used in\) operating activities$", 2025),
      F("microsoft", 2025, "cash_flow", r"^net cash from operations$", 2025)]),
    ("N05", "heldout_v2", "year_comparison", "How did Amazon's operating income change from 2024 to 2025?",
     [F("amazon", 2025, "income_statement", r"^operating income", 2025),
      F("amazon", 2025, "income_statement", r"^operating income", 2024)]),
    ("N06", "heldout_v2", "year_comparison", "How did Apple's total net sales change between fiscal 2024 and 2025?",
     [F("apple", 2025, "income_statement", r"^total net sales$", 2025),
      F("apple", 2025, "income_statement", r"^total net sales$", 2024)]),
    ("N07", "heldout_v2", "year_comparison", "How did Microsoft's net income change from fiscal 2024 to 2025?",
     [F("microsoft", 2025, "income_statement", r"^net income$", 2025),
      F("microsoft", 2025, "income_statement", r"^net income$", 2024)]),
    ("N08", "heldout_v2", "table_specific", "What was Amazon's AWS segment operating income in 2025?",
     [F("amazon", 2025, None, r"^operating income", 2025, parent=r"^aws$")]),
    ("N09", "heldout_v2", "qualitative", "What competition risks does Amazon describe?",
     {"company": "amazon", "items": ["Item 1A"], "keywords": ["compet"]}),
    ("N10", "heldout_v2", "graph_entity", "Which companies does Microsoft identify as competitors?",
     {"company": "microsoft", "items": None, "keywords": ["oracle", "salesforce", "google"]}),
]


# ============================================================
# BUILD
# ============================================================

_FACT_CACHE: dict[tuple[str, int], list[dict]] = {}


def load_facts(company: str, filing: int) -> list[dict]:
    key = (company, filing)
    if key not in _FACT_CACHE:
        path = TABLES_DIR / company / str(filing) / "facts.jsonl"
        _FACT_CACHE[key] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return _FACT_CACHE[key]


def resolve(spec: dict) -> dict:
    """
    Look up one gold figure; exactly one distinct value must match.
    """

    matches = [
        f for f in load_facts(spec["company"], spec["filing"])
        if (spec["statement"] is None or f["statement_type"] == spec["statement"])
        and re.search(spec["label"], (f["label"] or "").lower())
        and (spec["parent"] is None or re.search(spec["parent"], (f["parent"] or "").lower()))
        and f["period_year"] == spec["period"]
    ]

    values = sorted({m["raw"] for m in matches})

    if not values:
        raise ValueError(f"No fact for {spec}")
    if len(values) > 1:
        raise ValueError(f"Ambiguous fact for {spec}: {values}")

    first = matches[0]
    return {
        "company": spec["company"],
        "period_year": spec["period"],
        "answers": [values[0]],
        "source": {
            "filing": spec["filing"], "statement": first["statement_type"], "label": first["label"],
            "parent": first["parent"], "table_id": first["table_id"], "row": first["row_index"],
            "column": first.get("column_index"), "value_scaled": first["value_scaled"],
        },
    }


def build() -> dict:

    questions = []

    for qid, split, category, question, gold in QUESTIONS:

        if isinstance(gold, list):
            requirements = [resolve(spec) for spec in gold]
            entry = {"type": "numeric", "requirements": requirements}
        else:
            entry = {"type": "text", "text": gold}

        companies = sorted({r["company"] for r in entry.get("requirements", [])} or {gold["company"]})

        questions.append({
            "id": qid,
            "split": "tuning" if split == "tuning" else "heldout",
            "subset": split,
            "category": category,
            "companies": companies,
            "question": question,
            "gold": entry,
        })

    summary = {
        "total": len(questions),
        "by_split": dict(Counter(q["split"] for q in questions)),
        "by_subset": dict(Counter(q["subset"] for q in questions)),
        "by_category": dict(Counter(q["category"] for q in questions)),
        "heldout_by_company": dict(Counter(c for q in questions if q["split"] == "heldout" for c in q["companies"])),
        "heldout_by_category": dict(Counter(q["category"] for q in questions if q["split"] == "heldout")),
    }

    return {"created_at": datetime.now().isoformat(), "summary": summary, "questions": questions}


def main():

    benchmark = build()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as file:
        json.dump(benchmark, file, indent=2, ensure_ascii=False)

    s = benchmark["summary"]
    print(f"[SUCCESS] {OUTPUT}")
    print(f"Total questions : {s['total']}   {s['by_split']}   {s['by_subset']}")
    print(f"By category     : {s['by_category']}")
    print(f"Held-out balance: companies {s['heldout_by_company']}")
    print(f"                  categories {s['heldout_by_category']}")


if __name__ == "__main__":
    main()
