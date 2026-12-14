"""
FinSage - Evidence Formatter (POC: generation stage, input side)

Purpose
-------
Turn everything the earlier stages produced into ONE compact, structured
EVIDENCE PACK - the only thing the LLM is allowed to read.

    RerankedRetriever.retrieve()     chunks + graph passages (FAISS + BM25 + Neo4j,
                                      evidence-aware cross-encoder)
    NumericalReasoner.reason()       verified facts + deterministic calculations
                    |
                    v
             evidence_formatter.py
                    |
    EvidencePack
      facts          F1, F2 ...  verified reported figures (company, metric, FY, value,
                                 unit, filing, table cell, chunk)
      calculations   C1, C2 ...  verified results of calculation_engine (formula, inputs)
      passages       E1, E2 ...  top reranked text / table / graph passages (trimmed)
      gaps           what is missing or was rejected by validation
      allowed_numbers            the ONLY numbers the answer may state

Numeric policy (enforced here, in the prompt, and again by numeric_verifier)
----------------------------------------------------------------------------
- Only VERIFIED figures enter `facts` / `calculations`. Facts that failed a
  validation check are NOT shown with their value; they appear in `gaps`.
- Passage text may contain other numbers. Those are not verified: the
  prompt forbids stating them, and they are not in `allowed_numbers`.
- Graph relation passages (e.g. an acquisition date and price stated in the
  filing) are explicit, structured statements and their figures are allowed.

The pack is rendered with XML-style tags (<verified_facts>, <calculations>,
<evidence_passages>, <evidence_gaps>, <allowed_numbers>) so the model can
tell instructions, verified data and raw evidence apart.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC / "reasoning") not in sys.path:
    sys.path.insert(0, str(_SRC / "reasoning"))     # calculation_engine (also when run directly)

from calculation_engine import format_number, parse_amount  # noqa: E402

COMPANY_NAMES = {"apple": "Apple Inc.", "microsoft": "Microsoft Corporation", "amazon": "Amazon.com, Inc."}

MAX_PASSAGES = 8
MAX_PASSAGE_CHARS = 1400          # ~300 words per passage
MAX_TOTAL_PASSAGE_CHARS = 9000    # keeps the prompt focused (and cheap)


# ============================================================
# HUMAN-READABLE VALUES
# ============================================================

def readable_label(label: str) -> str:
    """'amazon gross_margin_percent FY2025' -> 'Amazon.com, Inc. gross margin FY2025'."""

    text = re.sub(r"\s*\([^)]*\)", "", label)                 # drop '(revenue - cost of sales)'
    text = text.replace("_percent", "").replace("_", " ")
    for cid, name in COMPANY_NAMES.items():
        text = re.sub(r"\b" + cid + r"\b", name, text)
    return re.sub(r"\s+", " ", text).strip()


def money_forms(raw: str, unit: str | None) -> tuple[str, list[str]]:
    """
    Display text + equivalent forms that the answer may use.
        ("416,161", "USD millions") -> ("$416.161 billion (416,161 USD millions)",
                                        ["416,161", "$416.161 billion", "416.161 billion", "$416.2 billion"])
    """

    unit = unit or ""
    value = parse_amount(raw)
    forms = [raw.strip("()")]

    if unit.startswith("USD/share") or "share" in unit and "USD" in unit:
        text = f"${format_number(abs(value), 2)} per share"
        return text, forms + [text, f"${format_number(abs(value), 2)}"]

    if unit.startswith("USD") and unit.endswith("millions"):
        billions = abs(value) / 1000
        exact = f"${format_number(billions, 3)} billion"
        rounded = f"${format_number(billions, 1)} billion"
        sign = "outflow of " if value < 0 else ""
        text = f"{sign}{exact} ({raw} {unit})"
        return text, forms + [exact, exact.lstrip("$"), rounded, f"${raw.strip('()')} million"]

    return f"{raw} {unit}".strip(), forms


# ============================================================
# EVIDENCE PACK
# ============================================================

@dataclass
class EvidencePack:
    question: str
    intent: str                                  # qualitative | lookup | calculation
    reasoning_status: str
    companies: list[str]
    years: list[int]
    facts: list[dict] = field(default_factory=list)
    calculations: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    allowed_numbers: list[str] = field(default_factory=list)

    # ---------- lookups for citations ----------

    def source_of(self, ref: str) -> dict | None:
        """Resolve a citation id (F1 / C1 / E1) to its provenance."""
        for item in self.facts + self.calculations + self.passages:
            if item["id"] == ref:
                return item
        return None

    @property
    def ids(self) -> set[str]:
        return {item["id"] for item in self.facts + self.calculations + self.passages}

    # ---------- rendering ----------

    def to_prompt(self) -> str:
        """Evidence block for the user message (XML-tagged)."""

        out = [f"<question>{self.question}</question>",
               f"<question_type>{self.intent}</question_type>"]

        out.append("<verified_facts>")
        if self.facts:
            for f in self.facts:
                out.append(
                    f'  <fact id="{f["id"]}" company="{f["company"]}" metric="{f["metric"]}" period="FY{f["period_year"]}">'
                    f'{f["value_text"]}  [source: {f["filing"]}, cell {f["cell"]}, chunk {f["chunk"]}]</fact>'
                )
        else:
            out.append("  (none)")
        out.append("</verified_facts>")

        out.append("<calculations>")
        if self.calculations:
            for c in self.calculations:
                out.append(f'  <calculation id="{c["id"]}" operation="{c["operation"]}" inputs="{", ".join(c["inputs"]) or "-"}">')
                out.append(f"    label: {c['label']}")
                out.append(f"    formula: {c['formula']}")
                out.append(f"    result: {c['display']}" + (f" ({c['direction']})" if c["direction"] else ""))
                for w in c["warnings"]:
                    out.append(f"    note: {w}")
                out.append("  </calculation>")
        else:
            out.append("  (none)")
        out.append("</calculations>")

        out.append("<evidence_passages>")
        if self.passages:
            for p in self.passages:
                out.append(f'  <passage id="{p["id"]}" type="{p["kind"]}" company="{p["company"] or "-"}" '
                           f'fiscal_year="{p["fiscal_year"] or "-"}" source="{p["source"]}">')
                out.append(f"    {p['title']}" if p["title"] else "")
                out.append(f"    {p['text']}")
                out.append("  </passage>")
        else:
            out.append("  (none)")
        out.append("</evidence_passages>")

        out.append("<evidence_gaps>")
        out.extend(f"  - {g}" for g in self.gaps) if self.gaps else out.append("  (none)")
        out.append("</evidence_gaps>")

        out.append("<allowed_numbers>")
        out.append("  " + ("; ".join(self.allowed_numbers) if self.allowed_numbers else "(none - answer without figures)"))
        out.append("</allowed_numbers>")

        return "\n".join(line for line in out if line is not None)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "intent": self.intent, "reasoning_status": self.reasoning_status,
            "companies": self.companies, "years": self.years, "facts": self.facts,
            "calculations": self.calculations,
            "passages": [{k: v for k, v in p.items() if k != "text"} | {"text_chars": len(p["text"])} for p in self.passages],
            "gaps": self.gaps, "allowed_numbers": self.allowed_numbers,
        }


# ============================================================
# BUILD
# ============================================================

def _trim(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    cut = cut[: cut.rfind(" ")] if " " in cut else cut
    return cut + " ..."


def build_evidence_pack(question: str, retrieval: dict | None, reasoning) -> EvidencePack:
    """
    retrieval : RerankedRetriever.retrieve() output (or None)
    reasoning : numerical_reasoning.ReasoningResult
    """

    plan = reasoning.plan
    intent = {"none": "qualitative", "lookup": "lookup", "calculation": "calculation"}[plan.mode]

    pack = EvidencePack(
        question=question, intent=intent, reasoning_status=reasoning.status,
        companies=plan.companies, years=plan.years,
    )
    allowed: list[str] = []

    # ---------- verified facts ----------
    fact_ids: dict[str, str] = {}

    for fact in reasoning.facts:
        if not fact.get("checks_passed"):
            pack.gaps.append(
                f"{COMPANY_NAMES.get(fact['company_id'], fact['company_id'])} {fact['metric']} FY{fact['period_year']}: "
                f"value found but it failed validation - do not state it."
            )
            continue

        fid = f"F{len(pack.facts) + 1}"
        fact_ids[fact["fact_id"]] = fid
        text, forms = money_forms(fact["raw"], fact.get("unit"))
        allowed += forms

        pack.facts.append({
            "id": fid,
            "company": COMPANY_NAMES.get(fact["company_id"], fact["company"]),
            "company_id": fact["company_id"],
            "metric": fact["metric"] + (fact.get("dims") or ""),
            "period_year": fact["period_year"],
            "value": fact["raw"],
            "unit": fact.get("unit"),
            "value_text": text,
            "filing": fact.get("filing_id"),
            "cell": (fact.get("cells") or ["?"])[0],
            "chunk": (fact.get("chunk_ids") or ["?"])[0],
            "fact_id": fact["fact_id"],
        })

    # ---------- verified calculations ----------
    for calc in reasoning.calculations:
        if not calc.verified or calc.result is None:
            pack.gaps.append(f"{calc.label}: not calculated ({calc.error or 'validation failed'}) - do not estimate it.")
            continue

        r = calc.result
        inputs = []
        for operand in r.inputs:
            ref = fact_ids.get((operand.source or {}).get("fact_id"))
            if ref and ref not in inputs:
                inputs.append(ref)

        cid = f"C{len(pack.calculations) + 1}"
        allowed += [r.display.lstrip("+"), r.display]
        # Every figure inside the engine's display text (e.g. the gap in a comparison).
        allowed += re.findall(r"\d[\d,]*(?:\.\d+)?%?", r.display)
        if r.value is not None and r.unit in ("percent", "percentage points"):
            allowed += [f"{format_number(abs(r.value), 1)}%", f"{format_number(abs(r.value), 2)}%"]
        if r.operation in ("difference", "compare", "free_cash_flow", "gross_profit") and r.value is not None:
            scale = r.details.get("scale") or 1
            if scale == 10 ** 6:
                allowed.append(f"${format_number(abs(r.value) / 1000, 3)} billion")
        if r.details.get("gap_percent") is not None:
            allowed.append(f"{format_number(abs(Decimal(str(r.details['gap_percent']))), 2)}%")

        pack.calculations.append({
            "id": cid, "label": calc.label, "readable_label": readable_label(calc.label), "operation": r.operation,
            "display": r.display, "value": str(r.value) if r.value is not None else None,
            "unit": r.unit, "formula": r.formula, "direction": r.direction,
            "inputs": inputs, "warnings": list(r.warnings),
        })

    pack.gaps += [m for m in reasoning.messages if m and "qualitative" not in m]

    # ---------- passages (reranked chunks + graph passages) ----------
    budget = MAX_TOTAL_PASSAGE_CHARS

    for candidate in (retrieval or {}).get("reranked", [])[:MAX_PASSAGES * 2]:

        if len(pack.passages) >= MAX_PASSAGES or budget <= 200:
            break

        kind = candidate.get("candidate_type", "chunk_text")
        if kind == "graph_fact":
            continue              # graph facts already appear as verified facts

        text = _trim(candidate.get("content") or candidate.get("text") or "", min(MAX_PASSAGE_CHARS, budget))
        if not text:
            continue
        budget -= len(text)

        if kind == "graph_relation":
            # Structured statements extracted from the filing (dates / prices) are allowed figures.
            allowed += re.findall(r"\$\d[\d,.]*\s*(?:billion|million)", text)

        pack.passages.append({
            "id": f"E{len(pack.passages) + 1}",
            "kind": kind.replace("chunk_", ""),
            "company": candidate.get("company_id"),
            "fiscal_year": candidate.get("fiscal_year"),
            "title": candidate.get("table_title") or candidate.get("section") or "",
            "source": candidate.get("chunk_id") or ", ".join(candidate.get("citations", [])[:2]),
            "chunk_ids": [candidate["chunk_id"]] if candidate.get("chunk_id") else candidate.get("citations", []),
            "text": text,
        })

    if intent != "qualitative" and not pack.facts and not pack.calculations:
        pack.gaps.append("No verified figure is available for this question.")

    seen = set()
    pack.allowed_numbers = [a for a in allowed if a and not (a in seen or seen.add(a))]

    return pack


# ============================================================
# DEMO: show the evidence pack the LLM would receive
# ============================================================

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Show the FinSage evidence pack for a question (needs Neo4j)")
    parser.add_argument("--question", default="What was Apple's revenue growth from 2024 to 2025?")
    parser.add_argument("--json", action="store_true", help="print the pack as JSON instead of the prompt block")
    args = parser.parse_args()

    from answer_generation import FinSageAnswerer

    answerer = FinSageAnswerer.load("offline")      # no LLM call is made here
    try:
        _retrieval, _reasoning, demo_pack = answerer.evidence(args.question)
        if args.json:
            print(json.dumps(demo_pack.to_dict(), indent=2, default=str, ensure_ascii=False))
        else:
            print(demo_pack.to_prompt())
        print(f"\n[pack] intent={demo_pack.intent}  facts={len(demo_pack.facts)}  calculations={len(demo_pack.calculations)}  "
              f"passages={len(demo_pack.passages)}  gaps={len(demo_pack.gaps)}  allowed_numbers={len(demo_pack.allowed_numbers)}")
    finally:
        answerer.close()
