"""
FinSage - Numeric Verifier Evaluation (controlled answers)

Purpose
-------
Measure how well the post-generation numeric verifier separates correct
from incorrect numerical answers, before any LLM is involved.

For every numeric benchmark question (data/evaluation/benchmark.json):
    1. numerical_reasoning builds the verified facts / calculations
    2. answer templates are written from them:
         correct        exact figures                        -> expect all VERIFIED
         rounded        $X.X billion / X.X%                  -> expect all VERIFIED
         perturbed      one figure +3% (or +1.5 pp)          -> expect MISMATCH
         scale_error    "million" instead of "billion"       -> expect MISMATCH
         wrong_year     the other year's figure              -> expect MISMATCH
         wrong_direction "decreased" for an increase         -> expect MISMATCH
    3. the verifier labels every number

Metrics
-------
    acceptance rate     correct / rounded answers fully VERIFIED
    false-alarm rate    correct / rounded answers with any MISMATCH
    detection rate      erroneous answers flagged MISMATCH (per error type)
    unverified rate     numbers the verifier could not associate

These are controlled, template answers (not LLM output): they test the
verifier's logic. The LLM-generation stage will report the same metrics
on real model answers.

Output
    data/evaluation/verification_results.json

Run from the FinSage root (Neo4j running):

    python src/evaluation/verification_evaluation.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))
sys.path.insert(0, str(SRC_DIR / "reasoning"))

from calculation_engine import format_number, parse_amount  # noqa: E402
from numeric_verifier import NumericVerifier  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
BENCHMARK = PROJECT_ROOT / "data" / "evaluation" / "benchmark.json"
OUTPUT = PROJECT_ROOT / "data" / "evaluation" / "verification_results.json"

COMPANY_NAMES = {"apple": "Apple", "microsoft": "Microsoft", "amazon": "Amazon"}


# ============================================================
# ANSWER TEMPLATES
# ============================================================

def money_text(fact: dict, factor: Decimal = Decimal(1), style: str = "exact") -> str:
    """Write a fact the way an answer would: $416.161 billion / $7.46 per share."""

    value = parse_amount(fact["raw"]) * factor
    unit = fact.get("unit") or ""

    if "share" in unit and "USD" in unit:
        return f"${format_number(abs(value), 2)} per share"

    millions = abs(value) if unit.endswith("millions") else abs(value) / Decimal(10 ** 6)
    if style == "scale_error":
        return f"${format_number(millions / 1000, 3)} million"
    if style == "rounded":
        return f"${format_number(millions / 1000, 1)} billion"
    return f"${format_number(millions / 1000, 3)} billion"


def fact_sentence(fact: dict, text: str) -> str:
    return f"{COMPANY_NAMES[fact['company_id']]}'s {fact['metric'].lower()} was {text} in FY{fact['period_year']}."


def calc_sentence(calc, value_text: str, direction_word: str | None = None) -> str | None:
    """Sentence for a verified calculation."""

    r = calc.result
    inputs = r.inputs
    company = COMPANY_NAMES.get(inputs[0].company or "", inputs[0].company or "The company")
    metric = (inputs[0].label or "the figure").lower()

    if r.operation == "percentage_change":
        word = direction_word or ("increased" if r.direction == "increase" else "decreased")
        return f"{company}'s {metric} {word} by {value_text} from FY{inputs[0].period} to FY{inputs[1].period}."
    if r.operation in ("margin", "share_of_total", "return_on_equity", "return_on_assets", "effective_tax_rate"):
        label = calc.label.split(" FY")[0].replace(inputs[0].company or "", "").replace("_", " ").strip()
        return f"{company}'s {label} was {value_text} in FY{inputs[0].period}."
    if r.operation == "compare" and len(inputs) == 2:
        leader = COMPANY_NAMES.get(r.details["leader"].split()[0], r.details["leader"])
        return f"In FY{inputs[0].period}, {leader}'s {metric} was {value_text} higher than its peer's."
    return None


def build_answers(context, reasoner=None) -> dict[str, str]:
    """correct / rounded / perturbed / scale_error / wrong_year / wrong_direction."""

    facts = [f for f in context.facts if f.get("checks_passed")]
    calcs = [c for c in context.calculations
             if c.verified and c.result.operation in ("percentage_change", "margin", "share_of_total",
                                                       "return_on_equity", "return_on_assets", "effective_tax_rate")]
    if not facts:
        return {}

    def sentences(variant: str) -> str:
        parts = []
        for i, fact in enumerate(facts):
            factor, style = Decimal(1), "exact"
            if variant == "rounded":
                style = "rounded"
            if i == 0 and variant == "perturbed":
                factor = Decimal("1.03")
            if i == 0 and variant == "scale_error":
                style = "scale_error"
            parts.append(fact_sentence(fact, money_text(fact, factor, style)))
        for calc in calcs:
            value = calc.result.value
            if variant == "perturbed" and not facts:
                value += Decimal("1.5")
            places = 1 if variant == "rounded" else 2
            text = f"{format_number(abs(value), places)}%"
            word = None
            if variant == "wrong_direction" and calc.result.operation == "percentage_change":
                word = "decreased" if calc.result.direction == "increase" else "increased"
            sentence = calc_sentence(calc, text, word)
            if sentence:
                parts.append(sentence)
        return " ".join(parts)

    answers = {"correct": sentences("correct"), "rounded": sentences("rounded"),
               "perturbed": sentences("perturbed")}

    # A x1000 scale slip only exists for amounts, not per-share figures.
    if "share" not in (facts[0].get("unit") or ""):
        answers["scale_error"] = sentences("scale_error")

    if any(c.result.operation == "percentage_change" for c in calcs):
        answers["wrong_direction"] = sentences("wrong_direction")

    # Wrong year: state the first fact's metric with another year's value.
    first = facts[0]
    other = next((f for f in context.facts if f["company_id"] == first["company_id"]
                  and f["metric_key"] == first["metric_key"] and f["period_year"] != first["period_year"]), None)
    if other is None and reasoner is not None:
        other = reasoner.fetch_fact(first["company_id"], [first["metric_key"]], first["period_year"] - 1)
    if other is not None and other["raw"] != first["raw"]:
        swapped = dict(first, raw=other["raw"])
        answers["wrong_year"] = fact_sentence(swapped, money_text(swapped))

    return answers


EXPECT_OK = {"correct", "rounded"}


# ============================================================
# EVALUATION
# ============================================================

def main():

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    questions = [q for q in benchmark["questions"] if q["gold"]["type"] == "numeric"]

    verifier = NumericVerifier.load()
    rows = []

    try:
        for q in questions:
            context = verifier.reasoner.reason(q["question"])
            answers = build_answers(context, verifier.reasoner)
            for variant, answer in answers.items():
                report = verifier.verify(answer, context=context)
                rows.append({
                    "id": q["id"], "split": q["split"], "variant": variant, "answer": answer,
                    "verdict": report.verdict, "counts": report.counts,
                    "claims": [c.to_dict() for c in report.claims],
                })
    finally:
        verifier.graph.close()

    by_variant: dict[str, list] = defaultdict(list)
    for row in rows:
        by_variant[row["variant"]].append(row)

    print()
    print("=" * 92)
    print(f"NUMERIC VERIFIER - controlled answers for {len(questions)} numeric benchmark questions")
    print("=" * 92)
    print(f"{'Answer variant':<18}{'answers':>8}{'all verified':>14}{'flagged MISMATCH':>18}{'unverified nums':>17}")

    summary = {}
    for variant in ("correct", "rounded", "perturbed", "scale_error", "wrong_year", "wrong_direction"):
        items = by_variant.get(variant, [])
        if not items:
            continue
        n = len(items)
        passed = sum(1 for r in items if r["verdict"] == "PASS")
        flagged = sum(1 for r in items if r["verdict"] == "FAIL")
        unverified = sum(r["counts"]["UNVERIFIED"] for r in items)
        numbers = sum(sum(r["counts"].values()) for r in items)
        summary[variant] = {"answers": n, "all_verified": passed, "flagged": flagged,
                            "unverified_numbers": unverified, "numbers": numbers}
        print(f"{variant:<18}{n:>8}{passed:>9} ({passed / n:>4.0%}){flagged:>11} ({flagged / n:>4.0%})"
              f"{unverified:>9}/{numbers:<6}")

    ok_items = [r for v in EXPECT_OK for r in by_variant.get(v, [])]
    bad_items = [r for v, items in by_variant.items() if v not in EXPECT_OK for r in items]

    acceptance = sum(1 for r in ok_items if r["verdict"] == "PASS") / len(ok_items)
    false_alarm = sum(1 for r in ok_items if r["verdict"] == "FAIL") / len(ok_items)
    detection = sum(1 for r in bad_items if r["verdict"] == "FAIL") / len(bad_items)

    print(f"\nAcceptance of correct answers : {acceptance:.0%}  ({len(ok_items)} answers)")
    print(f"False-alarm rate              : {false_alarm:.0%}")
    print(f"Error detection rate          : {detection:.0%}  ({len(bad_items)} erroneous answers)")

    misses = [r for r in bad_items if r["verdict"] != "FAIL"] + [r for r in ok_items if r["verdict"] != "PASS"]
    if misses:
        print("\nCases not handled as expected:")
        for r in misses[:12]:
            print(f"  {r['id']} {r['variant']:<15} {r['verdict']:<5} {r['answer'][:110]}")
            for c in r["claims"]:
                if (r["variant"] in EXPECT_OK and c["status"] != "VERIFIED") or (r["variant"] not in EXPECT_OK):
                    print(f"        {c['number']:<22} {c['status']:<10} {c['reason']}")

    OUTPUT.write_text(json.dumps({
        "created_at": datetime.now().isoformat(),
        "note": "controlled template answers built from verified facts; not LLM output",
        "summary": summary,
        "acceptance_rate": acceptance, "false_alarm_rate": false_alarm, "detection_rate": detection,
        "rows": rows,
    }, indent=2, default=str), encoding="utf-8")
    print(f"\n[SUCCESS] {OUTPUT}")


if __name__ == "__main__":
    main()
