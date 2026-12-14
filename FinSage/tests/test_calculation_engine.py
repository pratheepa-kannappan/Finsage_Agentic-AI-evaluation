"""
Unit tests for src/reasoning/calculation_engine.py

Run from the FinSage root:

    python -m unittest tests.test_calculation_engine -v
"""

import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "reasoning"))

from calculation_engine import (  # noqa: E402
    CalculationError,
    Operand,
    UnitMismatchError,
    calculate,
    cagr,
    compare,
    difference,
    margin,
    parse_amount,
    percentage_change,
    percentage_point_change,
    verify_claim,
)

M = 1_000_000


def usd_m(raw, company=None, period=None, label=""):
    return Operand(raw, unit="USD", scale=M, company=company, period=period, label=label)


class ParseTests(unittest.TestCase):

    def test_filing_number_formats(self):
        self.assertEqual(parse_amount("416,161"), Decimal("416161"))
        self.assertEqual(parse_amount("(82,999)"), Decimal("-82999"))
        self.assertEqual(parse_amount("$ 7.46"), Decimal("7.46"))
        self.assertEqual(parse_amount("12.5%"), Decimal("12.5"))
        self.assertEqual(parse_amount("—"), Decimal("0"))

    def test_not_a_number(self):
        with self.assertRaises(CalculationError):
            parse_amount("n/a")


class OperationTests(unittest.TestCase):

    def test_percentage_change_and_direction(self):
        r = percentage_change(usd_m("391,035"), usd_m("416,161"))
        self.assertEqual(r.rounded(), Decimal("6.43"))
        self.assertEqual(r.direction, "increase")
        self.assertEqual(r.unit, "percent")

    def test_decrease(self):
        r = percentage_change(usd_m("96,995"), usd_m("93,736"))   # Apple NI FY2023 -> FY2024
        self.assertEqual(r.direction, "decrease")
        self.assertEqual(r.rounded(), Decimal("-3.36"))

    def test_negative_base_warns(self):
        r = percentage_change(usd_m("-100"), usd_m("50"))
        self.assertEqual(r.direction, "increase")
        self.assertTrue(r.warnings)

    def test_difference_keeps_display_scale(self):
        r = difference(usd_m("93,736"), usd_m("112,010"))
        self.assertEqual(r.value, Decimal("18274"))
        self.assertIn("USD millions", r.display)

    def test_mixed_scales_are_converted(self):
        thousands = Operand("1,000", unit="USD", scale=1_000)      # 1,000 thousand = 1 million
        millions = Operand("2", unit="USD", scale=M)
        r = difference(thousands, millions)
        self.assertEqual(r.value, Decimal("1000"))                 # in thousands (smallest scale)

    def test_margin_and_points(self):
        self.assertEqual(margin(usd_m("195,201"), usd_m("416,161")).rounded(), Decimal("46.91"))
        pp = percentage_point_change(Operand("46.21", unit="percent"), Operand("46.91", unit="percent"))
        self.assertEqual(pp.rounded(), Decimal("0.70"))

    def test_cagr(self):
        r = cagr(usd_m("36,852"), usd_m("79,975"), 2)
        self.assertAlmostEqual(float(r.value), ((79975 / 36852) ** 0.5 - 1) * 100, places=6)

    def test_compare(self):
        r = compare(usd_m("101,832", "microsoft", 2025), usd_m("112,010", "apple", 2025))
        self.assertEqual(r.details["leader"], "apple 2025")
        self.assertEqual(r.value, Decimal("10178"))

    def test_dispatch_aliases(self):
        self.assertEqual(calculate("yoy", usd_m("100"), usd_m("110")).rounded(), Decimal("10.00"))
        with self.assertRaises(CalculationError):
            calculate("magic", usd_m("1"))


class GuardTests(unittest.TestCase):

    def test_zero_base(self):
        with self.assertRaises(CalculationError):
            percentage_change(usd_m("0"), usd_m("10"))

    def test_cagr_non_positive(self):
        with self.assertRaises(CalculationError):
            cagr(usd_m("-5"), usd_m("10"), 2)

    def test_unit_mismatch(self):
        with self.assertRaises(UnitMismatchError):
            difference(usd_m("1"), Operand("1", unit="shares"))


class ProvenanceTests(unittest.TestCase):

    def test_from_facts_jsonl_record(self):
        record = {"company": "microsoft", "label": "Net income", "raw": "101,832", "value": 101832.0,
                  "unit": "U_USD", "scale": 1000000, "period_year": 2025, "is_percent": False,
                  "is_per_share": False, "xbrl_concept": "us-gaap:NetIncomeLoss"}
        op = Operand.from_fact(record)
        self.assertEqual(op.unit, "USD")
        self.assertEqual(op.base_value, Decimal("101832000000"))
        self.assertEqual(op.source["xbrl_concept"], "us-gaap:NetIncomeLoss")

    def test_from_graph_fact(self):
        fact = {"company_id": "apple", "metric": "Net income", "period_year": 2025, "raw": "112,010",
                "unit": "USD", "display_unit": "USD millions", "fact_id": "apple-2025-Fx",
                "cells": ["T23:R16C0"], "chunk_ids": ["apple-2025-table-0015"]}
        op = Operand.from_fact(fact)
        self.assertEqual(op.scale, M)
        self.assertEqual(op.source["cells"], ["T23:R16C0"])
        result = difference(op, usd_m("93,736")).to_dict()
        self.assertEqual(result["inputs"][0]["source"]["chunk_ids"], ["apple-2025-table-0015"])

    def test_verify_claim(self):
        r = percentage_change(usd_m("93,736"), usd_m("112,010"))
        self.assertTrue(verify_claim("19.5%", r)["ok"])
        self.assertFalse(verify_claim("21%", r)["ok"])


if __name__ == "__main__":
    unittest.main()
