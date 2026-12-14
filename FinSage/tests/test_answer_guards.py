"""
FinSage - answer guard tests (completeness of change / comparison answers)

An open change or comparison question ("How did X change ...", "Compare A and B ...")
must state the verified figures the change is computed from; a question asking for
the derived number itself ("What was the growth?", "By how much ...?") is complete
with that number. No LLM is called: the answers are fixed texts.

Run from the FinSage root (Neo4j running):  python tests/test_answer_guards.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "generation"))

from answer_generation import missing_base_figures  # noqa: E402
from evidence_formatter import build_evidence_pack  # noqa: E402
from numerical_reasoning import NumericalReasoner  # noqa: E402

CASES = [  # (name, question, answer, base figures expected to be missing)
    ("change without base figures", "How did Amazon's operating income change from 2024 to 2025?",
     "Amazon's operating income increased by $11.382 billion, an increase of 16.59%, from fiscal 2024 to fiscal 2025 [C1][C2].",
     True),
    ("change with base figures", "How did Microsoft's net income change from fiscal 2024 to 2025?",
     "Microsoft's net income increased from $88.136 billion in fiscal 2024 to $101.832 billion in fiscal 2025, "
     "a rise of $13.696 billion, representing a 15.54% increase [F1][F2][C1][C2].", False),
    ("change with millions form", "How did Apple's total net sales change between fiscal 2024 and 2025?",
     "Apple's total net sales increased by +25,126 USD millions [C1], or 6.43% [C2], from 391,035 USD millions "
     "in fiscal 2024 [F1] to 416,161 USD millions in fiscal 2025 [F2].", False),
    ("comparison with both figures", "Compare Apple's and Amazon's total assets in 2025.",
     "Apple reported total assets of $359.241 billion in fiscal 2025 [F1]. Amazon reported total assets of "
     "$818.042 billion in fiscal 2025 [F2]. Amazon's assets were $458.801 billion higher [C1].", False),
    ("comparison with gap only", "Compare Apple's and Amazon's total assets in 2025.",
     "Amazon's total assets were $458.801 billion higher than Apple's in fiscal 2025 [C1].", True),
    ("specific growth question", "What was Apple's revenue growth from fiscal 2024 to fiscal 2025?",
     "Apple's revenue grew 6.43% from fiscal 2024 to fiscal 2025 [C1].", False),
    ("by how much question", "By how much did Microsoft's net income increase from fiscal 2024 to fiscal 2025?",
     "Microsoft's net income increased by $13.696 billion [C1].", False),
    ("plain lookup", "What was Apple's net income in fiscal 2025?",
     "Apple reported net income of $112.010 billion in fiscal 2025 [F1].", False),
]


class AnswerGuardTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.reasoner = NumericalReasoner.load()

    @classmethod
    def tearDownClass(cls):
        cls.reasoner.graph.close()

    def test_base_figures(self):
        for name, question, answer, expect_missing in CASES:
            with self.subTest(name):
                pack = build_evidence_pack(question, None, self.reasoner.reason(question))
                missing = missing_base_figures(answer, pack)
                self.assertEqual(bool(missing), expect_missing, f"{name}: missing={missing}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
