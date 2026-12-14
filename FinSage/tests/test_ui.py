"""
FinSage - Streamlit UI tests (headless, streamlit.testing.v1.AppTest, offline LLM)

Checks that the page starts, answers questions of different kinds in both
engines and shows the five auditable sections without exceptions.

Run from the FinSage root (Neo4j running):  python tests/test_ui.py
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "src" / "ui" / "app.py")
sys.path.insert(0, str(ROOT / "src" / "ui"))
os.environ["FINSAGE_UI_PROVIDER"] = "offline"          # never spend API tokens in tests

SECTIONS = ["ANSWER", "CALCULATION", "EVIDENCE", "SOURCES", "VERIFICATION"]
CASES = [  # (engine, question, expected status, expects a calculation)
    ("Full FinSage (agents)", "What was Apple's revenue growth from fiscal 2024 to fiscal 2025?", "ANSWERED", True),
    ("Full FinSage (agents)", "Which companies did Microsoft acquire?", "ANSWERED", False),
    ("Full FinSage (agents)", "What was Tesla's revenue in 2025?", "INSUFFICIENT", False),
    ("Full FinSage (agents)", "Compare Apple and Tesla net income in 2025", "PARTIAL", False),
    ("Auditable pipeline", "What was Amazon's operating margin in 2025?", "ACCEPT", True),
]


def markdown_text(at) -> str:
    return " ".join(m.value for m in at.markdown) + " " + " ".join(getattr(a, "value", "") for a in
                                                                   list(at.success) + list(at.warning) + list(at.info)
                                                                   + list(at.error))


class StreamlitUITests(unittest.TestCase):

    def run_question(self, engine: str, question: str):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP, default_timeout=900)
        at.run()
        self.assertFalse(at.exception, at.exception)
        at.radio(key="mode").set_value(engine).run()
        at.text_area(key="question").input(question)
        at.button(key="analyze").click().run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_start_page(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP, default_timeout=900).run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.sidebar.selectbox(key="provider").value, "offline")
        self.assertIn("FinSage Financial AI", markdown_text(at))

    def test_questions(self):
        for engine, question, status, expects_calc in CASES:
            with self.subTest(engine=engine, question=question):
                at = self.run_question(engine, question)
                text = markdown_text(at)
                for section in SECTIONS:
                    self.assertIn(section, text)
                self.assertIn(status, text)
                if expects_calc:
                    self.assertTrue(at.code, "calculation formula block missing")


if __name__ == "__main__":
    unittest.main(verbosity=2)
