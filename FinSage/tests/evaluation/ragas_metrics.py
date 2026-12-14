"""
FinSage - RAGAS-style metrics (deterministic, no LLM judge, no LangChain)

The three RAGAS metrics named in the project specification, computed with the
same DEFINITIONS as RAGAS but deterministic tools instead of an LLM judge, so
every system version is scored identically, reproducibly and at zero token cost:

    Faithfulness       supported answer claims / answer claims
                       claim = an answer sentence (citation tags removed).
                       Supported when every number in it appears in the retrieved
                       context (unit/scale-aware) AND its wording is close to a
                       context sentence (BGE cosine >= 0.55 with numbers,
                       >= 0.72 without). N/A for refusals.
    Answer Relevancy   cosine(question, answer) with BGE (query embedding vs
                       document embedding). RAGAS generates questions from the
                       answer with an LLM; this is the embedding-only variant.
    Context Recall     gold statements attributable to the retrieved context /
                       gold statements. Gold = the benchmark's filing values
                       (numeric questions), the gold calculation inputs
                       (calculation questions) or the gold keywords (text).

Project-specific metrics from the specification (section 20):

    Numeric Accuracy   correct numerical claims / numerical claims
                       (numeric_verifier on the answer text: VERIFIED claims,
                       checked against the filings, independent of the system)
    Citation Accuracy  correct citations / citations
                       a citation is correct when the cited context item exists
                       and supports the sentence it is attached to (numbers present
                       in the item, or wording similarity for text)
    Table Retrieval    table questions whose retrieved context contains the gold
    Accuracy           table (same table id, or a table item of that company
                       holding the gold figure) / table questions

Usage
    metrics = RagasStyleMetrics()                     # loads BAAI/bge-small-en-v1.5 once
    metrics.faithfulness(answer, contexts)            # contexts: [{"id", "text", "kind", ...}]
    metrics.answer_relevancy(question, answer)
    metrics.context_recall(gold_values, gold_keywords, contexts)
"""

from __future__ import annotations

import re
import sys
from decimal import Decimal
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
for sub in ("reasoning", "embeddings", "evaluation"):
    path = str(SRC_DIR / sub)
    if path not in sys.path:
        sys.path.insert(0, path)

from numeric_verifier import extract_numbers  # noqa: E402

SIM_WITH_NUMBERS = 0.55
SIM_TEXT_ONLY = 0.72
SCALES = (1, 10 ** 3, 10 ** 6, 10 ** 9)
REFUSAL_RE = re.compile(r"\b(?:not available|does not (?:include|contain|answer|provide)|cannot be (?:stated|determined|"
                        r"answered|calculated|provided)|no verified|not in the (?:verified )?evidence|insufficient|"
                        r"not (?:included|present|found) in)\b", re.I)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\[[FCE]\d+\]", "", text or "")).strip()


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$])", clean(text))
    return [p.strip() for p in parts if len(p.strip()) > 3]


def is_refusal(text: str) -> bool:
    return bool(REFUSAL_RE.search(text or "")) and not extract_numbers(text or "")


def number_values(n) -> list[tuple[str, Decimal]]:
    """Comparable values of a parsed number: (kind, value in base units for each plausible scale)."""
    if n.kind in ("percent", "points"):
        return [("percent", abs(n.value))]
    if n.kind == "ratio":
        return [("ratio", abs(n.value))]
    if n.explicit_scale:
        return [("amount", abs(n.value) * n.scale)]
    return [("amount", abs(n.value) * s) for s in SCALES]


def number_in(n, pool: list) -> bool:
    """True when number n equals one of the numbers in pool (within n's stated precision)."""
    for kind, value in number_values(n):
        for m in pool:
            for kind2, value2 in number_values(m):
                if kind != kind2:
                    continue
                unit = value / abs(n.value) if (kind == "amount" and n.value) else Decimal(1)
                tol = max(Decimal("0.5") * Decimal(10) ** -n.decimals * unit, abs(value) * Decimal("0.0005"))
                if abs(value - value2) <= tol:
                    return True
    return False


def gold_in(value: Decimal, kind: str, pool: list) -> bool:
    """True when a gold value (base units, or percent) appears among the numbers in pool."""
    for m in pool:
        for kind2, value2 in number_values(m):
            if (kind == "percent") != (kind2 == "percent"):
                continue
            if abs(abs(value) - value2) <= max(abs(value) * Decimal("0.0005"), Decimal("0.005")):
                return True
    return False


class RagasStyleMetrics:

    def __init__(self, embedder=None):
        self._embedder = embedder
        self._cache: dict[str, object] = {}

    @property
    def embedder(self):
        if self._embedder is None:
            from embedding import FinSageEmbedder
            self._embedder = FinSageEmbedder()
        return self._embedder

    # ---------- embeddings ----------

    def _docs(self, texts: list[str]):
        import numpy as np
        missing = [t for t in texts if t not in self._cache]
        if missing:
            for text, vector in zip(missing, self.embedder.embed_documents(missing, show_progress=False)):
                self._cache[text] = vector
        return np.array([self._cache[t] for t in texts]) if texts else np.zeros((0, 384))

    def _similarity(self, claim: str, context_sentences: list[str]) -> float:
        if not context_sentences:
            return 0.0
        vectors = self._docs([claim] + context_sentences)
        return float((vectors[1:] @ vectors[0]).max())

    # ---------- RAGAS-style ----------

    def faithfulness(self, answer: str, contexts: list[dict]) -> dict:
        claims = [s for s in sentences(answer) if not is_refusal(s)]
        if not claims:
            return {"score": None, "claims": []}
        context_text = " ".join(c.get("text", "") for c in contexts)
        pool = extract_numbers(context_text)
        context_sentences = [s for c in contexts for s in sentences(c.get("text", ""))][:600]
        rows = []
        for claim in claims:
            numbers = extract_numbers(claim)
            numbers_ok = all(number_in(n, pool) for n in numbers)
            similarity = self._similarity(claim, context_sentences)
            threshold = SIM_WITH_NUMBERS if numbers else SIM_TEXT_ONLY
            supported = numbers_ok and similarity >= threshold
            rows.append({"claim": claim, "supported": supported, "numbers_in_context": numbers_ok,
                         "similarity": round(similarity, 3)})
        return {"score": sum(r["supported"] for r in rows) / len(rows), "claims": rows}

    def answer_relevancy(self, question: str, answer: str) -> float | None:
        text = clean(answer)
        if not text:
            return None
        query = self.embedder.embed_query(question)
        return float(self._docs([text])[0] @ query)

    @staticmethod
    def context_recall(gold_values: list[tuple[Decimal, str]], gold_keywords: list[str], contexts: list[dict],
                       keyword_hit=None) -> float | None:
        text = " ".join(c.get("text", "") for c in contexts)
        if gold_values:
            pool = extract_numbers(text)
            return sum(gold_in(v, k, pool) for v, k in gold_values) / len(gold_values)
        if gold_keywords and keyword_hit:
            return sum(bool(keyword_hit(text, k)) for k in gold_keywords) / len(gold_keywords)
        return None

    # ---------- project metrics ----------

    def citation_accuracy(self, answer: str, contexts: list[dict]) -> dict:
        """Per citation: the cited item exists and supports the sentence it is attached to."""
        by_id = {c["id"]: c for c in contexts}
        total = correct = 0
        details = []
        for sentence in re.split(r"(?<=[.!?])\s+", answer or ""):
            refs = re.findall(r"\[([FCE]\d+)\]", sentence)
            if not refs:
                continue
            claim = clean(sentence)
            numbers = extract_numbers(claim)
            for ref in dict.fromkeys(refs):
                total += 1
                item = by_id.get(ref)
                if item is None:
                    details.append({"ref": ref, "correct": False, "reason": "unknown id"})
                    continue
                pool = extract_numbers(item.get("text", ""))
                if numbers:
                    ok = any(number_in(n, pool) for n in numbers)
                else:
                    ok = self._similarity(claim, sentences(item.get("text", "")) or [item.get("text", "")]) >= SIM_WITH_NUMBERS
                correct += ok
                details.append({"ref": ref, "correct": ok})
        return {"score": (correct / total) if total else None, "correct": correct, "total": total, "details": details}


def table_retrieved(requirements: list[dict], contexts: list[dict]) -> bool | None:
    """Every gold requirement's table is among the retrieved table items (see module docstring)."""
    if not requirements:
        return None
    for req in requirements:
        hit = False
        for c in contexts:
            if c.get("kind") not in ("table", "fact"):
                continue
            if c.get("company") not in (None, req["company"]):
                continue
            if c.get("table_id") == req["table_id"] and c.get("filing_year") == req["filing_year"]:
                hit = True
                break
            if req["raw"].strip("()") in (c.get("text") or ""):
                hit = True
                break
        if not hit:
            return False
    return True
