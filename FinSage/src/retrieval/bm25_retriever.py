"""
FinSage - BM25 Keyword Retriever (Stage 7)

Purpose
-------
Keyword search over the same 1,604 chunks that FAISS indexes. FAISS
finds similar MEANING; BM25 finds matching TERMS, which matters for
financial questions full of exact words and numbers:

    "net income", "operating income", "Item 8", "2025", "416,161", "12.4%"

    data/processed/<company>/<year>/chunks.json
                    |
            financial tokenizer
                    |
              BM25 index  ->  data/bm25/bm25_index.pkl
                    |
    question -> tokens (+ synonyms) -> scores -> top-k chunks

Results use the SAME format and filters as faiss_store.search(), and
the same chunk_id, so hybrid retrieval (Stage 9) can fuse the two
ranked lists directly (e.g. reciprocal rank fusion).

Financial tokenizer
-------------------
- lowercase; possessives removed ("microsoft's" -> "microsoft")
- numbers keep their value: "416,161" -> "416161", "$1.2" -> "1.2",
  "12.4%" -> "12.4" and "12.4%"; years stay "2025"
- English stop words removed ("what", "was", "the" ...) but finance
  words kept ("net", "total", "income")
- light plural folding ("revenues" -> "revenue", "liabilities" -> "liability")
- adjacent-word phrases indexed as bigrams ("net_income",
  "operating_income", "property_equipment") so phrases outrank
  scattered words

Query expansion
---------------
Filings name the same concept differently: Apple and Amazon report
"net sales", Microsoft reports "revenue"; "capex" appears in no filing
as such. A small finance synonym map adds those terms to the query at
a lower weight (SYNONYM_WEIGHT) so they help without dominating.

What is indexed
---------------
Each chunk's "text" field: the context header (company, fiscal year,
Item, statement type) + content. The header lets "Microsoft 2025"
narrow keyword matches; filters narrow them exactly.

The index is rebuilt automatically when any chunks.json changes
(SHA-256 check), or on demand with --build.

Run from the FinSage root:

    python src/retrieval/bm25_retriever.py              # build + tests
    python src/retrieval/bm25_retriever.py --query "What was Microsoft's total revenue in fiscal year 2025?"
    python src/retrieval/bm25_retriever.py --query "net income" --company apple --year 2025

Use from code:

    from retrieval.bm25_retriever import BM25Retriever
    bm25 = BM25Retriever.load()
    results = bm25.search("What was Apple's net income in fiscal 2025?", top_k=5)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

BM25_DIR = PROJECT_ROOT / "data" / "bm25"
INDEX_PATH = BM25_DIR / "bm25_index.pkl"

INDEX_VERSION = 1  # bump when tokenizer / scoring changes


# ============================================================
# BM25 SETTINGS
# ============================================================

K1 = 1.5          # term-frequency saturation
B = 0.75          # document-length normalization

BIGRAM_WEIGHT = 1.0      # weight of phrase tokens in the query
SYNONYM_WEIGHT = 0.5     # weight of expansion terms in the query

DEFAULT_TOP_K = 5

FILTER_FIELDS = ("company_id", "fiscal_year", "chunk_type", "item", "statement_type", "source_format")


# ============================================================
# TOKENIZER
# ============================================================

STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    yours yourself yourselves describe described tell show give much many did does
    """.split()
)

# Words that must survive stop-word removal in finance.
KEEP_WORDS = frozenset({"net", "total", "income", "loss", "gross", "per", "share", "not"})

TOKEN_RE = re.compile(
    r"\$?\(?\d[\d,]*(?:\.\d+)?%?\)?"     # numbers: 416,161  (1,234)  12.4%  $3.65
    r"|[a-z][a-z0-9]*(?:[-'’][a-z0-9]+)*"  # words: pay-as-you-go, company's
)

# Concept synonyms used for query expansion (phrases use "_").
FINANCIAL_SYNONYMS: dict[str, list[str]] = {
    "revenue": ["net_sale", "sale", "total_revenue"],
    "total_revenue": ["total_net_sale", "net_sale", "revenue"],
    "sale": ["revenue"],
    "net_sale": ["revenue", "total_revenue"],
    "net_income": ["net_earning", "net_income_loss", "profit"],
    "profit": ["net_income", "income"],
    "earning": ["income", "net_income"],
    "eps": ["earning_per", "per_share", "diluted"],
    "capex": ["purchase_property", "property_equipment", "capital_expenditure"],
    "capital_expenditure": ["purchase_property", "property_equipment", "capex"],
    "spend": ["purchase", "expense", "expenditure"],
    "spent": ["purchase", "expense", "expenditure"],
    "cost": ["expense"],
    "expense": ["cost"],
    "r&d": ["research_development"],
    "rd": ["research_development"],
    "research": ["research_development"],
    "margin": ["gross_margin", "operating_margin"],
    "cash_flow": ["operating_activity", "cash_generated", "net_cash"],
    "debt": ["borrowing", "note", "term_debt", "long-term_debt"],
    "buyback": ["repurchase", "share_repurchase"],
    "repurchase": ["buyback"],
    "dividend": ["dividend_declared", "dividends_paid"],
    "headcount": ["employee"],
    "employee": ["headcount", "full-time"],
    "tax": ["provision_income", "income_tax"],
    "cybersecurity": ["cyberattack", "security", "breach"],
    "risk": ["risk_factor"],
    "segment": ["segment_result", "operating_segment"],
    "cloud": ["azure", "aws", "microsoft_cloud"],
}


def fold_plural(word: str) -> str:
    """
    Light, predictable plural folding (no stemming library needed).
    """

    if len(word) <= 3 or not word.isalpha():
        return word

    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"            # liabilities -> liability

    if word.endswith(("sses", "ss", "us", "is", "ous")):
        return word                        # business, status, basis, various

    if word.endswith("es") and word[:-2].endswith(("ch", "sh", "x")):
        return word[:-2]                   # taxes -> tax, purchases kept below

    if word.endswith("s"):
        return word[:-1]                   # revenues -> revenue, sales -> sale

    return word


def normalize_token(raw: str) -> list[str]:
    """
    One raw regex match -> zero or more index tokens.
    """

    token = raw.lower().replace("’", "'")

    # ---- numbers ----
    if token[:1].isdigit() or token[:1] in "$(":
        is_percent = token.endswith("%") or token.endswith("%)")
        number = re.sub(r"[^\d.]", "", token).rstrip(".")
        if not number:
            return []
        if is_percent:
            return [number, number + "%"]
        return [number]

    # ---- words ----
    if token.endswith("'s"):
        token = token[:-2]
    token = token.replace("'", "")

    if token in STOP_WORDS and token not in KEEP_WORDS:
        return []

    if len(token) == 1:
        return []

    return [fold_plural(token)]


def tokenize(text: str, with_bigrams: bool = True) -> list[str]:
    """
    Text -> unigram tokens (+ "a_b" bigrams of adjacent kept words).

        "What was Microsoft's total revenue in fiscal year 2025?"
        -> ["microsoft", "total", "revenue", "fiscal", "year", "2025",
            "microsoft_total", "total_revenue", "revenue_fiscal", ...]
    """

    unigrams: list[str] = []

    for match in TOKEN_RE.finditer(text.lower()):
        unigrams.extend(normalize_token(match.group(0)))

    if not with_bigrams:
        return unigrams

    words = [t for t in unigrams if t[:1].isalpha()]
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]

    return unigrams + bigrams


def expand_query(tokens: list[str]) -> dict[str, float]:
    """
    Query tokens -> {token: weight}, adding finance synonyms at
    SYNONYM_WEIGHT (never lowering a term already in the query).
    """

    weights: dict[str, float] = {}

    for token in tokens:
        weight = BIGRAM_WEIGHT if "_" in token else 1.0
        weights[token] = max(weights.get(token, 0.0), weight)

    for token in list(weights):
        for synonym in FINANCIAL_SYNONYMS.get(token, []):
            if synonym not in weights:
                weights[synonym] = SYNONYM_WEIGHT

    return weights


# ============================================================
# BUILD
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_chunk_files() -> list[Path]:
    """
    Same chunk files embedding.py uses (HTML filings; *_pdf too if present).
    """

    return sorted(PROCESSED_DIR.glob("*/*/chunks*.json"))


def source_fingerprint(files: list[Path]) -> dict[str, str]:
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in files}


RECORD_FIELDS = [
    "chunk_id", "company", "company_id", "fiscal_year", "document_type",
    "source_file", "source_format", "chunk_type", "section", "item",
    "statement_type", "table_id", "table_title", "period_years", "pages",
]


def build_index() -> dict:
    """
    Tokenize every chunk and build BM25 postings.
    """

    print()
    print("=" * 70)
    print("BUILDING BM25 INDEX")
    print("=" * 70)

    files = find_chunk_files()

    if not files:
        raise FileNotFoundError(
            f"No chunks.json under {PROCESSED_DIR}. Run src/processing/chunker.py first."
        )

    records = []
    doc_lengths = []
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for path in files:

        with path.open("r", encoding="utf-8") as file:
            chunks = json.load(file)["chunks"]

        for chunk in chunks:

            doc_id = len(records)

            record = {"bm25_id": doc_id}
            for field in RECORD_FIELDS:
                record[field] = chunk.get(field)
            record["content"] = chunk["content"]
            record["text"] = chunk["text"]

            records.append(record)

            counts = Counter(tokenize(chunk["text"]))
            doc_lengths.append(sum(counts.values()))

            for term, tf in counts.items():
                postings[term].append((doc_id, tf))

        print(f"[INFO] {path.relative_to(PROJECT_ROOT)}: {len(chunks)} chunks")

    chunk_ids = [r["chunk_id"] for r in records]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk_id values across chunk files.")

    n_docs = len(records)

    # Compact postings: term -> (doc ids array, tf array, idf)
    index: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for term, plist in postings.items():
        df = len(plist)
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        index[term] = (
            np.fromiter((d for d, _ in plist), dtype=np.int32, count=df),
            np.fromiter((t for _, t in plist), dtype=np.float32, count=df),
            idf,
        )

    data = {
        "version": INDEX_VERSION,
        "k1": K1,
        "b": B,
        "n_docs": n_docs,
        "avg_doc_length": float(np.mean(doc_lengths)),
        "doc_lengths": np.asarray(doc_lengths, dtype=np.float32),
        "index": index,
        "records": records,
        "sources": source_fingerprint(files),
        "built_at": datetime.now().isoformat(),
    }

    BM25_DIR.mkdir(parents=True, exist_ok=True)

    temp = INDEX_PATH.with_suffix(".tmp")
    with temp.open("wb") as file:
        pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp, INDEX_PATH)

    print()
    print(f"[SUCCESS] {n_docs:,} chunks, {len(index):,} terms, "
          f"avg {data['avg_doc_length']:.0f} tokens per chunk")
    print(f"          {INDEX_PATH}")

    return data


# ============================================================
# RETRIEVER
# ============================================================

class BM25Retriever:
    """
    BM25 (Okapi) keyword search with finance-aware tokenization,
    query expansion and metadata filters.
    """

    def __init__(self, data: dict):
        self.data = data
        self.records = data["records"]
        self.index = data["index"]
        self.n_docs = data["n_docs"]
        self.avg_doc_length = data["avg_doc_length"]
        self.k1 = data["k1"]
        self.b = data["b"]

        # Precompute per-document length normalization.
        self.length_norm = self.k1 * (
            1 - self.b + self.b * data["doc_lengths"] / self.avg_doc_length
        )

        self._chunk_lookup = {r["chunk_id"]: r for r in self.records}

    # ---------------- loading ----------------

    @classmethod
    def load(cls, rebuild_if_stale: bool = True) -> "BM25Retriever":
        """
        Load the saved index; rebuild when missing, outdated, or the
        chunks changed since it was built.
        """

        data = None

        if INDEX_PATH.exists():
            with INDEX_PATH.open("rb") as file:
                data = pickle.load(file)

        needs_build = (
            data is None
            or data.get("version") != INDEX_VERSION
            or (rebuild_if_stale and data.get("sources") != source_fingerprint(find_chunk_files()))
        )

        if needs_build:
            if data is not None:
                print("[INFO] Chunks or tokenizer changed; rebuilding BM25 index.")
            data = build_index()

        return cls(data)

    # ---------------- filtering ----------------

    def allowed_mask(self, **filters) -> np.ndarray | None:
        """
        Boolean mask of chunks matching every filter (same filter names
        as FinSageVectorStore: company, year, chunk_type, item,
        statement_type, source_format). None when no filters.
        """

        aliases = {"company": "company_id", "year": "fiscal_year"}
        active = {}

        for key, value in filters.items():

            if value is None:
                continue

            field = aliases.get(key, key)

            if field not in FILTER_FIELDS:
                raise ValueError(f"Unknown filter '{key}'. Use: {', '.join(FILTER_FIELDS)}")

            values = set(value) if isinstance(value, (list, tuple, set)) else {value}

            if field == "company_id":
                values = {str(v).lower() for v in values}
            elif field == "fiscal_year":
                values = {int(v) for v in values}

            active[field] = values

        if not active:
            return None

        return np.array(
            [all(r.get(f) in v for f, v in active.items()) for r in self.records],
            dtype=bool,
        )

    # ---------------- scoring ----------------

    def score(self, query: str, expand: bool = True) -> tuple[np.ndarray, dict[str, float]]:
        """
        BM25 score of every chunk for the query.

            score(d) = sum_t  w_t * idf_t * tf(t,d) * (k1 + 1)
                                   / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
        """

        tokens = tokenize(query)
        weights = expand_query(tokens) if expand else {t: 1.0 for t in tokens}

        scores = np.zeros(self.n_docs, dtype=np.float32)

        for term, weight in weights.items():

            posting = self.index.get(term)

            if posting is None:
                continue

            doc_ids, tfs, idf = posting

            scores[doc_ids] += (
                weight * idf * tfs * (self.k1 + 1)
                / (tfs + self.length_norm[doc_ids])
            )

        return scores, weights

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        expand: bool = True,
        **filters,
    ) -> list[dict]:
        """
        Top-k chunks for the query. Same result keys as
        faiss_store.FinSageVectorStore.search(), plus "matched_terms".
        """

        scores, weights = self.score(query, expand=expand)

        mask = self.allowed_mask(**filters)

        if mask is not None:
            scores = np.where(mask, scores, -1.0)

        # Only chunks that matched at least one term.
        candidates = np.flatnonzero(scores > 0)

        if candidates.size == 0:
            return []

        k = min(top_k, candidates.size)
        top = candidates[np.argpartition(-scores[candidates], k - 1)[:k]]
        top = top[np.argsort(-scores[top], kind="stable")]

        query_terms = set(weights)
        results = []

        for rank, doc_id in enumerate(top, start=1):

            record = self.records[int(doc_id)]

            results.append(
                {
                    "rank": rank,
                    "score": round(float(scores[doc_id]), 4),
                    "bm25_id": int(doc_id),
                    "chunk_id": record["chunk_id"],
                    "company": record.get("company"),
                    "company_id": record.get("company_id"),
                    "fiscal_year": record.get("fiscal_year"),
                    "chunk_type": record.get("chunk_type"),
                    "item": record.get("item"),
                    "section": record.get("section"),
                    "statement_type": record.get("statement_type"),
                    "table_id": record.get("table_id"),
                    "table_title": record.get("table_title"),
                    "pages": record.get("pages") or [],
                    "source_file": record.get("source_file"),
                    "content": record.get("content"),
                    "text": record.get("text"),
                    "matched_terms": self.matched_terms(int(doc_id), query_terms),
                }
            )

        return results

    def matched_terms(self, doc_id: int, terms: set[str]) -> list[str]:
        """
        Query terms present in a chunk (explains why it ranked).
        """

        doc_terms = set(tokenize(self.records[doc_id]["text"]))
        return sorted(terms & doc_terms, key=lambda t: (-("_" in t), t))

    def get_chunk(self, chunk_id: str) -> dict | None:
        return self._chunk_lookup.get(chunk_id)


# Module-level convenience: search(query, top_k).
_RETRIEVER: list[BM25Retriever] = []


def search(query: str, top_k: int = DEFAULT_TOP_K, **filters) -> list[dict]:
    if not _RETRIEVER:
        _RETRIEVER.append(BM25Retriever.load())
    return _RETRIEVER[0].search(query, top_k, **filters)


# ============================================================
# OUTPUT
# ============================================================

def print_results(question: str, results: list[dict], expected: tuple[str, int] | None = None) -> bool:

    print(f"\nQ: {question}")

    correct = False

    for r in results:

        match = expected is not None and (r["company_id"], r["fiscal_year"]) == expected
        correct = correct or match

        label = f"{(r['company_id'] or '').title()} {r['fiscal_year']}"
        where = r["item"] or "-"
        what = r["table_title"] if r["chunk_type"] == "table" and r["table_title"] else (r["section"] or "")
        flag = "OK " if match else ("   " if expected else "")

        print(f"  {r['rank']}. {r['score']:7.2f}  {flag}{label:<16}{where:<8} {r['chunk_type']:<5} {r['chunk_id']}")
        print(f"           {what[:80]}")
        print(f"           terms: {', '.join(r['matched_terms'][:8])}")

    if not results:
        print("  (no results)")

    return correct


# ============================================================
# TESTS
# ============================================================

TEST_QUESTIONS = [
    ("What was Apple's net income in fiscal 2025?", "apple", 2025),
    ("What was Microsoft's total revenue in fiscal year 2025?", "microsoft", 2025),
    ("How much did Amazon spend on property and equipment in 2024?", "amazon", 2024),
    ("What cybersecurity risks does Microsoft describe?", "microsoft", 2025),
]


def run_tests(retriever: BM25Retriever) -> bool:
    """
    1. Tokenizer behaves as designed on financial text.
    2. Test questions hit the right company/year in the top 3.
    3. Exact numbers are found (BM25's strength over FAISS).
    4. Filters are respected.
    5. Where the income statement ranks for the net-income question
       (FAISS ranked it #24 within Apple 2025).
    """

    print()
    print("=" * 70)
    print("BM25 VERIFICATION")
    print("=" * 70)

    ok = True

    # ---- 1. tokenizer ----
    cases = {
        "Microsoft's total revenues": {"microsoft", "total", "revenue", "total_revenue"},
        "Net sales of $416,161 million": {"net", "sale", "416161", "net_sale"},
        "margin of 46.9%": {"margin", "46.9", "46.9%"},
        "(1,234)": {"1234"},
    }
    for text, expected in cases.items():
        got = set(tokenize(text))
        passed = expected <= got
        ok &= passed
        print(f"[CHECK] tokenize({text!r}) contains {sorted(expected)}: {'yes' if passed else 'NO -> ' + str(sorted(got))}")

    # ---- 2. questions ----
    hits = 0
    for question, company, year in TEST_QUESTIONS:
        hits += print_results(question, retriever.search(question, top_k=3), (company, year))

    print()
    print(f"[CHECK] Right company/year in top 3: {hits}/{len(TEST_QUESTIONS)}")
    ok &= hits >= 3

    # ---- 3. exact number lookup ----
    # 416,161 = Apple FY2025 total net sales. It is repeated in several
    # Apple 2025 tables (income statement, segments, geography,
    # products), so every top hit should contain it.
    number_results = retriever.search("416,161", top_k=10)
    number_ok = bool(number_results) and all(
        r["company_id"] == "apple" and "416161" in r["matched_terms"]
        for r in number_results[:3]
    )
    print_results("416,161   [exact number: Apple FY2025 total net sales]", number_results[:3])
    statement_rank = [r["rank"] for r in number_results if r["statement_type"] == "income_statement"]
    print(f"\n[CHECK] Top 3 all contain the exact number: {'yes' if number_ok else 'NO'}"
          f"   (income statement at rank {statement_rank[:1] or 'not in top 10'})")
    ok &= number_ok

    # ---- 4. filters ----
    question = "What was Apple's net income in fiscal 2025?"
    filtered = retriever.search(question, top_k=5, company="apple", year=2025, chunk_type="table")
    filter_ok = bool(filtered) and all(
        r["company_id"] == "apple" and r["fiscal_year"] == 2025 and r["chunk_type"] == "table"
        for r in filtered
    )
    print_results(question + "   [filters: apple, 2025, table]", filtered, ("apple", 2025))
    print(f"\n[CHECK] Filters respected: {'yes' if filter_ok else 'NO'}")
    ok &= filter_ok

    # ---- 5. income statement rank ----
    ranked = retriever.search(question, top_k=100, company="apple", year=2025)
    ranks = [r["rank"] for r in ranked if r["statement_type"] == "income_statement"]
    print(f"[INFO]  Apple 2025 income statement rank for the net-income question: "
          f"{ranks[:3] or 'not in top 100'} (FAISS: 24)")

    # ---- speed ----
    started = time.perf_counter()
    for _ in range(50):
        retriever.search(TEST_QUESTIONS[1][0], top_k=5)
    print(f"[INFO]  BM25 search time: {(time.perf_counter() - started) * 20:.2f} ms per query")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")

    return ok


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="FinSage BM25 keyword retriever")
    parser.add_argument("--build", action="store_true", help="rebuild the index")
    parser.add_argument("--test", action="store_true", help="run verification")
    parser.add_argument("--query", help="search the index")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--company", help="filter, e.g. apple")
    parser.add_argument("--year", type=int, help="filter, e.g. 2025")
    parser.add_argument("--chunk-type", choices=["text", "table"], help="filter")
    parser.add_argument("--item", help='filter, e.g. "Item 7"')
    parser.add_argument("--no-expand", action="store_true", help="disable synonym expansion")
    args = parser.parse_args()

    if not (args.build or args.test or args.query):
        args.build = args.test = True

    print()
    print("=" * 70)
    print("FinSage - BM25 KEYWORD RETRIEVER")
    print("=" * 70)

    if args.build:
        build_index()

    retriever = BM25Retriever.load()

    print()
    print(f"[INFO] Index: {retriever.n_docs:,} chunks, {len(retriever.index):,} terms")

    if args.query:
        results = retriever.search(
            args.query,
            top_k=args.top_k,
            expand=not args.no_expand,
            company=args.company,
            year=args.year,
            chunk_type=args.chunk_type,
            item=args.item,
        )
        print_results(args.query, results)

        if results:
            print("\nTop result content:")
            print(results[0]["content"][:800])

    if args.test and not run_tests(retriever):
        sys.exit(1)


if __name__ == "__main__":
    main()
