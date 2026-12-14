"""
FinSage - FAISS Vector Store (Stage 5)

Purpose
-------
Turn the per-filing embeddings into ONE searchable dense-retrieval
index, keep every FAISS id linked to its chunk, and expose search().

    data/embeddings/manifest.json
    data/embeddings/<company>/<year>/embeddings.npy + metadata.json
                    |
              faiss_store.py  (build)
                    |
    data/vectorstore/finsage.faiss     FAISS index (1,604 x 384)
    data/vectorstore/metadata.json     FAISS id -> chunk mapping

    question -> FinSageEmbedder.embed_query -> FAISS -> top-k ids
             -> metadata mapping -> relevant chunks

Index type
----------
IndexFlatIP: exact inner-product search. The vectors are L2-normalized
by embedding.py, so inner product == cosine similarity. With ~1.6k
vectors an exact search takes well under a millisecond; approximate
indexes (IVF, HNSW) would only add recall loss at this size.

FAISS id i  <->  metadata["records"][i]
Ids are assigned in manifest order (amazon/2024, amazon/2025, ...).

Filters
-------
search() accepts filters such as company="apple", fiscal_year=2025,
chunk_type="table", item="Item 8", statement_type="income_statement".
Filtering happens INSIDE FAISS with an id selector, so top_k always
returns the best k matches among the allowed chunks (no post-filter
shortfall). Later stages (hybrid retrieval, agents) decide which
filters to apply; this layer just honours them.

Staleness
---------
metadata.json stores the SHA-256 of each source chunks file. load()
warns when the embeddings were rebuilt after the index; rebuild with
`python src/vectorstore/faiss_store.py --build`.

Run from the FinSage root:

    python src/vectorstore/faiss_store.py --build
    python src/vectorstore/faiss_store.py --test
    python src/vectorstore/faiss_store.py --query "What was Microsoft's total revenue in fiscal year 2025?"
    python src/vectorstore/faiss_store.py --query "net income" --company apple --year 2025 --top-k 5

Use from code:

    from vectorstore.faiss_store import FinSageVectorStore
    store = FinSageVectorStore.load()
    results = store.search("What was Apple's net income in fiscal 2025?", top_k=5)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from embeddings.embedding import FinSageEmbedder  # noqa: E402


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = SRC_DIR.parent

EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"
MANIFEST_PATH = EMBEDDINGS_DIR / "manifest.json"

VECTORSTORE_DIR = PROJECT_ROOT / "data" / "vectorstore"
INDEX_PATH = VECTORSTORE_DIR / "finsage.faiss"
METADATA_PATH = VECTORSTORE_DIR / "metadata.json"


# ============================================================
# SETTINGS
# ============================================================

DEFAULT_TOP_K = 5

# Metadata fields that search() can filter on.
FILTER_FIELDS = ("company_id", "fiscal_year", "chunk_type", "item", "statement_type", "source_format")

TEST_QUESTIONS = [
    ("What was Apple's net income in fiscal 2025?", "apple", 2025),
    ("What was Microsoft's total revenue in fiscal year 2025?", "microsoft", 2025),
    ("How much did Amazon spend on property and equipment in 2024?", "amazon", 2024),
    ("What cybersecurity risks does Microsoft describe?", "microsoft", 2025),
]


# ============================================================
# HELPERS
# ============================================================

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json_atomic(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    os.replace(temp, path)


def write_index_atomic(index: faiss.Index, path: Path) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    faiss.write_index(index, str(temp))
    os.replace(temp, path)


# ============================================================
# BUILD
# ============================================================

def build_index() -> dict:
    """
    Combine every filing's vectors into one IndexFlatIP and save the
    index plus the FAISS id -> chunk mapping.
    """

    print()
    print("=" * 70)
    print("BUILDING FAISS INDEX")
    print("=" * 70)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run src/embeddings/embedding.py first."
        )

    manifest = load_json(MANIFEST_PATH)

    model = manifest["model"]
    dimension = manifest["dimension"]

    matrices = []
    records = []
    sources = []

    for filing in manifest["filings"]:

        vectors_path = PROJECT_ROOT / filing["vectors"]
        metadata_path = PROJECT_ROOT / filing["metadata"]

        vectors = np.load(vectors_path).astype(np.float32)
        filing_meta = load_json(metadata_path)

        # ---- consistency checks ----
        if filing_meta["model"] != model or filing_meta["dimension"] != dimension:
            raise ValueError(
                f"{metadata_path}: model {filing_meta['model']} / dim "
                f"{filing_meta['dimension']} differs from manifest ({model} / {dimension}). "
                f"Re-run embedding.py --force."
            )

        if vectors.shape != (len(filing_meta["records"]), dimension):
            raise ValueError(
                f"{vectors_path}: shape {vectors.shape} does not match "
                f"{len(filing_meta['records'])} records x {dimension}"
            )

        offset = len(records)

        for record in filing_meta["records"]:
            records.append(
                {
                    "faiss_id": offset + record["vector_index"],
                    **record,
                }
            )

        matrices.append(vectors)

        sources.append(
            {
                "company": filing["company"],
                "fiscal_year": filing["fiscal_year"],
                "vectors": filing["vectors"],
                "metadata": filing["metadata"],
                "chunks_sha256": filing_meta["chunks_sha256"],
                "count": len(filing_meta["records"]),
                "faiss_id_start": offset,
                "faiss_id_end": offset + len(filing_meta["records"]) - 1,
            }
        )

        print(
            f"[INFO] {filing['company']}/{filing['fiscal_year']}: "
            f"{vectors.shape[0]} vectors -> ids {offset}-{offset + vectors.shape[0] - 1}"
        )

    matrix = np.vstack(matrices)

    # Re-normalize defensively so inner product is exactly cosine.
    faiss.normalize_L2(matrix)

    chunk_ids = [r["chunk_id"] for r in records]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk_id across filings; the mapping would be ambiguous.")

    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)

    if index.ntotal != len(records):
        raise ValueError(f"Index holds {index.ntotal} vectors but {len(records)} records.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "index_file": INDEX_PATH.name,
        "index_type": "IndexFlatIP",
        "similarity": "cosine (inner product on L2-normalized vectors)",
        "model": model,
        "dimension": dimension,
        "query_instruction": manifest.get("query_instruction", ""),
        "total_vectors": index.ntotal,
        "sources": sources,
        "built_at": datetime.now().isoformat(),
        "records": records,
    }

    # Index first, metadata last: metadata marks the build complete.
    write_index_atomic(index, INDEX_PATH)
    write_json_atomic(METADATA_PATH, metadata)

    print()
    print(f"[SUCCESS] {index.ntotal:,} vectors x {dimension} dims")
    print(f"          {INDEX_PATH}")
    print(f"          {METADATA_PATH}")

    return metadata


# ============================================================
# STORE
# ============================================================

class FinSageVectorStore:
    """
    Dense retrieval layer: FAISS index + id -> chunk mapping.
    """

    def __init__(self, index: faiss.Index, metadata: dict, embedder: FinSageEmbedder | None = None):
        self.index = index
        self.metadata = metadata
        self.records = metadata["records"]
        self.model_name = metadata["model"]
        self._embedder = embedder

    # ---------------- loading ----------------

    @classmethod
    def load(cls, embedder: FinSageEmbedder | None = None, check_stale: bool = True) -> "FinSageVectorStore":

        if not (INDEX_PATH.exists() and METADATA_PATH.exists()):
            raise FileNotFoundError(
                f"FAISS index not found in {VECTORSTORE_DIR}. "
                f"Run: python src/vectorstore/faiss_store.py --build"
            )

        index = faiss.read_index(str(INDEX_PATH))
        metadata = load_json(METADATA_PATH)

        if index.ntotal != len(metadata["records"]):
            raise ValueError(
                f"Index has {index.ntotal} vectors but metadata has "
                f"{len(metadata['records'])} records. Rebuild with --build."
            )

        if embedder is not None and embedder.model_name != metadata["model"]:
            raise ValueError(
                f"Embedder model {embedder.model_name} does not match index model "
                f"{metadata['model']}; query vectors would be meaningless."
            )

        store = cls(index, metadata, embedder)

        if check_stale:
            store.warn_if_stale()

        return store

    def warn_if_stale(self) -> bool:
        """
        True (and a warning) if embeddings changed after the index was built.
        """

        if not MANIFEST_PATH.exists():
            return False

        manifest = load_json(MANIFEST_PATH)
        current = {}

        for filing in manifest["filings"]:
            path = PROJECT_ROOT / filing["metadata"]
            if path.exists():
                current[filing["metadata"]] = load_json(path).get("chunks_sha256")

        built = {s["metadata"]: s["chunks_sha256"] for s in self.metadata["sources"]}

        stale = current != built or manifest["model"] != self.model_name

        if stale:
            print(
                "[WARNING] Embeddings changed since the FAISS index was built. "
                "Rebuild: python src/vectorstore/faiss_store.py --build"
            )

        return stale

    @property
    def embedder(self) -> FinSageEmbedder:
        """
        Load the query embedder lazily, with the SAME model as the index.
        """

        if self._embedder is None:
            self._embedder = FinSageEmbedder(self.model_name)
        return self._embedder

    # ---------------- filtering ----------------

    def allowed_ids(self, **filters) -> np.ndarray | None:
        """
        FAISS ids whose metadata matches every filter. A filter value
        can be a single value or a list/tuple/set of values.
        Returns None when no filters are given.

        Accepted keys: company / company_id, year / fiscal_year,
        chunk_type, item, statement_type, source_format.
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

        ids = [
            record["faiss_id"]
            for record in self.records
            if all(record.get(field) in values for field, values in active.items())
        ]

        return np.array(ids, dtype=np.int64)

    # ---------------- search ----------------

    def search_vector(
        self,
        query_vector: np.ndarray,
        top_k: int = DEFAULT_TOP_K,
        **filters,
    ) -> list[dict]:
        """
        Search with an already-embedded, normalized query vector.
        """

        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)

        if query.shape[1] != self.index.d:
            raise ValueError(f"Query has {query.shape[1]} dims; index expects {self.index.d}.")

        faiss.normalize_L2(query)

        allowed = self.allowed_ids(**filters)

        if allowed is not None and allowed.size == 0:
            return []

        k = min(top_k, self.index.ntotal if allowed is None else allowed.size)

        if allowed is None:
            scores, ids = self.index.search(query, k)
        else:
            selector = faiss.IDSelectorBatch(allowed)
            params = faiss.SearchParameters(sel=selector)
            scores, ids = self.index.search(query, k, params=params)

        results = []

        for rank, (score, faiss_id) in enumerate(zip(scores[0], ids[0]), start=1):

            if faiss_id < 0:   # fewer matches than k
                continue

            record = self.records[int(faiss_id)]

            results.append(
                {
                    "rank": rank,
                    "score": round(float(score), 4),
                    "faiss_id": int(faiss_id),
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
                    "pages": record.get("pages", []),
                    "source_file": record.get("source_file"),
                    "content": record.get("content"),
                    "text": record.get("text"),
                }
            )

        return results

    def search(self, query: str, top_k: int = DEFAULT_TOP_K, **filters) -> list[dict]:
        """
        Embed the question (with the model's query instruction) and
        return the top_k most similar chunks.

            store.search("What was Apple's net income?", top_k=5,
                         company="apple", year=2025)
        """

        return self.search_vector(self.embedder.embed_query(query), top_k, **filters)

    def get_chunk(self, chunk_id: str) -> dict | None:
        for record in self.records:
            if record["chunk_id"] == chunk_id:
                return record
        return None


# Module-level convenience: search(query, top_k) as in the design.
_STORE: list[FinSageVectorStore] = []


def search(query: str, top_k: int = DEFAULT_TOP_K, **filters) -> list[dict]:
    if not _STORE:
        _STORE.append(FinSageVectorStore.load())
    return _STORE[0].search(query, top_k, **filters)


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

        print(f"  {r['rank']}. {r['score']:.3f}  {flag}{label:<16}{where:<8} {r['chunk_type']:<5} {r['chunk_id']}")
        print(f"        {what[:90]}")

    if not results:
        print("  (no results)")

    return correct


# ============================================================
# VERIFICATION
# ============================================================

def run_tests(store: FinSageVectorStore) -> bool:
    """
    1. Every stored vector finds itself first (index <-> metadata aligned).
    2. FAISS results equal a brute-force NumPy search (same ids, scores).
    3. Test questions land on the right company/year in the top 3.
    4. Filters return only matching chunks.
    """

    print()
    print("=" * 70)
    print("FAISS VERIFICATION")
    print("=" * 70)

    ok = True

    # ---- 1. self-retrieval on a sample of stored vectors ----
    all_vectors = store.index.reconstruct_n(0, store.index.ntotal)

    sample = np.linspace(0, store.index.ntotal - 1, 50, dtype=int)
    misses = 0

    for faiss_id in sample:
        top = store.search_vector(all_vectors[faiss_id], top_k=1)[0]
        # Identical duplicate texts may tie; accept an equal score.
        if top["faiss_id"] != faiss_id and top["score"] < 0.9999:
            misses += 1

    print(f"[CHECK] Self-retrieval on 50 stored vectors: {50 - misses}/50")
    ok &= misses == 0

    # ---- 2 & 3. questions vs brute force ----
    hits = 0
    identical = 0

    for question, company, year in TEST_QUESTIONS:

        query_vector = store.embedder.embed_query(question)

        results = store.search_vector(query_vector, top_k=3)

        brute_scores = all_vectors @ query_vector
        brute_top = np.argsort(-brute_scores)[:3]

        same = [r["faiss_id"] for r in results] == [int(i) for i in brute_top]
        identical += same

        hits += print_results(question, results, (company, year))

    print()
    print(f"[CHECK] FAISS top-3 identical to brute-force NumPy: {identical}/{len(TEST_QUESTIONS)}")
    print(f"[CHECK] Right company/year in top 3: {hits}/{len(TEST_QUESTIONS)}")
    ok &= identical == len(TEST_QUESTIONS)

    # ---- 4. filters ----
    question = "What was Apple's net income in fiscal 2025?"
    filtered = store.search(question, top_k=5, company="apple", year=2025)

    filter_ok = bool(filtered) and all(
        (r["company_id"], r["fiscal_year"]) == ("apple", 2025) for r in filtered
    )

    print_results(question + "   [filters: company=apple, year=2025]", filtered, ("apple", 2025))

    tables = store.search(question, top_k=5, company="apple", year=2025, chunk_type="table")
    filter_ok &= bool(tables) and all(r["chunk_type"] == "table" for r in tables)

    print_results(question + "   [filters: + chunk_type=table]", tables, ("apple", 2025))

    print()
    print(f"[CHECK] Filters respected: {'yes' if filter_ok else 'NO'}")
    ok &= filter_ok

    # ---- speed ----
    query_vector = store.embedder.embed_query(TEST_QUESTIONS[0][0])
    started = time.perf_counter()
    for _ in range(100):
        store.search_vector(query_vector, top_k=5)
    per_query_ms = (time.perf_counter() - started) * 10

    print(f"[INFO]  FAISS search time: {per_query_ms:.2f} ms per query (excluding embedding)")

    print()
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")

    return ok


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="FinSage FAISS vector store")
    parser.add_argument("--build", action="store_true", help="build the index from data/embeddings")
    parser.add_argument("--test", action="store_true", help="verify the index")
    parser.add_argument("--query", help="search the index")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--company", help="filter, e.g. apple")
    parser.add_argument("--year", type=int, help="filter, e.g. 2025")
    parser.add_argument("--chunk-type", choices=["text", "table"], help="filter")
    parser.add_argument("--item", help='filter, e.g. "Item 7"')
    args = parser.parse_args()

    # Default action: build then test.
    if not (args.build or args.test or args.query):
        args.build = args.test = True

    print()
    print("=" * 70)
    print("FinSage - FAISS VECTOR STORE")
    print("=" * 70)

    if args.build:
        build_index()

    store = FinSageVectorStore.load()

    print()
    print(f"[INFO] Index: {store.index.ntotal:,} vectors x {store.index.d} dims ({store.metadata['index_type']})")
    print(f"[INFO] Model: {store.model_name}")

    if args.query:
        results = store.search(
            args.query,
            top_k=args.top_k,
            company=args.company,
            year=args.year,
            chunk_type=args.chunk_type,
            item=args.item,
        )
        print_results(args.query, results)

        if results:
            print("\nTop result content:")
            print(results[0]["content"][:800])

    if args.test:
        if not run_tests(store):
            sys.exit(1)


if __name__ == "__main__":
    main()
