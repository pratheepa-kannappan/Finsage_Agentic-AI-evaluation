"""
FinSage - Chunk Embeddings (Stage 4)

Purpose
-------
Convert every retrieval chunk into a dense vector with a LOCAL
sentence-transformer model (no API cost), and keep each vector linked
to its chunk so later stages know exactly where a match came from.

    data/processed/<company>/<year>/chunks.json
                    |
             read chunk "text"
                    |
          local embedding model (BGE)
                    |
    data/embeddings/<company>/<year>/embeddings.npy   vectors (float32)
    data/embeddings/<company>/<year>/metadata.json    vector index -> chunk
    data/embeddings/manifest.json                     model + totals for FAISS

Row i of embeddings.npy  <->  metadata.json["records"][i]

Each record keeps chunk_id, company, fiscal_year, chunk_type, section,
item, statement type, table id, pages, the embedded "text" and the
original "content" for citations.

Model
-----
Default: BAAI/bge-small-en-v1.5   384 dims, 512-token limit, fast on CPU
Option : BAAI/bge-base-en-v1.5    768 dims, slightly better, ~3x slower

Chunks were sized by chunker.py to stay under 512 tokens; this script
counts real tokens with the model's tokenizer and reports any chunk
that would be truncated.

Vectors are L2-normalized, so inner product = cosine similarity. That
is what the FAISS index (src/vectorstore) will use.

Queries vs documents
-------------------
BGE retrieval expects queries to carry an instruction prefix, while
documents are embedded as-is. Use FinSageEmbedder.embed_query() for
questions so query vectors match how the index was built.

Caching
-------
A filing is skipped when its chunks file and the model are unchanged
(SHA-256 of chunks.json is stored in metadata.json). Use --force to
rebuild.

Run from the FinSage root:

    python src/embeddings/embedding.py
    python src/embeddings/embedding.py --model BAAI/bge-base-en-v1.5
    python src/embeddings/embedding.py --force
    python src/embeddings/embedding.py --test      # verify retrieval
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"

MANIFEST_PATH = EMBEDDINGS_DIR / "manifest.json"


# ============================================================
# SETTINGS
# ============================================================

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULT_BATCH_SIZE = 16

# BGE v1.5 query instruction for retrieval.
QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
}

# Chunk fields copied into metadata (in this order).
METADATA_FIELDS = [
    "chunk_id",
    "company",
    "company_id",
    "fiscal_year",
    "document_type",
    "source_file",
    "source_format",
    "chunk_type",
    "section",
    "item",
    "statement_type",
    "table_id",
    "table_part",
    "table_parts",
    "table_title",
    "period_years",
    "pages",
    "paragraph_ids",
    "word_count",
]

TEST_QUESTIONS = [
    ("What was Apple's net income in fiscal 2025?", "apple", 2025),
    ("What was Microsoft's total revenue in fiscal year 2025?", "microsoft", 2025),
    ("How much did Amazon spend on property and equipment in 2024?", "amazon", 2024),
    ("What cybersecurity risks does Microsoft describe?", "microsoft", 2025),
]


# ============================================================
# EMBEDDER
# ============================================================

class FinSageEmbedder:
    """
    Thin wrapper around a sentence-transformers model.

    Later stages (FAISS, retrieval) import this class so documents and
    queries are always embedded the same way:

        from embeddings.embedding import FinSageEmbedder
        embedder = FinSageEmbedder()                # default model
        query_vector = embedder.embed_query("What was Apple's revenue?")
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        # Imported here so the module loads fast for metadata-only use.
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, os.cpu_count() or 1))

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.batch_size = batch_size

        print(f"[INFO] Loading model: {model_name} ({self.device})")

        self.model = SentenceTransformer(model_name, device=self.device)

        self.dimension = self.model.get_embedding_dimension()
        self.max_tokens = self.model.max_seq_length
        self.query_instruction = QUERY_INSTRUCTIONS.get(model_name, "")

        print(f"[INFO] Dimension: {self.dimension}   Max tokens: {self.max_tokens}")

    def embed_documents(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """
        Embed chunk texts. Returns float32 array (n, dimension),
        L2-normalized.
        """

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        return vectors.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed one question with the model's query instruction.
        Returns float32 array (dimension,).

        Cached per query text: hybrid retrieval and evaluations embed the
        same question several times (original + configurations).
        """

        cache = self.__dict__.setdefault("_query_cache", {})

        if query not in cache:
            vector = self.model.encode(
                [self.query_instruction + query],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            if len(cache) >= 4096:
                cache.clear()
            cache[query] = vector[0].astype(np.float32)

        return cache[query].copy()

    def count_tokens(self, texts: list[str]) -> list[int]:
        tokenizer = self.model.tokenizer
        return [len(tokenizer(text, add_special_tokens=True)["input_ids"]) for text in texts]


# ============================================================
# FILE HELPERS
# ============================================================

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path: Path, data: dict) -> None:
    """
    Write to a temp file then rename, so an interrupted run never
    leaves a half-written file behind.
    """

    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    os.replace(temp, path)


def save_npy_atomic(path: Path, array: np.ndarray) -> None:
    temp = path.with_name(path.stem + ".tmp.npy")
    np.save(temp, array)
    os.replace(temp, path)


def find_chunk_files() -> list[Path]:
    """
    data/processed/<company>/<year>/chunks.json (and chunks_pdf.json)
    """

    return sorted(PROCESSED_DIR.glob("*/*/chunks*.json"))


def output_names(chunks_path: Path) -> tuple[str, str]:
    """
    chunks.json -> (embeddings.npy, metadata.json)
    chunks_pdf.json -> (embeddings_pdf.npy, metadata_pdf.json)
    """

    suffix = chunks_path.stem.replace("chunks", "", 1)
    return f"embeddings{suffix}.npy", f"metadata{suffix}.json"


def is_up_to_date(metadata_path: Path, vectors_path: Path, chunks_hash: str, model_name: str) -> bool:

    if not (metadata_path.exists() and vectors_path.exists()):
        return False

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)
    except (OSError, json.JSONDecodeError):
        return False

    return (
        existing.get("chunks_sha256") == chunks_hash
        and existing.get("model") == model_name
    )


# ============================================================
# EMBED ONE FILING
# ============================================================

def embed_filing(
    chunks_path: Path,
    embedder: FinSageEmbedder | None,
    model_name: str,
    force: bool,
    get_embedder,
) -> dict:
    """
    Embed one chunks file. Returns a summary dict for the manifest.
    """

    company = chunks_path.parent.parent.name
    year = chunks_path.parent.name

    output_dir = EMBEDDINGS_DIR / company / year
    vectors_name, metadata_name = output_names(chunks_path)
    vectors_path = output_dir / vectors_name
    metadata_path = output_dir / metadata_name

    chunks_hash = sha256_file(chunks_path)

    print()
    print("=" * 70)
    print(f"EMBEDDING: {company.upper()} {year}  ({chunks_path.name})")
    print("=" * 70)

    if not force and is_up_to_date(metadata_path, vectors_path, chunks_hash, model_name):

        with metadata_path.open("r", encoding="utf-8") as file:
            existing = json.load(file)

        print(f"[SKIP] Up to date ({existing['count']} vectors). Use --force to rebuild.")

        return {
            "company": company,
            "fiscal_year": int(year) if year.isdigit() else year,
            "vectors": str(vectors_path.relative_to(PROJECT_ROOT)),
            "metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
            "count": existing["count"],
            "dimension": existing["dimension"],
            "truncated_chunks": len(existing.get("truncated_chunk_ids", [])),
            "seconds": 0.0,
            "status": "cached",
        }

    with chunks_path.open("r", encoding="utf-8") as file:
        chunks_doc = json.load(file)

    chunks = chunks_doc.get("chunks", [])

    if not chunks:
        raise ValueError(f"No chunks in {chunks_path}")

    embedder = get_embedder()

    texts = [chunk["text"] for chunk in chunks]

    # ---- real token counts (detect truncation) ----
    token_counts = embedder.count_tokens(texts)
    truncated = [
        chunk["chunk_id"]
        for chunk, count in zip(chunks, token_counts)
        if count > embedder.max_tokens
    ]

    if truncated:
        print(
            f"[WARNING] {len(truncated)} chunk(s) exceed {embedder.max_tokens} tokens "
            f"and will be truncated: {truncated[:5]}"
        )

    print(f"[INFO] Chunks: {len(chunks)}   Max tokens: {max(token_counts)}")

    # ---- embed ----
    started = time.time()
    vectors = embedder.embed_documents(texts)
    seconds = time.time() - started

    verify_vectors(vectors, len(chunks), embedder.dimension)

    # ---- metadata: vector index -> chunk ----
    records = []

    for index, (chunk, tokens) in enumerate(zip(chunks, token_counts)):

        record = {"vector_index": index}

        for field in METADATA_FIELDS:
            if field in chunk:
                record[field] = chunk[field]

        record["token_count"] = tokens
        record["text"] = chunk["text"]          # what was embedded
        record["content"] = chunk["content"]    # original text for citations

        records.append(record)

    chunk_ids = [r["chunk_id"] for r in records]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk_id values; vectors would be ambiguous.")

    metadata = {
        "model": embedder.model_name,
        "dimension": embedder.dimension,
        "normalized": True,
        "similarity": "cosine (inner product on normalized vectors)",
        "query_instruction": embedder.query_instruction,
        "max_tokens": embedder.max_tokens,
        "count": len(records),
        "company": company,
        "fiscal_year": int(year) if year.isdigit() else year,
        "chunks_file": str(chunks_path.relative_to(PROJECT_ROOT)),
        "chunks_sha256": chunks_hash,
        "vectors_file": vectors_name,
        "truncated_chunk_ids": truncated,
        "created_at": datetime.now().isoformat(),
        "embedding_seconds": round(seconds, 1),
        "records": records,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    # Vectors first, metadata last: metadata marks the filing complete.
    save_npy_atomic(vectors_path, vectors)
    write_json_atomic(metadata_path, metadata)

    print(f"[SUCCESS] {len(records)} vectors x {embedder.dimension} dims in {seconds:.0f}s")
    print(f"          {vectors_path}")
    print(f"          {metadata_path}")

    return {
        "company": company,
        "fiscal_year": metadata["fiscal_year"],
        "vectors": str(vectors_path.relative_to(PROJECT_ROOT)),
        "metadata": str(metadata_path.relative_to(PROJECT_ROOT)),
        "count": len(records),
        "dimension": embedder.dimension,
        "truncated_chunks": len(truncated),
        "seconds": round(seconds, 1),
        "status": "embedded",
    }


# ============================================================
# VERIFICATION
# ============================================================

def verify_vectors(vectors: np.ndarray, expected_count: int, dimension: int) -> None:
    """
    Fail loudly on shape, NaN/inf or normalization problems.
    """

    if vectors.shape != (expected_count, dimension):
        raise ValueError(f"Vector shape {vectors.shape} != ({expected_count}, {dimension})")

    if not np.isfinite(vectors).all():
        raise ValueError("Vectors contain NaN or infinite values.")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise ValueError(f"Vectors are not normalized (norms {norms.min():.4f}-{norms.max():.4f}).")


def verify_all(summaries: list[dict]) -> int:
    """
    Reload every saved filing and check vectors <-> metadata alignment.
    Returns the total vector count.
    """

    total = 0
    dimensions = set()
    models = set()
    all_ids: set[str] = set()

    for summary in summaries:

        vectors = np.load(PROJECT_ROOT / summary["vectors"])

        with (PROJECT_ROOT / summary["metadata"]).open("r", encoding="utf-8") as file:
            metadata = json.load(file)

        records = metadata["records"]

        if len(records) != vectors.shape[0]:
            raise ValueError(f"{summary['metadata']}: {len(records)} records vs {vectors.shape[0]} vectors")

        if any(r["vector_index"] != i for i, r in enumerate(records)):
            raise ValueError(f"{summary['metadata']}: vector_index out of order")

        verify_vectors(vectors, len(records), metadata["dimension"])

        ids = {r["chunk_id"] for r in records}
        if ids & all_ids:
            raise ValueError(f"{summary['metadata']}: chunk_id repeated across filings")
        all_ids |= ids

        dimensions.add(metadata["dimension"])
        models.add(metadata["model"])
        total += len(records)

    if len(dimensions) > 1 or len(models) > 1:
        raise ValueError(
            f"Mixed models/dimensions across filings: {models} {dimensions}. "
            f"Rerun with --force so one FAISS index can hold them all."
        )

    return total


def run_retrieval_test(embedder: FinSageEmbedder, summaries: list[dict]) -> None:
    """
    Brute-force cosine search over all vectors (no FAISS yet) to check
    that questions land on the right company and year.
    """

    matrices = []
    records = []

    for summary in summaries:
        matrices.append(np.load(PROJECT_ROOT / summary["vectors"]))
        with (PROJECT_ROOT / summary["metadata"]).open("r", encoding="utf-8") as file:
            records.extend(json.load(file)["records"])

    matrix = np.vstack(matrices)

    print()
    print("=" * 70)
    print("RETRIEVAL SANITY TEST (top 3, all filings)")
    print("=" * 70)

    hits = 0

    for question, company, year in TEST_QUESTIONS:

        scores = matrix @ embedder.embed_query(question)
        top = np.argsort(-scores)[:3]

        print(f"\nQ: {question}")

        correct = False

        for rank, index in enumerate(top, start=1):
            record = records[index]
            match = record["company_id"] == company and record["fiscal_year"] == year
            correct = correct or match
            preview = record["content"].replace("\n", " ")[:90]
            print(
                f"  {rank}. {scores[index]:.3f}  {record['chunk_id']:<28} "
                f"{record.get('item') or '-':<8} {'OK ' if match else '   '}{preview}"
            )

        hits += correct

    print(f"\nQuestions with the right company/year in top 3: {hits}/{len(TEST_QUESTIONS)}")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="FinSage chunk embeddings")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"default: {DEFAULT_MODEL}")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", default=None, help="cpu or cuda (auto if omitted)")
    parser.add_argument("--force", action="store_true", help="re-embed even if up to date")
    parser.add_argument("--test", action="store_true", help="run a retrieval sanity test")
    args = parser.parse_args()

    print()
    print("=" * 70)
    print("FinSage - CHUNK EMBEDDINGS")
    print("=" * 70)

    chunk_files = find_chunk_files()

    if not chunk_files:
        print("[ERROR] No chunks.json files found.")
        print(f"[INFO] Expected location: {PROCESSED_DIR}")
        print("[INFO] Run src/chunking/chunker.py first.")
        sys.exit(1)

    print(f"[INFO] Chunk files found: {len(chunk_files)}")
    print(f"[INFO] Model: {args.model}")

    # Load the model only when a filing actually needs embedding.
    state: dict = {"embedder": None}

    def get_embedder() -> FinSageEmbedder:
        if state["embedder"] is None:
            state["embedder"] = FinSageEmbedder(args.model, args.device, args.batch_size)
        return state["embedder"]

    summaries = []
    failed = []

    for chunks_path in chunk_files:
        try:
            summaries.append(
                embed_filing(chunks_path, state["embedder"], args.model, args.force, get_embedder)
            )
        except Exception as error:
            failed.append(str(chunks_path.relative_to(PROJECT_ROOT)))
            print(f"[ERROR] Failed: {chunks_path}")
            print(f"        {type(error).__name__}: {error}")

    total = 0

    if summaries:
        try:
            total = verify_all(summaries)
        except ValueError as error:
            print(f"[ERROR] Verification failed: {error}")
            sys.exit(1)

        write_json_atomic(
            MANIFEST_PATH,
            {
                "model": args.model,
                "dimension": summaries[0]["dimension"],
                "normalized": True,
                "query_instruction": QUERY_INSTRUCTIONS.get(args.model, ""),
                "total_vectors": total,
                "filings": summaries,
                "updated_at": datetime.now().isoformat(),
            },
        )

    print()
    print("=" * 70)
    print("EMBEDDING COMPLETE")
    print("=" * 70)
    print(f"{'Filing':<22}{'Vectors':>9}{'Dims':>6}{'Truncated':>11}{'Seconds':>9}  Status")

    for s in summaries:
        print(
            f"{s['company'] + '/' + str(s['fiscal_year']):<22}{s['count']:>9}"
            f"{s['dimension']:>6}{s['truncated_chunks']:>11}{s['seconds']:>9}  {s['status']}"
        )

    print()
    print(f"Total vectors : {total:,}")
    print(f"Failed        : {len(failed)}")
    for name in failed:
        print(f"  [FAILED] {name}")
    print(f"Manifest      : {MANIFEST_PATH}")

    if args.test and summaries:
        run_retrieval_test(get_embedder(), summaries)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
