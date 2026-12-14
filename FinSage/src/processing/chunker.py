"""
FinSage - Section-Aware Chunker (Phase 2)

Purpose
-------
Split every processed 10-K into retrieval chunks for embeddings and
FAISS / Chroma (Phase 2) and BM25 (Phase 4).

    data/processed/<company>/<year>/document.json   (paragraphs)
    data/tables/<company>/<year>/tables.json        (structured tables)
                    |
                    v
              Section-aware chunking
                    |
                    v
    data/processed/<company>/<year>/chunks.json

Chunking rules
--------------
Text chunks
    - Never cross an SEC Item boundary (Item 1A text never mixes with
      Item 7 text).
    - Pack consecutive paragraphs up to TARGET_TOKENS. The whole chunk
      (context header + content) never exceeds MAX_CHUNK_TOKENS, measured
      with the embedding model's own tokenizer. Long paragraphs are
      split by sentence.
    - Prefer to start a new chunk at a sub-heading (a short line with
      no final period, e.g. "Wearables, Home and Accessories").
    - Carry about OVERLAP_WORDS of trailing sentences into the next
      chunk so facts on a boundary are not lost.
    - Drop page footers ("Apple Inc. | 2025 Form 10-K | 12") and
      boilerplate repeated many times in the filing.

Table chunks
    - One chunk per financial table, rendered as readable rows:
          Products | 2025: $307,003 | 2024: $294,866 | 2023: $298,085
      so both embeddings and BM25 can match labels, years and numbers.
    - Large tables are split into row groups; each part repeats the
      title, units and column headers.
    - Falls back to the raw tables in document.json if tables.json
      does not exist.

Every chunk keeps
    chunk_id, company, fiscal_year, section, item, chunk_type,
    paragraph ids or table id, page (PDF sources), statement type,
    period years, word and token estimates.

    "text"     = context header + content   -> embed / index this
    "content"  = the original filing text   -> show / cite this

Run from the FinSage root:

    python src/processing/chunker.py
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from datetime import datetime
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TABLES_DIR = PROJECT_ROOT / "data" / "tables"


# ============================================================
# SETTINGS
# ============================================================

# Sized for 512-token embedding models (BGE, E5, MPNet). Larger
# chunks would be silently truncated when embedded.
MAX_CHUNK_TOKENS = 480      # hard ceiling incl. the context header

TARGET_TOKENS = 340         # aim for text chunks about this size
TARGET_WORDS = 250          # sentence windows for text with no breaks
MIN_WORDS = 40              # smaller tail chunks merge into the previous
OVERLAP_WORDS = 40          # trailing sentences carried forward

# Token counts use this tokenizer (same WordPiece vocabulary for
# bge-small / bge-base / bge-large). Numbers such as "1,234,567" split
# into many tokens, so a word-based estimate undercounts tables.
TOKENIZER_MODEL = "BAAI/bge-small-en-v1.5"

# Boilerplate seen this many times in one filing is dropped.
DUPLICATE_LIMIT = 3

# Approximate tokens per word for English financial text.
TOKENS_PER_WORD = 1.35

FOOTER_RE = re.compile(
    r"^(.{0,60}\|\s*(19|20)\d{2}\s+form\s+10-k\s*\|\s*\d+"   # Apple Inc. | 2025 Form 10-K | 12
    r"|table\s+of\s+contents"
    r"|page\s+\d+"
    r"|\d{1,3})$",
    re.I,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z(\"“])")

UNASSIGNED_SECTION = {"item": None, "name": "Cover Page and Front Matter"}


# ============================================================
# HELPERS
# ============================================================

def word_count(text: str) -> int:
    return len(text.split())


_TOKENIZER: list = []


def _load_tokenizer():
    """
    Load the embedding model's tokenizer once. Falls back to a word
    estimate if transformers or the model files are unavailable.
    """

    if not _TOKENIZER:
        try:
            from transformers import AutoTokenizer

            _TOKENIZER.append(AutoTokenizer.from_pretrained(TOKENIZER_MODEL))
            print(f"[INFO] Token counts: {TOKENIZER_MODEL} tokenizer")
        except Exception as error:  # offline / not installed
            _TOKENIZER.append(None)
            print(f"[WARNING] Tokenizer unavailable ({type(error).__name__}); "
                  f"using word-based estimate.")

    return _TOKENIZER[0]


@lru_cache(maxsize=200_000)
def token_estimate(text: str) -> int:
    """
    Tokens the embedding model will see, including [CLS]/[SEP].
    """

    tokenizer = _load_tokenizer()

    if tokenizer is None:
        return math.ceil(word_count(text) * TOKENS_PER_WORD)

    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]


def hard_split(text: str, max_words: int) -> list[str]:
    """
    Last resort for text without sentence breaks (exhibit lists):
    fixed word windows.
    """

    words = text.split()

    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]


def split_sentences_bounded(text: str, max_words: int) -> list[str]:
    """
    Sentences, with any sentence above max_words cut into windows.
    """

    result = []

    for sentence in split_sentences(text):
        if word_count(sentence) > max_words:
            result.extend(hard_split(sentence, max_words))
        else:
            result.append(sentence)

    return result


def is_subheading(text: str) -> bool:
    """
    Short line without sentence punctuation, e.g.
    "Wearables, Home and Accessories" or "Liquidity and Capital Resources".
    """

    words = word_count(text)

    return 0 < words <= 12 and not text.rstrip().endswith((".", ":", ";", "?", "!"))


def tail_overlap(text: str, limit: int = OVERLAP_WORDS) -> str:
    """
    Last whole sentences of a chunk, up to `limit` words.
    """

    selected: list[str] = []
    total = 0

    for sentence in reversed(split_sentences(text)):

        words = word_count(sentence)

        if total + words > limit:
            break

        selected.insert(0, sentence)
        total += words

    return " ".join(selected)


def slug(text: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "front").lower())


def format_value(cell: dict | None) -> str:
    """
    Display a structured table value as the filing shows it,
    adding $ / % where the source omitted them in the split cell.
    """

    if cell is None:
        return ""

    raw = cell.get("raw", "")

    if cell.get("is_percent") and not raw.endswith("%") and not raw.endswith("%)"):
        return raw + "%"

    return raw


# ============================================================
# LOAD
# ============================================================

def find_documents() -> list[Path]:
    """
    data/processed/<company>/<year>/document.json
    (and document_pdf.json for PDF sources)
    """

    return sorted(PROCESSED_DIR.glob("*/*/document*.json"))


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def output_suffix(document_path: Path) -> str:
    """
    document.json -> ""   document_pdf.json -> "_pdf"
    """

    return document_path.stem.replace("document", "", 1)


# ============================================================
# CONTEXT HEADER
# ============================================================

def context_header(metadata: dict, section: dict, extra: str = "") -> str:
    """
    Prepended to each chunk's text before embedding, so a chunk such as
    "Revenue increased 6%..." still says WHICH company, year and
    section it came from.
    """

    item = section.get("item")
    name = section.get("name")

    section_label = f"{item}. {name}" if item else name

    parts = [
        metadata.get("company", ""),
        f"Fiscal year {metadata.get('fiscal_year', '')}",
        metadata.get("document_type", "SEC Form 10-K"),
        section_label,
    ]

    if extra:
        parts.append(extra)

    return " | ".join(p for p in parts if p)


# ============================================================
# TEXT CHUNKS
# ============================================================

def clean_paragraphs(paragraphs: list[dict]) -> tuple[list[dict], int]:
    """
    Remove page footers and boilerplate repeated across the filing.
    """

    counts = Counter(p["text"] for p in paragraphs)

    kept = []
    dropped = 0

    for paragraph in paragraphs:

        text = paragraph["text"].strip()

        if FOOTER_RE.match(text):
            dropped += 1
            continue

        if counts[paragraph["text"]] >= DUPLICATE_LIMIT and word_count(text) < 25:
            dropped += 1
            continue

        kept.append(paragraph)

    return kept, dropped


def group_by_section(paragraphs: list[dict]) -> list[tuple[dict, list[dict]]]:
    """
    Consecutive paragraphs that share the same Item form one group.
    """

    groups: list[tuple[dict, list[dict]]] = []

    for paragraph in paragraphs:

        section = {
            "item": paragraph.get("item"),
            "name": paragraph.get("section"),
        }

        if section["item"] is None:
            section = dict(UNASSIGNED_SECTION)

        if groups and groups[-1][0]["item"] == section["item"]:
            groups[-1][1].append(paragraph)
        else:
            groups.append((section, [paragraph]))

    return groups


def split_long_paragraph(paragraph: dict, budget: int) -> list[dict]:
    """
    Split a paragraph above the token budget into sentence-based
    pieces of about TARGET_TOKENS.
    """

    if token_estimate(paragraph["text"]) <= budget:
        return [paragraph]

    sentences = []

    for sentence in split_sentences_bounded(paragraph["text"], TARGET_WORDS):

        # Dense numeric text: shrink the word window until it fits.
        window = TARGET_WORDS
        pieces = [sentence]
        while any(token_estimate(p) > budget for p in pieces) and window > 20:
            window //= 2
            pieces = hard_split(sentence, window)

        sentences.extend(pieces)

    pieces_out = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:

        tokens = token_estimate(sentence)

        if current and current_tokens + tokens > min(TARGET_TOKENS, budget):
            pieces_out.append(" ".join(current))
            current, current_tokens = [], 0

        current.append(sentence)
        current_tokens += tokens

    if current:
        pieces_out.append(" ".join(current))

    return [{**paragraph, "text": piece} for piece in pieces_out]


def chunk_section(paragraphs: list[dict], budget: int) -> list[dict]:
    """
    Pack one section's paragraphs into chunks whose content stays
    within `budget` tokens (MAX_CHUNK_TOKENS minus the context header).

    Returns raw chunks: {"content", "paragraph_ids", "pages", "overlap"}
    """

    units = [piece for p in paragraphs for piece in split_long_paragraph(p, budget)]

    chunks: list[dict] = []
    current: list[dict] = []
    current_tokens = 0
    overlap_text = ""

    def flush():
        nonlocal current, current_tokens, overlap_text

        if not current:
            return

        body = "\n\n".join(u["text"] for u in current)
        content = f"{overlap_text}\n\n{body}".strip() if overlap_text else body

        # Safety net: drop the overlap if it pushes the chunk over.
        if token_estimate(content) > budget:
            content = body

        chunks.append(
            {
                "content": content,
                "body": body,
                "paragraph_ids": sorted({u["paragraph_id"] for u in current}),
                "pages": sorted({u["page"] for u in current if u.get("page")}),
                "overlap_words": word_count(content) - word_count(body),
            }
        )

        overlap_text = tail_overlap(body)

        # The overlap counts toward the next chunk's size limit.
        current = []
        current_tokens = token_estimate(overlap_text) if overlap_text else 0

    for unit in units:

        tokens = token_estimate(unit["text"])

        too_big = current_tokens + tokens > budget
        good_break = (
            is_subheading(unit["text"])
            and current_tokens >= TARGET_TOKENS * 0.5
        )
        full = current_tokens >= TARGET_TOKENS

        if current and (too_big or good_break or full):
            flush()

        current.append(unit)
        current_tokens += tokens

    flush()

    # Merge a tiny last chunk into the previous one when it fits.
    if len(chunks) >= 2:
        last = chunks[-1]
        previous = chunks[-2]
        merged = previous["content"] + "\n\n" + last["body"]

        if word_count(last["body"]) < MIN_WORDS and token_estimate(merged) <= budget:
            previous["content"] = merged
            previous["body"] += "\n\n" + last["body"]
            previous["paragraph_ids"] = sorted(set(previous["paragraph_ids"]) | set(last["paragraph_ids"]))
            previous["pages"] = sorted(set(previous["pages"]) | set(last["pages"]))
            chunks.pop()

    return chunks


def build_text_chunks(document: dict) -> tuple[list[dict], int]:

    metadata = document["metadata"]

    paragraphs, dropped = clean_paragraphs(document.get("paragraphs", []))

    chunks = []

    for section, section_paragraphs in group_by_section(paragraphs):

        header = context_header(metadata, section)

        # Header + blank line + content must fit MAX_CHUNK_TOKENS.
        budget = MAX_CHUNK_TOKENS - token_estimate(header) - 2

        for raw in chunk_section(section_paragraphs, budget):

            chunks.append(
                {
                    "chunk_type": "text",
                    "section": section["name"],
                    "item": section["item"],
                    "content": raw["content"],
                    "text": f"{header}\n\n{raw['content']}",
                    "paragraph_ids": raw["paragraph_ids"],
                    "pages": raw["pages"],
                    "overlap_words": raw["overlap_words"],
                }
            )

    return chunks, dropped


# ============================================================
# TABLE CHUNKS
# ============================================================

def render_structured_rows(table: dict, rows: list[dict]) -> str:
    """
    One line per row: "Label | 2025: 307,003 | 2024: 294,866".
    Group headers become "Net sales:" lines.
    """

    headers = short_column_labels(table)

    lines = []

    for row in rows:

        label = row.get("label") or ""

        if row.get("is_group_header"):
            lines.append(label if label.endswith(":") else f"{label}:")
            continue

        cells = [
            f"{headers[i]}: {format_value(cell)}"
            for i, cell in enumerate(row.get("values", []))
            if cell is not None and i < len(headers)
        ]

        if row.get("parent") and not label.lower().startswith("total"):
            label = f"{row['parent']} - {label}"

        lines.append(" | ".join([label] + cells) if cells else label)

    return "\n".join(lines)


def short_column_labels(table: dict) -> list[str]:
    """
    "Years ended | September 27, 2025" -> "September 27, 2025".
    The full headers are listed once in the "Columns:" line.
    """

    labels = []

    for i, column in enumerate(table.get("columns", [])):
        header = column.get("header") or ""
        last = header.split("|")[-1].strip()
        labels.append(last or f"Column {i + 1}")

    # Keep labels unique ("2025" twice would be ambiguous).
    if len(set(labels)) < len(labels):
        labels = [
            c.get("header") or f"Column {i + 1}"
            for i, c in enumerate(table.get("columns", []))
        ]

    return labels


def split_rows_by_tokens(table: dict, rows: list[dict], budget: int) -> list[list[dict]]:
    """
    Split table rows into groups whose rendered text fits the budget.
    """

    groups: list[list[dict]] = [[]]
    used = 0

    for row in rows:

        cost = token_estimate(render_structured_rows(table, [row])) + 1

        if groups[-1] and used + cost > budget:
            groups.append([])
            used = 0

        groups[-1].append(row)
        used += cost

    return groups


def split_lines_by_tokens(lines: list[str], budget: int) -> list[str]:
    """
    Pack text lines into pieces under the token budget. A single line
    that is too long is split by sentences.
    """

    units: list[str] = []

    for line in lines:
        if token_estimate(line) <= budget:
            units.append(line)
        else:
            # ~0.7 words per token keeps each window under budget.
            units.extend(split_sentences_bounded(line, int(budget / TOKENS_PER_WORD)))

    pieces: list[list[str]] = [[]]
    used = 0

    for unit in units:

        cost = token_estimate(unit) + 1

        if pieces[-1] and used + cost > budget:
            pieces.append([])
            used = 0

        pieces[-1].append(unit)
        used += cost

    return ["\n".join(piece) for piece in pieces if piece]


def table_preamble(table: dict, part: int, parts: int) -> str:

    lines = []

    title = table.get("title") or "Untitled table"
    lines.append(f"Table: {title}" + (f" (part {part} of {parts})" if parts > 1 else ""))

    if table.get("unit_line"):
        lines.append(f"Units: {table['unit_line']}")
    elif table.get("scale_name") and table["scale_name"] != "units":
        lines.append(f"Units: in {table['scale_name']}")

    headers = [c.get("header", "") for c in table.get("columns", []) if c.get("header")]
    if headers:
        lines.append("Columns: " + " || ".join(headers))

    return "\n".join(lines)


def build_table_chunks_structured(tables_doc: dict, metadata: dict) -> list[dict]:

    chunks = []

    for table in tables_doc.get("tables", []):

        section = {
            "item": table.get("item"),
            "name": table.get("section") or UNASSIGNED_SECTION["name"],
        }

        if table.get("table_type") == "text":
            row_lines = [" | ".join(c for c in row if c) for row in table.get("rows", [])]
            row_lines = [line for line in row_lines if line]

            if word_count(" ".join(row_lines)) < 10:
                continue

            title_line = f"Table: {table.get('title') or 'Untitled table'}"
            header = context_header(metadata, section, "Text table")
            budget = MAX_CHUNK_TOKENS - token_estimate(header + "\n" + title_line) - 10

            pieces = split_lines_by_tokens(row_lines, budget)

            for part, piece in enumerate(pieces, start=1):
                content = (
                    title_line
                    + (f" (part {part} of {len(pieces)})" if len(pieces) > 1 else "")
                    + "\n"
                    + piece
                )
                chunks.append(
                    {
                        "chunk_type": "table",
                        "section": section["name"],
                        "item": section["item"],
                        "content": content,
                        "text": f"{header}\n\n{content}",
                        "table_id": table.get("table_id"),
                        "table_part": part,
                        "table_parts": len(pieces),
                        "table_title": table.get("title"),
                        "statement_type": "text_table",
                        "period_years": [],
                        "pages": [table["page"]] if table.get("page") else [],
                    }
                )
            continue

        rows = [r for r in table.get("rows", []) if r.get("label") or any(r.get("values", []))]

        if not rows:
            continue

        statement = table.get("statement_type", "other")

        header_tokens = token_estimate(
            context_header(metadata, section, statement.replace("_", " ").title())
            + "\n" + table_preamble(table, 1, 2)
        )

        row_groups = split_rows_by_tokens(
            table, rows, max(100, MAX_CHUNK_TOKENS - header_tokens - 10)
        )
        parts = len(row_groups)

        period_years = sorted(
            {c["period_year"] for c in table.get("columns", []) if c.get("period_year")},
            reverse=True,
        )

        for part, part_rows in enumerate(row_groups):

            # Keep the group label visible when a part starts mid-group.
            if part and part_rows and part_rows[0].get("parent") and not part_rows[0].get("is_group_header"):
                part_rows = [{"label": part_rows[0]["parent"], "is_group_header": True}] + part_rows

            content = (
                table_preamble(table, part + 1, parts)
                + "\n"
                + render_structured_rows(table, part_rows)
            )

            header = context_header(
                metadata,
                section,
                statement.replace("_", " ").title(),
            )

            chunks.append(
                {
                    "chunk_type": "table",
                    "section": section["name"],
                    "item": section["item"],
                    "content": content,
                    "text": f"{header}\n\n{content}",
                    "table_id": table.get("table_id"),
                    "table_part": part + 1,
                    "table_parts": parts,
                    "table_title": table.get("title"),
                    "statement_type": statement,
                    "scale": table.get("scale"),
                    "period_years": period_years,
                    "pages": [table["page"]] if table.get("page") else [],
                }
            )

    return chunks


def build_table_chunks_raw(document: dict) -> list[dict]:
    """
    Fallback when tables.json is missing: use document.json raw rows.
    """

    metadata = document["metadata"]
    chunks = []

    for table in document.get("tables", []):

        rows = [
            " | ".join(cell for cell in row if cell)
            for row in table.get("rows", [])
        ]
        rows = [r for r in rows if r]

        if word_count(" ".join(rows)) < 10:
            continue

        content = f"Table: {table.get('caption') or 'Untitled table'}\n" + "\n".join(rows)

        section = dict(UNASSIGNED_SECTION)
        header = context_header(metadata, section, "Table")

        chunks.append(
            {
                "chunk_type": "table",
                "section": section["name"],
                "item": section["item"],
                "content": content,
                "text": f"{header}\n\n{content}",
                "table_id": table.get("table_id"),
                "table_title": table.get("caption"),
                "statement_type": "unknown",
                "period_years": [],
                "pages": [table["page"]] if table.get("page") else [],
            }
        )

    return chunks


# ============================================================
# PROCESS ONE DOCUMENT
# ============================================================

def finalize_chunks(chunks: list[dict], metadata: dict) -> list[dict]:
    """
    Add ids and shared metadata in a fixed key order.
    """

    company = metadata.get("company_id", "unknown")
    year = metadata.get("fiscal_year", "unknown")

    counters: Counter = Counter()
    final = []

    for chunk in chunks:

        kind = chunk["chunk_type"]
        counters[kind] += 1

        chunk_id = f"{company}-{year}-{kind}-{counters[kind]:04d}"

        final.append(
            {
                "chunk_id": chunk_id,
                "company": metadata.get("company"),
                "company_id": company,
                "fiscal_year": year,
                "document_type": metadata.get("document_type"),
                "source_file": metadata.get("source_file"),
                "source_format": metadata.get("source_format"),
                **chunk,
                "word_count": word_count(chunk["content"]),
                "token_estimate": token_estimate(chunk["text"]),
            }
        )

    return final


def process_document(document_path: Path) -> dict:

    print()
    print("=" * 70)
    print(f"CHUNKING: {document_path.relative_to(PROJECT_ROOT)}")
    print("=" * 70)

    document = load_json(document_path)
    metadata = document["metadata"]

    company = document_path.parent.parent.name
    year = document_path.parent.name
    suffix = output_suffix(document_path)

    # ---- text ----
    text_chunks, dropped = build_text_chunks(document)

    # ---- tables ----
    tables_path = TABLES_DIR / company / year / f"tables{suffix}.json"

    if tables_path.exists():
        table_chunks = build_table_chunks_structured(load_json(tables_path), metadata)
        table_source = "tables.json (structured)"
    else:
        table_chunks = build_table_chunks_raw(document)
        table_source = "document.json (raw)"
        print(f"[WARNING] {tables_path.name} not found; using raw tables.")

    chunks = finalize_chunks(text_chunks + table_chunks, metadata)

    words = [c["word_count"] for c in chunks if c["chunk_type"] == "text"]
    tokens = [c["token_estimate"] for c in chunks]

    statistics = {
        "chunk_count": len(chunks),
        "text_chunks": len(text_chunks),
        "table_chunks": len(table_chunks),
        "paragraphs_in": len(document.get("paragraphs", [])),
        "paragraphs_dropped_as_noise": dropped,
        "avg_text_chunk_words": round(sum(words) / len(words), 1) if words else 0,
        "max_text_chunk_words": max(words) if words else 0,
        "max_chunk_tokens": max(tokens) if tokens else 0,
        "total_tokens_estimate": sum(tokens),
        "chunks_by_item": dict(Counter(c["item"] or "Front matter" for c in chunks)),
        "table_source": table_source,
    }

    output = {
        "metadata": {
            **metadata,
            "chunked_at": datetime.now().isoformat(),
            "chunking": {
                "strategy": "section-aware paragraph packing + structured tables",
                "target_tokens": TARGET_TOKENS,
                "tokenizer": TOKENIZER_MODEL if _load_tokenizer() else "word estimate",
                "overlap_words": OVERLAP_WORDS,
                "max_chunk_tokens": MAX_CHUNK_TOKENS,
            },
        },
        "statistics": statistics,
        "chunks": chunks,
    }

    output_path = document_path.parent / f"chunks{suffix}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    print(f"[INFO] Text chunks     : {statistics['text_chunks']}")
    print(f"[INFO] Table chunks    : {statistics['table_chunks']} from {table_source}")
    print(f"[INFO] Noise dropped   : {dropped} paragraphs")
    print(f"[INFO] Avg text words  : {statistics['avg_text_chunk_words']}")
    print(f"[INFO] Max tokens      : {statistics['max_chunk_tokens']}")
    print(f"[SUCCESS] Saved: {output_path}")

    return statistics


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("FinSage - SECTION-AWARE CHUNKING")
    print("=" * 70)

    documents = find_documents()

    if not documents:
        print("[ERROR] No document.json files found.")
        print(f"[INFO] Expected location: {PROCESSED_DIR}")
        print("[INFO] Run src/ingestion/document_loader.py first.")
        return

    print(f"[INFO] Documents found: {len(documents)}")

    summary = {}
    failed = []

    for document_path in documents:

        name = f"{document_path.parent.parent.name}/{document_path.parent.name}"
        if output_suffix(document_path):
            name += f" ({document_path.name})"

        try:
            summary[name] = process_document(document_path)
        except Exception as error:
            failed.append(name)
            print(f"[ERROR] Failed: {document_path}")
            print(f"        {type(error).__name__}: {error}")

    print()
    print("=" * 70)
    print("CHUNKING COMPLETE")
    print("=" * 70)
    print(f"{'Filing':<20}{'Text':>7}{'Tables':>8}{'Total':>8}{'Avg words':>11}{'Tokens':>10}")

    for name, stats in summary.items():
        print(
            f"{name:<20}{stats['text_chunks']:>7}{stats['table_chunks']:>8}"
            f"{stats['chunk_count']:>8}{stats['avg_text_chunk_words']:>11}"
            f"{stats['total_tokens_estimate']:>10,}"
        )

    print()
    print(f"Successful : {len(summary)}")
    print(f"Failed     : {len(failed)}")

    for name in failed:
        print(f"  [FAILED] {name}")


if __name__ == "__main__":
    main()
