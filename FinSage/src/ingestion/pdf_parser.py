"""
FinSage - PDF Financial Document Parser (Phase 1)

Purpose
-------
Convert a financial PDF (10-K, annual report) into the SAME structured
format that the HTML/iXBRL pipeline produces, so every later phase
(chunking, embeddings, GraphRAG, retrieval, reasoning) works on PDF and
HTML filings without special cases.

    PDF
     |
     v
    pdf_parser.py
     |-- metadata      company, fiscal year, document type, page count
     |-- text          pages -> lines -> paragraphs -> SEC sections
     |-- tables        headers, rows, columns, units, numeric values
     |-- provenance    page number + source file on every item
     v
    Structured JSON

Outputs (same schemas as document_loader.py and table_extractor.py)
--------------------------------------------------------------------
    data/processed/<company>/<year>/document.json   metadata, sections,
                                                    paragraphs, raw tables
    data/tables/<company>/<year>/tables.json        structured tables
    data/tables/<company>/<year>/facts.jsonl        one numeric fact per line

If an HTML filing already exists for the same company/year, the PDF
outputs get a "_pdf" suffix (document_pdf.json, tables_pdf.json,
facts_pdf.jsonl) so the HTML results are never overwritten.

How tables are found
--------------------
SEC filings rarely draw table borders, so ruled-line detection misses
most of them. Instead this parser uses word positions:

    1. Group words into lines by vertical position.
    2. A line whose right-hand side holds numbers is a "data line".
    3. Consecutive data lines (plus "Net sales:" style group labels)
       form a table block.
    4. Numbers are right-aligned, so their right edges cluster into
       columns.
    5. Lines just above the block that sit over the columns are the
       column headers ("Years ended", "September 27, 2025", "2025").

Scanned PDFs
------------
Pages without a text layer are reported in statistics.pages_without_text.
They need OCR first (for example ocrmypdf); this parser does not OCR.

Run from the FinSage root
-------------------------
    # every PDF under data/raw/<company>/<year>/
    python src/ingestion/pdf_parser.py

    # one file (company/year are detected from the text if omitted)
    python src/ingestion/pdf_parser.py --file path/to/report.pdf
    python src/ingestion/pdf_parser.py --file report.pdf --company apple --year 2025
    python src/ingestion/pdf_parser.py --file report.pdf --output-dir some/folder
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as stats_lib
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pdfplumber

sys.path.insert(0, str(Path(__file__).resolve().parent))

from document_loader import (  # noqa: E402
    PROCESSED_DIR,
    RAW_DIR,
    SUPPORTED_COMPANIES,
    SUPPORTED_YEARS,
    clean_text,
    detect_sec_section,
)
from table_extractor import (  # noqa: E402
    IGNORED_TITLE_RE,
    TABLES_DIR,
    YEAR_RE,
    build_facts,
    detect_scale,
    detect_statement_type,
    is_numeric_cell,
    parse_number,
)


# ============================================================
# SETTINGS
# ============================================================

COMPANY_NAMES = {
    "amazon": "Amazon.com, Inc.",
    "apple": "Apple Inc.",
    "microsoft": "Microsoft Corporation",
}

COMPANY_PATTERNS = {
    "amazon": r"amazon\.com,?\s+inc",
    "apple": r"apple\s+inc",
    "microsoft": r"microsoft\s+corporation",
}

FISCAL_YEAR_RE = re.compile(
    r"for\s+the\s+(?:fiscal\s+)?year\s+ended\s+"
    r"([A-Z][a-z]+\s+\d{1,2},?\s+((?:19|20)\d{2}))",
    re.I,
)

MONTHS_RE = re.compile(
    r"\b(january|february|march|april|may|june|july|august|september|"
    r"october|november|december)\b",
    re.I,
)

# Words closer than this (points) belong to the same phrase.
PHRASE_GAP = 6.0

# Lines whose tops differ by less than this are the same line.
LINE_TOLERANCE = 3.0

# Right edges of numbers within this distance share a column.
COLUMN_TOLERANCE = 12.0

# Values must start right of this fraction of the page width.
# Stops prose that ends with a number from becoming a table.
VALUE_ZONE_START = 0.35

# Header/footer: lines repeated on at least this share of pages.
REPEATED_LINE_SHARE = 0.3

MIN_PARAGRAPH_LENGTH = 30
MAX_HEADER_LINES = 4
TITLE_LOOKBACK_LINES = 6


# ============================================================
# LINES AND TOKENS
# ============================================================

def build_lines(page) -> list[dict]:
    """
    Group a page's words into text lines (top to bottom).
    """

    words = page.extract_words(
        x_tolerance=1.5,
        y_tolerance=2,
        keep_blank_chars=False,
        use_text_flow=False,
        extra_attrs=["size", "fontname"],
    )

    words.sort(key=lambda w: (round(w["top"]), w["x0"]))

    lines: list[dict] = []

    for word in words:

        if lines and abs(word["top"] - lines[-1]["top"]) <= LINE_TOLERANCE:
            lines[-1]["words"].append(word)
        else:
            lines.append({"top": word["top"], "words": [word]})

    result = []

    for line in lines:

        line_words = sorted(line["words"], key=lambda w: w["x0"])

        result.append(
            {
                "page": page.page_number,
                "top": min(w["top"] for w in line_words),
                "bottom": max(w["bottom"] for w in line_words),
                "x0": line_words[0]["x0"],
                "x1": line_words[-1]["x1"],
                "size": stats_lib.median(w["size"] for w in line_words),
                "bold": any("bold" in (w.get("fontname") or "").lower() for w in line_words),
                "words": line_words,
                "text": clean_text(" ".join(w["text"] for w in line_words)),
            }
        )

    return result


def tokenize_line(line: dict) -> list[dict]:
    """
    Merge "$", "(", ")" and "%" fragments into their numbers.

    Returns tokens: {"text", "x0", "x1", "numeric"}
    """

    tokens: list[dict] = []

    for word in line["words"]:

        text = word["text"]

        token = {
            "text": text,
            "x0": word["x0"],
            "x1": word["x1"],
            "numeric": is_numeric_cell(text),
        }

        if tokens:
            previous = tokens[-1]
            gap = word["x0"] - previous["x1"]

            # "$" or "(" followed by a number
            # (Short numbers are right-aligned far from their "$".)
            if previous["text"] in {"$", "(", "$("} and token["numeric"] and gap < 80:
                previous["text"] = previous["text"].replace("$", "") + text
                previous["x1"] = word["x1"]
                previous["numeric"] = True
                continue

            # number followed by ")" or "%"
            if previous["numeric"] and text in {")", "%", ")%", "%)"} and gap < 8:
                previous["text"] += text
                previous["x1"] = word["x1"]
                continue

        tokens.append(token)

    return tokens


def is_year_token(text: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d{2}", text))


def is_footnote_marker(text: str) -> bool:
    return bool(re.fullmatch(r"\(\s*[0-9a-z]\s*\)|[*†‡]", text))


def classify_line(line: dict, page_width: float) -> None:
    """
    Split a line into label and trailing value tokens, and set
    line["kind"] to one of: data, year_header, text.
    """

    tokens = tokenize_line(line)

    # Trailing numeric tokens are the values.
    split = len(tokens)

    while split > 0 and tokens[split - 1]["numeric"]:
        split -= 1

    label_tokens = tokens[:split]
    value_tokens = tokens[split:]

    # "(1)" right after the label is a footnote, not a value.
    while value_tokens and is_footnote_marker(value_tokens[0]["text"]) and label_tokens:
        if value_tokens[0]["x0"] - label_tokens[-1]["x1"] < 6:
            label_tokens.append(value_tokens.pop(0))
        else:
            break

    label = clean_text(" ".join(t["text"] for t in label_tokens))

    line["label"] = label
    line["label_x1"] = label_tokens[-1]["x1"] if label_tokens else line["x0"]
    line["values"] = value_tokens

    if not value_tokens:
        line["kind"] = "text"
        return

    # Numbers glued to the label belong to it:
    # "net of allowance of $944 and $830    69,905   56,924"
    # Numbers in the label area belong to the label too (a wrapped
    # label line can start with "7,434 ...").
    while value_tokens and (
        (label_tokens and value_tokens[0]["x0"] - label_tokens[-1]["x1"] < 8)
        or value_tokens[0]["x0"] < page_width * VALUE_ZONE_START
    ):
        label_tokens.append(value_tokens.pop(0))

    # Values must be in the right part of the page.
    if not value_tokens or value_tokens[0]["x0"] < page_width * VALUE_ZONE_START:
        line["kind"] = "text"
        return

    line["label"] = clean_text(" ".join(t["text"] for t in label_tokens))
    line["label_x1"] = label_tokens[-1]["x1"] if label_tokens else line["x0"]
    line["values"] = value_tokens
    label = line["label"]

    # "2025  2024  2023" with no label is a column header.
    if all(is_year_token(t["text"]) for t in value_tokens) and (
        not label or MONTHS_RE.search(label) or len(label) < 40
    ):
        line["kind"] = "year_header"
        return

    line["kind"] = "data"


def phrases(words: list[dict]) -> list[dict]:
    """
    Join neighbouring words into phrases using horizontal gaps.
    """

    result: list[dict] = []

    for word in sorted(words, key=lambda w: w["x0"]):

        if result and word["x0"] - result[-1]["x1"] <= PHRASE_GAP:
            result[-1]["text"] += " " + word["text"]
            result[-1]["x1"] = word["x1"]
        else:
            result.append({"text": word["text"], "x0": word["x0"], "x1": word["x1"]})

    for phrase in result:
        phrase["text"] = clean_text(phrase["text"])

    return result


# ============================================================
# HEADERS / FOOTERS
# ============================================================

def normalize_repeated(text: str) -> str:
    return re.sub(r"\d+", "#", text.lower()).strip()


def find_repeated_lines(pages_lines: list[list[dict]]) -> set[str]:
    """
    Page headers and footers repeat on many pages, often with a
    changing page number ("Apple Inc. | 2025 Form 10-K | 54").
    """

    counts: Counter = Counter()

    for lines in pages_lines:

        edge_lines = lines[:3] + lines[-3:]

        for key in {normalize_repeated(line["text"]) for line in edge_lines}:
            counts[key] += 1

    threshold = max(3, int(len(pages_lines) * REPEATED_LINE_SHARE))

    return {key for key, count in counts.items() if count >= threshold}


def is_page_furniture(line: dict, repeated: set[str], position: int, total: int) -> bool:

    text = line["text"]

    if re.fullmatch(r"(page\s*)?\d{1,4}", text, re.I):
        return True

    near_edge = position < 3 or position >= total - 3

    return near_edge and normalize_repeated(text) in repeated


# ============================================================
# TABLE DETECTION
# ============================================================

def find_table_blocks(lines: list[dict]) -> list[tuple[int, int]]:
    """
    Return (start, end) index ranges of table bodies on one page.
    Label-only lines are allowed inside a block when a data line
    follows soon after ("Net sales:" then "Products ...").
    """

    blocks = []
    i = 0
    n = len(lines)

    while i < n:

        if lines[i]["kind"] != "data":
            i += 1
            continue

        start = i
        end = i
        data_count = 1
        j = i + 1

        while j < n:

            line = lines[j]
            gap = line["top"] - lines[j - 1]["bottom"]

            if gap > max(18.0, line["size"] * 2.2):
                break

            if line["kind"] == "data":
                end = j
                data_count += 1
                j += 1
                continue

            # Allow a few short label lines before the next data line
            # (group labels and wrapped multi-line row labels).
            lookahead = j
            while (
                lookahead < n
                and lookahead - j < 3
                and lines[lookahead]["kind"] == "text"
                and len(lines[lookahead]["text"]) < 110
            ):
                lookahead += 1

            if lookahead < n and lookahead > j and lines[lookahead]["kind"] == "data":
                j = lookahead
                continue

            break

        if data_count >= 2:

            # Pull in a group label just above the first data line
            # ("Net sales:", "Current assets:") or the first half of a
            # wrapped row label, so headers are found above it.
            first_label = lines[start]["label"]
            values_x0 = lines[start]["values"][0]["x0"]
            while start > 0:
                above = lines[start - 1]
                gap = lines[start]["top"] - above["bottom"]
                is_group_label = above["text"].endswith(":") and len(above["text"]) < 80
                is_wrapped = bool(first_label) and first_label[:1].islower() and start == i
                if (
                    above["kind"] == "text"
                    and gap < max(12.0, above["size"] * 1.6)
                    and (is_group_label or is_wrapped)
                    and above["x1"] < values_x0
                ):
                    start -= 1
                    first_label = ""
                else:
                    break

            blocks.append((start, end))

        i = end + 1

    return blocks


def cluster_columns(value_tokens: list[dict]) -> list[dict]:
    """
    Numbers are right-aligned: cluster their right edges.
    """

    columns: list[dict] = []

    for token in sorted(value_tokens, key=lambda t: t["x1"]):

        if columns and token["x1"] - columns[-1]["anchor"] <= COLUMN_TOLERANCE:
            column = columns[-1]
            column["x0"] = min(column["x0"], token["x0"])
            column["x1"] = max(column["x1"], token["x1"])
            column["members"].append(token["x1"])
            column["anchor"] = stats_lib.median(column["members"])
        else:
            columns.append(
                {
                    "x0": token["x0"],
                    "x1": token["x1"],
                    "anchor": token["x1"],
                    "members": [token["x1"]],
                }
            )

    return columns


def nearest_column(token: dict, columns: list[dict]) -> int:
    return min(
        range(len(columns)),
        key=lambda i: abs(columns[i]["anchor"] - token["x1"]),
    )


def overlaps(a0: float, a1: float, b0: float, b1: float, pad: float = 3.0) -> bool:
    return a0 <= b1 + pad and a1 >= b0 - pad


def collect_header_lines(
    lines: list[dict],
    start: int,
    columns: list[dict],
) -> tuple[list[dict], int]:
    """
    Walk upwards from the table body and collect lines that sit over
    the value columns. Returns (header lines top-to-bottom, index of
    the first header line).
    """

    value_zone_x0 = min(c["x0"] for c in columns) - 25

    header_lines = []
    index = start - 1

    while index >= 0 and len(header_lines) < MAX_HEADER_LINES:

        line = lines[index]

        if line["kind"] == "data" or len(line["text"]) > 150:
            break

        line_phrases = phrases(line["words"])

        over_columns = [
            p for p in line_phrases
            if (p["x0"] + p["x1"]) / 2 >= value_zone_x0
        ]

        if not over_columns:

            # A short section label ("Assets", "Revenue") can sit between
            # the header and the body. Step over it if a header line
            # is just above.
            if not header_lines and len(line["text"]) < 40 and index > 0:
                above = lines[index - 1]
                above_over = [
                    p for p in phrases(above["words"])
                    if (p["x0"] + p["x1"]) / 2 >= value_zone_x0
                ]
                if above["kind"] == "year_header" or (above_over and len(above["text"]) < 150 and above["kind"] != "data"):
                    index -= 1
                    continue

            break

        header_lines.insert(0, line)
        index -= 1

    return header_lines, index + 1


def build_pdf_headers(
    header_lines: list[dict],
    columns: list[dict],
) -> tuple[list[dict], str]:
    """
    Stack header phrases over each column. A line with a single phrase
    over the columns ("Years ended") applies to all columns.
    Text in the label area (e.g. "(In millions)") is returned
    separately for scale detection.
    """

    value_zone_x0 = min(c["x0"] for c in columns) - 25

    parts: list[list[str]] = [[] for _ in columns]
    label_area_text = []

    for line in header_lines:

        line_phrases = phrases(line["words"])

        in_zone = [
            p for p in line_phrases
            if (p["x0"] + p["x1"]) / 2 >= value_zone_x0
        ]

        label_area_text.extend(
            p["text"] for p in line_phrases if p not in in_zone
        )

        if len(in_zone) == 1 and len(columns) > 1:
            for column_parts in parts:
                column_parts.append(in_zone[0]["text"])
            continue

        for phrase in in_zone:

            matched = [
                i for i, c in enumerate(columns)
                if overlaps(phrase["x0"], phrase["x1"], c["x0"], c["x1"])
            ]

            # Centered headers may not overlap: use the nearest column.
            if not matched:
                center = (phrase["x0"] + phrase["x1"]) / 2
                matched = [
                    min(
                        range(len(columns)),
                        key=lambda i: abs((columns[i]["x0"] + columns[i]["x1"]) / 2 - center),
                    )
                ]

            for i in matched:
                parts[i].append(phrase["text"])

    headers = []

    for column_parts in parts:

        header = " | ".join(column_parts)

        year_match = YEAR_RE.search(column_parts[-1]) if column_parts else None
        year_match = year_match or YEAR_RE.search(header)

        headers.append(
            {
                "header": header,
                "period_year": int(year_match.group(0)) if year_match else None,
                "has_year": bool(year_match),
            }
        )

    return headers, " ".join(label_area_text)


def find_title_and_units(lines: list[dict], header_start: int) -> dict:
    """
    Title and unit line come just above the header lines:

        CONSOLIDATED STATEMENTS OF OPERATIONS
        (In millions, except ... per-share amounts)
    """

    title = ""
    unit_line = ""
    index = header_start - 1
    looked = 0

    while index >= 0 and looked < TITLE_LOOKBACK_LINES:

        line = lines[index]
        text = line["text"]
        index -= 1
        looked += 1

        if line["kind"] == "data":
            break

        if not text or IGNORED_TITLE_RE.match(text):
            continue

        if not unit_line and re.search(r"\bin\s+(millions|thousands|billions)\b", text, re.I):
            unit_line = text
            continue

        if not title:
            title = text
            # Short or upper-case lines are real titles; stop there.
            if len(text) < 120:
                break

    return {"title": title, "unit_line": unit_line}


def build_table(
    lines: list[dict],
    block: tuple[int, int],
    table_id: int,
    section: dict | None,
    page_number: int,
) -> tuple[dict | None, set[int]]:
    """
    Turn one detected block into a structured table (same schema as
    table_extractor.py). Also returns the line indexes it consumed so
    they are not repeated as paragraphs.
    """

    start, end = block
    body = lines[start:end + 1]

    value_tokens = [t for line in body if line["kind"] == "data" for t in line["values"]]
    columns = cluster_columns(value_tokens)

    if not columns:
        return None, set()

    # Table of contents: "Item 1. Business ... 3"
    item_rows = sum(1 for line in body if re.match(r"(?i)^item\s*\d", line["label"] or ""))
    if item_rows >= 5:
        return None, set(range(start, end + 1))

    # Index pages: one column of small page numbers ("... 33").
    if len(columns) == 1 and all(
        re.fullmatch(r"\d{1,3}", t["text"]) for t in value_tokens
    ):
        return None, set()

    header_lines, header_start = collect_header_lines(lines, start, columns)
    headers, label_area_text = build_pdf_headers(header_lines, columns)
    context = find_title_and_units(lines, header_start)

    scale, scale_name = detect_scale(
        context["unit_line"],
        label_area_text,
        context["title"],
        " ".join(h["header"] for h in headers),
    )

    statement_type = detect_statement_type(
        context["title"],
        section["item"] if section else None,
    )

    rows = []
    parent_label = None
    pending_label = ""

    def add_group_header(text: str) -> None:
        nonlocal parent_label
        parent_label = text.rstrip(":").strip()
        rows.append(
            {
                "label": text,
                "parent": None,
                "is_group_header": True,
                "values": [None] * len(columns),
            }
        )

    for line in body:

        if line["kind"] != "data":
            # Keep the latest label line pending: it may continue on
            # the next data line ("Income before provision for" /
            # "income taxes  132,729"). Earlier ones are group labels.
            if pending_label:
                add_group_header(pending_label)
            pending_label = line["text"]
            continue

        label = line["label"]

        if pending_label:
            continues = (
                label
                and (label[0].islower() or label[0].isdigit())
                and not pending_label.endswith(":")
            )
            if continues:
                label = f"{pending_label} {label}"
            else:
                add_group_header(pending_label)
            pending_label = ""

        values: list[dict | None] = [None] * len(columns)

        # "Basic" / "Diluted" under "Earnings per share:" are per-share.
        # Share counts ("Shares used in computing earnings per share")
        # are not per-share amounts.
        context_text = f"{label} {parent_label or ''}"
        is_per_share = bool(
            re.search(r"per[\s-]+(share|unit)|\beps\b", context_text, re.I)
        ) and not re.match(r"(?i)\s*(weighted[- ]average\s+)?shares\b", parent_label or label)

        for token in line["values"]:

            raw = token["text"]

            values[nearest_column(token, columns)] = {
                "raw": raw,
                "value": parse_number(raw),
                "is_percent": raw.endswith("%") or raw.endswith("%)") or "%" in label,
                "is_per_share": is_per_share,
                "xbrl": None,
            }

        is_total = label.lower().startswith("total")

        rows.append(
            {
                "label": label,
                "parent": parent_label,
                "is_group_header": False,
                "is_total": is_total,
                "values": values,
            }
        )

        if is_total:
            parent_label = None

    top_line = lines[header_start] if header_lines else body[0]

    table = {
        "table_id": table_id,
        "table_type": "financial",
        "page": page_number,
        "bbox": [
            round(min(line["x0"] for line in body), 1),
            round(top_line["top"], 1),
            round(max(line["x1"] for line in body), 1),
            round(body[-1]["bottom"], 1),
        ],
        "extraction_method": "pdf_layout",
        "title": context["title"],
        "unit_line": context["unit_line"],
        "scale": scale,
        "scale_name": scale_name,
        "scale_source": "text" if scale != 1 else "default",
        "statement_type": statement_type,
        "section": section["name"] if section else None,
        "item": section["item"] if section else None,
        "columns": headers,
        "rows": rows,
        "row_count": len(rows),
        "column_count": len(columns),
    }

    consumed = set(range(header_start, end + 1))

    return table, consumed


def share_count_scale(unit_line: str) -> int | None:
    """
    Scale for share counts when the unit line gives one separately.
    """

    match = re.search(
        r"shares[^)]*?\b(?:in|reflected\s+in)\s+(thousands|millions)",
        unit_line or "",
        re.I,
    )

    if not match:
        return None

    return 1_000 if match.group(1).lower() == "thousands" else 1_000_000


SHARE_COUNT_RE = re.compile(
    r"^\s*(basic\s+|diluted\s+)?(weighted[- ]average\s+)?(number\s+of\s+)?"
    r"(common\s+)?shares\b",
    re.I,
)


def is_share_count(fact: dict) -> bool:
    """
    Rows that count shares: "Shares used in computing ..." / "Basic",
    "Weighted-average shares outstanding". Not "Common stock ...
    shares authorized", which is a dollar amount.
    """

    if fact["is_per_share"] or fact["is_percent"]:
        return False

    return bool(
        SHARE_COUNT_RE.match(fact["label"])
        or SHARE_COUNT_RE.match(fact["parent"] or "")
    )


# ============================================================
# PARAGRAPHS
# ============================================================

def join_lines(texts: list[str]) -> str:
    """
    Join wrapped lines, repairing hyphenation ("finan-" + "cial").
    """

    result = ""

    for text in texts:

        if result.endswith("-") and text[:1].islower():
            result = result[:-1] + text
        elif result:
            result += " " + text
        else:
            result = text

    return clean_text(result)


def build_paragraphs(lines: list[dict]) -> list[dict]:
    """
    Group consecutive text lines on a page into paragraphs.
    A new paragraph starts on a large vertical gap, a font size
    change, or after a short line that ends a sentence.
    """

    if not lines:
        return []

    gaps = [
        b["top"] - a["bottom"]
        for a, b in zip(lines, lines[1:])
        if 0 <= b["top"] - a["bottom"] < 30
    ]

    typical_gap = stats_lib.median(gaps) if gaps else 3.0
    full_width = max(line["x1"] for line in lines) - min(line["x0"] for line in lines)

    paragraphs = []
    current = [lines[0]]

    for previous, line in zip(lines, lines[1:]):

        gap = line["top"] - previous["bottom"]
        previous_width = previous["x1"] - previous["x0"]

        new_paragraph = (
            gap > typical_gap * 1.8 + 1.5
            or abs(line["size"] - previous["size"]) > 0.6
            or (
                previous["text"].endswith((".", ":", "?", "!"))
                and previous_width < full_width * 0.75
            )
            or detect_sec_section(line["text"]) is not None
            or detect_sec_section(previous["text"]) is not None
        )

        if new_paragraph:
            paragraphs.append(current)
            current = [line]
        else:
            current.append(line)

    paragraphs.append(current)

    return [
        {
            "text": join_lines([line["text"] for line in group]),
            "page": group[0]["page"],
            "size": group[0]["size"],
            "bold": group[0]["bold"],
        }
        for group in paragraphs
    ]


# ============================================================
# METADATA
# ============================================================

def detect_company(text: str) -> str | None:
    lowered = text.lower()
    hits = {
        company: len(re.findall(pattern, lowered))
        for company, pattern in COMPANY_PATTERNS.items()
    }
    best = max(hits, key=hits.get)
    return best if hits[best] else None


def detect_fiscal_year(text: str) -> int | None:
    match = FISCAL_YEAR_RE.search(text)
    return int(match.group(2)) if match else None


def detect_document_type(text: str) -> str:
    compact = re.sub(r"\s+", " ", text.upper())

    if re.search(r"FORM\s+10-K", compact):
        return "SEC Form 10-K"
    if re.search(r"FORM\s+10-Q", compact):
        return "SEC Form 10-Q"
    if re.search(r"FORM\s+20-F", compact):
        return "SEC Form 20-F"
    if "ANNUAL REPORT" in compact:
        return "Annual Report"

    return "Financial Document"


def build_metadata(
    pdf,
    source_file: Path,
    first_pages_text: str,
    company: str | None,
    year: str | None,
) -> dict:

    company_id = (company or detect_company(first_pages_text) or "unknown").lower()
    fiscal_year = int(year) if year else detect_fiscal_year(first_pages_text)

    return {
        "document_type": detect_document_type(first_pages_text),
        "company": COMPANY_NAMES.get(company_id, company_id.title()),
        "company_id": company_id,
        "fiscal_year": fiscal_year,
        "fiscal_year_source": "folder" if year else ("text" if fiscal_year else "unknown"),
        "source_format": "PDF",
        "source_file": source_file.name,
        "source_path": str(source_file),
        "title": (pdf.metadata or {}).get("Title", "") or "",
        "page_count": len(pdf.pages),
        "pdf_producer": (pdf.metadata or {}).get("Producer", ""),
        "processed_at": datetime.now().isoformat(),
    }


# ============================================================
# PARSE ONE PDF
# ============================================================

def parse_pdf(
    pdf_path: Path,
    company: str | None = None,
    year: str | None = None,
) -> tuple[dict, dict, list[dict]]:
    """
    Parse one PDF.

    Returns (document, tables_output, facts) where
        document       matches document_loader's document.json
        tables_output  matches table_extractor's tables.json
        facts          matches table_extractor's facts.jsonl (+ page)
    """

    print(f"[INFO] Loading PDF: {pdf_path}")

    with pdfplumber.open(pdf_path) as pdf:

        print(f"[INFO] Pages: {len(pdf.pages)}")

        pages_lines = []
        pages_without_text = []

        for page in pdf.pages:

            lines = build_lines(page)

            if not lines:
                pages_without_text.append(page.page_number)

            for line in lines:
                classify_line(line, page.width)

            pages_lines.append(lines)

        first_pages_text = "\n".join(
            line["text"] for lines in pages_lines[:3] for line in lines
        )

        metadata = build_metadata(pdf, pdf_path, first_pages_text, company, year)

    repeated = find_repeated_lines(pages_lines)

    sections = []
    seen_sections = set()
    paragraphs = []
    structured_tables = []
    raw_tables = []
    facts = []

    current_section = None
    paragraph_id = 0
    table_id = 0

    for lines in pages_lines:

        total = len(lines)

        lines = [
            line for position, line in enumerate(lines)
            if not is_page_furniture(line, repeated, position, total)
        ]

        if not lines:
            continue

        page_number = lines[0]["page"]

        # ---- tables first, so their lines are not paragraphs ----

        consumed: set[int] = set()
        page_tables = []

        for block in find_table_blocks(lines):

            # Section at the table position: last heading above it.
            section_here = current_section
            for line in lines[:block[0]]:
                found = detect_sec_section(line["text"])
                if found:
                    section_here = found

            table_id += 1

            table, used = build_table(lines, block, table_id, section_here, page_number)

            consumed |= used

            if table:
                page_tables.append(table)

        # ---- paragraphs and sections in reading order ----

        text_lines = [line for i, line in enumerate(lines) if i not in consumed]

        for paragraph in build_paragraphs(text_lines):

            text = paragraph["text"]

            section = detect_sec_section(text)

            if section:
                current_section = section

                key = (section["item"], section["name"])
                if key not in seen_sections:
                    seen_sections.add(key)
                    sections.append(
                        {
                            "heading": f"{section['item']}. {section['name']}",
                            "item": section["item"],
                            "section": section["name"],
                            "level": 1,
                            "page": page_number,
                        }
                    )
                continue

            if len(text) < MIN_PARAGRAPH_LENGTH:
                continue

            paragraph_id += 1

            paragraphs.append(
                {
                    "paragraph_id": paragraph_id,
                    "text": text,
                    "section": current_section["name"] if current_section else None,
                    "item": current_section["item"] if current_section else None,
                    "page": page_number,
                }
            )

        # ---- store tables ----

        for table in page_tables:

            structured_tables.append(table)

            table_facts = build_facts(table, metadata)
            shares_scale = share_count_scale(table["unit_line"])

            for fact in table_facts:
                fact["page"] = page_number
                fact["source_format"] = "PDF"

                # "(In millions, except number of shares, which are
                # reflected in thousands ...)"
                if shares_scale and is_share_count(fact):
                    fact["scale"] = shares_scale
                    fact["value_scaled"] = fact["value"] * shares_scale
            facts.extend(table_facts)

            # Raw form, as in document_loader's document.json
            header_row = [""] + [c["header"] for c in table["columns"]]
            raw_rows = [header_row] + [
                [row["label"]] + [v["raw"] if v else "" for v in row["values"]]
                for row in table["rows"]
            ]

            raw_tables.append(
                {
                    "table_id": table["table_id"],
                    "caption": table["title"],
                    "rows": raw_rows,
                    "row_count": len(raw_rows),
                    "column_count": len(header_row),
                    "page": page_number,
                }
            )

    section_counts = Counter(p["section"] for p in paragraphs if p["section"])

    document = {
        "metadata": metadata,
        "statistics": {
            "heading_count": len(sections),
            "paragraph_count": len(paragraphs),
            "table_count": len(raw_tables),
            "section_count": len(sections),
            "paragraphs_by_section": dict(section_counts),
            "page_count": metadata["page_count"],
            "pages_without_text": pages_without_text,
        },
        "sections": sections,
        "paragraphs": paragraphs,
        "tables": raw_tables,
    }

    tables_output = {
        "metadata": metadata,
        "statistics": {
            "financial_tables": len(structured_tables),
            "text_tables": 0,
            "facts": len(facts),
            "facts_with_xbrl": 0,
            "statement_types": dict(Counter(t["statement_type"] for t in structured_tables)),
        },
        "tables": structured_tables,
    }

    # A few empty pages (charts, separators) are normal. Many empty
    # pages mean a scanned PDF that needs OCR first.
    if len(pages_without_text) > 0.2 * metadata["page_count"]:
        print(
            f"[WARNING] {len(pages_without_text)} of {metadata['page_count']} pages "
            f"have no text layer. This looks like a scanned PDF; run OCR "
            f"(e.g. ocrmypdf) first."
        )
    elif pages_without_text:
        print(f"[INFO] Pages without text (images/blank): {pages_without_text}")

    return document, tables_output, facts


# ============================================================
# SAVE
# ============================================================

def save_outputs(
    document: dict,
    tables_output: dict,
    facts: list[dict],
    processed_dir: Path,
    tables_dir: Path,
    suffix: str = "",
) -> list[Path]:

    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        processed_dir / f"document{suffix}.json",
        tables_dir / f"tables{suffix}.json",
        tables_dir / f"facts{suffix}.jsonl",
    ]

    with paths[0].open("w", encoding="utf-8") as file:
        json.dump(document, file, indent=2, ensure_ascii=False)

    with paths[1].open("w", encoding="utf-8") as file:
        json.dump(tables_output, file, indent=2, ensure_ascii=False)

    with paths[2].open("w", encoding="utf-8") as file:
        for fact in facts:
            file.write(json.dumps(fact, ensure_ascii=False) + "\n")

    return paths


def print_summary(document: dict, tables_output: dict) -> None:

    meta = document["metadata"]
    stats = document["statistics"]
    table_stats = tables_output["statistics"]

    print(f"Company        : {meta['company']}")
    print(f"Fiscal year    : {meta['fiscal_year']} ({meta['fiscal_year_source']})")
    print(f"Document type  : {meta['document_type']}")
    print(f"Pages          : {meta['page_count']}")
    print(f"Sections       : {stats['section_count']}")
    print(f"Paragraphs     : {stats['paragraph_count']:,}")
    print(f"Tables         : {table_stats['financial_tables']}")
    print(f"Numeric facts  : {table_stats['facts']:,}")
    print(f"Statement types: {table_stats['statement_types']}")


# ============================================================
# BATCH MODE
# ============================================================

def find_raw_pdfs() -> list[tuple[str, str, Path]]:
    """
    Find PDFs under data/raw/<company>/<year>/.
    """

    found = []

    if not RAW_DIR.exists():
        return found

    for company_dir in sorted(RAW_DIR.iterdir()):

        if not company_dir.is_dir() or company_dir.name.lower() not in SUPPORTED_COMPANIES:
            continue

        for year_dir in sorted(company_dir.iterdir()):

            if not year_dir.is_dir() or year_dir.name not in SUPPORTED_YEARS:
                continue

            for pdf_file in sorted(year_dir.glob("*.pdf")):
                found.append((company_dir.name.lower(), year_dir.name, pdf_file))

    return found


def has_html_filing(company: str, year: str) -> bool:
    folder = RAW_DIR / company / year
    return any(folder.glob("*.htm*"))


def process_one(
    pdf_path: Path,
    company: str | None,
    year: str | None,
    output_dir: Path | None,
) -> bool:

    print()
    print("=" * 70)
    print(f"PDF: {pdf_path.name}")
    print("=" * 70)

    try:
        document, tables_output, facts = parse_pdf(pdf_path, company, year)
    except Exception as error:
        print(f"[ERROR] {pdf_path}: {type(error).__name__}: {error}")
        return False

    meta = document["metadata"]
    company_id = meta["company_id"]
    fiscal_year = str(meta["fiscal_year"] or "unknown")

    if output_dir:
        processed_dir = output_dir / company_id / fiscal_year
        tables_dir = processed_dir
        suffix = ""
    else:
        processed_dir = PROCESSED_DIR / company_id / fiscal_year
        tables_dir = TABLES_DIR / company_id / fiscal_year
        # Never overwrite the HTML pipeline's outputs.
        suffix = "_pdf" if has_html_filing(company_id, fiscal_year) else ""

    paths = save_outputs(document, tables_output, facts, processed_dir, tables_dir, suffix)

    print_summary(document, tables_output)

    print("[SUCCESS] Saved:")
    for path in paths:
        print(f"          {path}")

    return True


def main():

    parser = argparse.ArgumentParser(description="FinSage PDF parser")
    parser.add_argument("--file", type=Path, help="Parse a single PDF")
    parser.add_argument("--company", help="Company id, e.g. apple (detected if omitted)")
    parser.add_argument("--year", help="Fiscal year, e.g. 2025 (detected if omitted)")
    parser.add_argument("--output-dir", type=Path, help="Write outputs here instead of data/")
    args = parser.parse_args()

    print()
    print("=" * 70)
    print("FinSage - PDF INGESTION")
    print("=" * 70)

    if args.file:
        ok = process_one(args.file, args.company, args.year, args.output_dir)
        sys.exit(0 if ok else 1)

    pdfs = find_raw_pdfs()

    if not pdfs:
        print()
        print("[INFO] No PDF filings found under data/raw/<company>/<year>/.")
        print("       Use --file to parse a PDF stored elsewhere.")
        return

    results = {
        f"{company}/{year}/{path.name}": process_one(path, company, year, args.output_dir)
        for company, year, path in pdfs
    }

    print()
    print("=" * 70)
    print("PDF INGESTION COMPLETE")
    print("=" * 70)

    for name, ok in results.items():
        print(f"  [{'OK' if ok else 'FAILED'}] {name}")


if __name__ == "__main__":
    main()
