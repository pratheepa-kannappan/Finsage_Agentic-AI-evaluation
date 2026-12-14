"""
FinSage - Structured Financial Table Extractor (Phase 1)

Purpose
-------
Turn raw SEC 10-K HTML/iXBRL tables into structured financial data:

    Raw HTML table
          |
    Table extractor
          |
    Title + headers + rows + units + values
          |
    Structured table JSON

Why it re-reads the raw HTML
----------------------------
document.json stores each row as a flat list of cell strings. That
loses `colspan`, so values no longer line up with their column
headers (for example "$" and "307,003" are separate cells, and the
header "September 27, 2025" spans three columns). This module rebuilds
the true column grid from the HTML.

What it produces for every table
--------------------------------
- title, unit line and scale ("In millions" -> 1,000,000)
- SEC section (Item 7, Item 8, ...) the table belongs to
- statement type (income statement, balance sheet, cash flow, ...)
- logical columns with headers and detected fiscal year
- rows with label, parent label, and parsed numeric values
- iXBRL concept for each value when the filing tags it
  (for example us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax)

Output
------
    data/tables/<company>/<year>/tables.json   structured tables
    data/tables/<company>/<year>/facts.jsonl   one numeric fact per line

facts.jsonl is the flat form used later by GraphRAG (Phase 3) and
numeric verification (Phase 5).

Run from the FinSage root:

    python src/ingestion/table_extractor.py
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup, Tag

# Allow "python src/ingestion/table_extractor.py" and package imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from document_loader import (  # noqa: E402
    PROJECT_ROOT,
    clean_text,
    detect_sec_section,
    element_text,
    extract_metadata,
    find_raw_filings,
    load_html,
)


# ============================================================
# PATHS
# ============================================================

TABLES_DIR = PROJECT_ROOT / "data" / "tables"


# ============================================================
# PATTERNS
# ============================================================

# A numeric cell: 307,003  (1,234)  12.5  -45  2.1%  $ 3.65
NUMBER_RE = re.compile(
    r"^\(?\s*[-−]?\s*\$?\s*\(?\s*\d[\d,]*(\.\d+)?\s*\)?\s*%?\s*\)?$"
)

# Cells that mean "zero / not applicable"
DASH_VALUES = {"—", "–", "-", "--", "‒"}

# Cells that are only formatting fragments
SYMBOL_CELLS = {"$", "%", ")", "(", "€", "£"}

SCALE_PATTERNS = [
    (re.compile(r"\bin\s+billions\b", re.I), 1_000_000_000, "billions"),
    (re.compile(r"\bin\s+millions\b", re.I), 1_000_000, "millions"),
    (re.compile(r"\bin\s+thousands\b", re.I), 1_000, "thousands"),
]

YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")

# Matched against the compact title (lowercase letters only), because
# Microsoft splits words across spans ("INC OME STATEMENTS").
STATEMENT_TYPES = [
    ("comprehensive_income", r"statementsofcomprehensive(income|loss)|^(consolidated)?comprehensive(income|loss)statements?$"),
    ("income_statement", r"statementsof(operations|income|earnings)|^(consolidated)?incomestatements?$"),
    ("balance_sheet", r"^(consolidated)?balancesheets?$|statementsoffinancialposition"),
    ("cash_flow", r"statementsofcashflows?|^(consolidated)?cashflowsstatements?$"),
    ("stockholders_equity", r"(stockholders|shareholders)equity"),
]

# Primary statements have short titles; longer text that merely
# mentions "balance sheet" is a note table.
MAX_STATEMENT_TITLE_LENGTH = 70

# Page furniture that must never become a table title.
IGNORED_TITLE_RE = re.compile(
    r"^(table\s+of\s+contents|index|part\s+[ivx]+|item\s*\d+[a-c]?\.?|page\s*\d+|\d+|\(?\d+\)?)$"
    # Page footers such as "Apple Inc. | 2025 Form 10-K | 54"
    r"|\|\s*(19|20)\d{2}\s+form\s+10-k\s*\|\s*\d+$",
    re.I,
)

MAX_TITLE_LENGTH = 200
TITLE_LOOKBACK = 8


# ============================================================
# NUMBER PARSING
# ============================================================

def is_numeric_cell(text: str) -> bool:
    text = text.strip()

    if not text:
        return False

    if text in DASH_VALUES:
        return True

    return bool(NUMBER_RE.match(text))


def parse_number(text: str) -> float | None:
    """
    "(1,234)" -> -1234.0,  "12.5%" -> 12.5,  "—" -> 0.0
    """

    text = text.strip()

    if not text:
        return None

    if text in DASH_VALUES:
        return 0.0

    negative = "(" in text or text.startswith(("-", "−"))

    digits = re.sub(r"[^\d.]", "", text)

    if not digits or digits == ".":
        return None

    try:
        value = float(digits)
    except ValueError:
        return None

    return -value if negative else value


# ============================================================
# GRID CONSTRUCTION
# ============================================================

def build_grid(table: Tag) -> list[list[dict]]:
    """
    Expand colspans so every row is aligned on the same columns.

    Each row is a list of cells:
        {"text", "start", "end", "tag"}
    where start/end are inclusive grid column indexes.
    Rowspans are rare in 10-K tables and are ignored.
    """

    grid = []

    for tr in table.find_all("tr"):

        # Skip rows that belong to a nested table.
        if tr.find_parent("table") is not table:
            continue

        column = 0
        row = []

        for cell in tr.find_all(["td", "th"], recursive=False):

            try:
                span = max(1, int(cell.get("colspan", 1)))
            except ValueError:
                span = 1

            row.append(
                {
                    "text": element_text(cell),
                    "start": column,
                    "end": column + span - 1,
                    "tag": cell,
                }
            )

            column += span

        grid.append(row)

    return grid


def merge_value_fragments(row: list[dict]) -> list[dict]:
    """
    Join "$" / "(" / ")" / "%" fragment cells into the neighbouring
    number so each value becomes one cell with a combined span.
    """

    merged = []

    for cell in row:

        text = cell["text"]

        if not text:
            continue

        if text in SYMBOL_CELLS and merged and text in {")", "%"}:
            previous = merged[-1]
            if previous["is_value"]:
                previous["text"] += text
                previous["end"] = cell["end"]
                continue

        merged.append(
            {
                **cell,
                "is_value": is_numeric_cell(text),
                "is_symbol": text in SYMBOL_CELLS,
            }
        )

    # Attach leading "$" or "(" to the following number.
    result = []

    for i, cell in enumerate(merged):

        if cell["is_symbol"] and i + 1 < len(merged) and merged[i + 1]["is_value"]:
            merged[i + 1]["start"] = cell["start"]
            if cell["text"] == "(":
                merged[i + 1]["text"] = "(" + merged[i + 1]["text"]
            continue

        if cell["is_symbol"]:
            continue

        result.append(cell)

    return result


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_value_columns(rows: list[list[dict]]) -> list[tuple[int, int]]:
    """
    Cluster the grid spans of value cells across all rows into
    logical columns. Overlapping spans belong to the same column.
    """

    spans = sorted(
        (cell["start"], cell["end"])
        for row in rows
        for cell in row
        if cell["is_value"]
    )

    columns: list[list[int]] = []

    for start, end in spans:

        if columns and start <= columns[-1][1]:
            columns[-1][1] = max(columns[-1][1], end)
        else:
            columns.append([start, end])

    return [tuple(c) for c in columns]


def column_index(cell: dict, columns: list[tuple[int, int]]) -> int | None:
    for i, (start, end) in enumerate(columns):
        if cell["start"] <= end and cell["end"] >= start:
            return i
    return None


def build_headers(
    header_rows: list[list[dict]],
    columns: list[tuple[int, int]],
) -> list[dict]:
    """
    For each logical column, stack the header texts whose span
    overlaps it. "Years ended" + "September 27, 2025" becomes
    "Years ended | September 27, 2025".
    """

    headers = []

    for start, end in columns:

        parts = []

        for row in header_rows:
            for cell in row:
                if (
                    cell["text"]
                    and cell["start"] <= end
                    and cell["end"] >= start
                    and cell["text"] not in parts
                ):
                    parts.append(cell["text"])

        header = " | ".join(parts)

        years = YEAR_RE.findall(header)
        year_match = YEAR_RE.search(header.split("|")[-1]) or YEAR_RE.search(header)

        headers.append(
            {
                "header": header,
                "period_year": int(year_match.group(0)) if year_match else None,
                "has_year": bool(years),
            }
        )

    return headers


# ============================================================
# TITLE, UNITS, STATEMENT TYPE
# ============================================================

def find_context(table: Tag) -> dict:
    """
    Look at the short text blocks just before the table to find its
    title and unit line, e.g.

        CONSOLIDATED STATEMENTS OF OPERATIONS
        (In millions, except ... per-share amounts)
    """

    ancestors = set(id(p) for p in table.parents)

    texts = []

    for element in table.find_all_previous(["p", "div"]):

        if id(element) in ancestors:
            continue

        # Use only leaf-like blocks to avoid giant containers.
        if element.find(["p", "div", "table"]):
            continue

        text = element_text(element)

        if not text or IGNORED_TITLE_RE.match(text):
            continue

        if len(text) > MAX_TITLE_LENGTH:
            # A long paragraph means we have left the table header area.
            texts.append(text)
            break

        texts.append(text)

        if len(texts) >= TITLE_LOOKBACK:
            break

    unit_line = ""
    title = ""

    for text in texts:

        if len(text) > MAX_TITLE_LENGTH:
            # Paragraph introducing the table; use its tail if no title.
            # Its last sentence usually introduces the table.
            if not title:
                sentences = re.split(r"(?<=[.:])\s+(?=[A-Z(])", text)
                title = sentences[-1]
                if len(title) > MAX_TITLE_LENGTH:
                    # Keep the end, starting at a word boundary.
                    tail = title[-MAX_TITLE_LENGTH:]
                    title = tail.split(" ", 1)[-1]
            break

        if not unit_line and re.search(r"\bin\s+(millions|thousands|billions)\b", text, re.I):
            unit_line = text
            continue

        if not title and not is_numeric_cell(text):
            title = text

    return {
        "title": title,
        "unit_line": unit_line,
        "preceding_text": texts[:3],
    }


def detect_scale(*texts: str) -> tuple[int, str]:
    for text in texts:
        for pattern, scale, name in SCALE_PATTERNS:
            if text and pattern.search(text):
                return scale, name
    return 1, "units"


def detect_statement_type(title: str, section_item: str | None) -> str:
    compact = re.sub(r"[^a-z]", "", title.lower())

    if len(title) <= MAX_STATEMENT_TITLE_LENGTH:
        for statement, pattern in STATEMENT_TYPES:
            if re.search(pattern, compact):
                return statement

    if section_item == "Item 15":
        return "exhibit_index"

    if "segment" in compact:
        return "segment"

    if section_item == "Item 8":
        return "financial_note"

    if section_item == "Item 7":
        return "mdna"

    return "other"


# ============================================================
# iXBRL
# ============================================================

def is_currency_unit(unit_ref: str | None) -> bool:
    """
    "usd", "U_USD" -> True;  "usdPerShare", "U_shares", "pure" -> False
    """

    unit = (unit_ref or "").lower()

    return "usd" in unit and "share" not in unit and "per" not in unit


def xbrl_fact(cell_tag: Tag) -> dict | None:
    """
    Read the iXBRL tag inside a value cell, if any.
    """

    fact = cell_tag.find("ix:nonfraction")

    if fact is None:
        return None

    return {
        "concept": fact.get("name"),
        "context_ref": fact.get("contextref"),
        "unit_ref": fact.get("unitref"),
        "decimals": fact.get("decimals"),
        "scale": fact.get("scale"),
        "sign": fact.get("sign"),
    }


# ============================================================
# SINGLE TABLE
# ============================================================

def extract_table(
    table: Tag,
    table_id: int,
    section: dict | None,
) -> dict | None:
    """
    Convert one HTML table into a structured table, or return None
    when it is a layout table (table of contents, checkboxes, ...).
    """

    grid = build_grid(table)

    rows = [merge_value_fragments(row) for row in grid]
    rows = [row for row in rows if row]

    if not rows:
        return None

    # Table of contents: many rows starting with "Item N." and a page
    # number column.
    item_rows = sum(
        1 for row in rows
        if re.match(r"(?i)^item\s*\d", row[0]["text"])
    )
    if item_rows >= 5:
        return None

    value_rows = [r for r in rows if any(c["is_value"] for c in r)]

    # Text-only table: keep as text (useful for RAG), no values.
    if len(value_rows) < 2:

        text_rows = [[c["text"] for c in row] for row in rows]

        if sum(len(r) for r in text_rows) < 4:
            return None

        # Tables of contents: mostly "Item X." rows with page numbers.
        joined = " ".join(" ".join(r) for r in text_rows).lower()
        if joined.count("item ") >= 5:
            return None

        context = find_context(table)

        return {
            "table_id": table_id,
            "table_type": "text",
            "title": context["title"],
            "section": section["name"] if section else None,
            "item": section["item"] if section else None,
            "rows": text_rows,
        }

    columns = detect_value_columns(rows)

    if not columns:
        return None

    first_value_row = rows.index(value_rows[0])

    # Header rows: rows above the first value row, plus value rows
    # whose "numbers" are all years (e.g. a "2025  2024" header row).
    header_rows = rows[:first_value_row]
    body_rows = rows[first_value_row:]

    while body_rows and all(
        (not c["is_value"]) or re.fullmatch(r"(19|20)\d{2}", c["text"])
        for c in body_rows[0]
    ) and any(c["is_value"] for c in body_rows[0]):
        for c in body_rows[0]:
            c["is_value"] = False
        header_rows.append(body_rows.pop(0))

    columns = detect_value_columns(body_rows) or columns

    headers = build_headers(header_rows, columns)

    context = find_context(table)

    # Include label-column header cells: Microsoft writes
    # "(In millions, except percentages)" there.
    header_text = " ".join(
        cell["text"] for row in header_rows for cell in row
    )

    scale, scale_name = detect_scale(
        context["unit_line"],
        context["title"],
        header_text,
    )

    statement_type = detect_statement_type(
        context["title"],
        section["item"] if section else None,
    )

    structured_rows = []
    parent_label = None

    for row in body_rows:

        label_parts = [
            c["text"] for c in row
            if not c["is_value"] and column_index(c, columns) is None
        ]

        label = " ".join(label_parts).strip()

        values: list[dict | None] = [None] * len(columns)

        for cell in row:

            if not cell["is_value"]:
                continue

            index = column_index(cell, columns)

            if index is None:
                continue

            raw = cell["text"]
            number = parse_number(raw)
            fact = xbrl_fact(cell["tag"])

            # "value" is what the filing displays, so it can be cited.
            # iXBRL sign="-" flips the tagged fact (e.g. a decrease in
            # receivables shown as 1,271), kept separately.
            xbrl_value = None
            if fact and number is not None:
                xbrl_value = -abs(number) if fact.get("sign") == "-" else abs(number)

            is_percent = raw.endswith("%") or "%" in label

            # "Basic" / "Diluted" under "Earnings per share:" are
            # per-share; share counts are not.
            context_text = f"{label} {parent_label or ''}"
            is_per_share = bool(
                re.search(r"per[\s-]+(share|unit)|\beps\b", context_text, re.I)
            ) and not re.match(
                r"(?i)\s*(weighted[- ]average\s+)?shares\b", parent_label or label
            )

            values[index] = {
                "raw": raw,
                "value": number,
                "xbrl_value": xbrl_value,
                "is_percent": is_percent,
                "is_per_share": is_per_share,
                "xbrl": fact,
            }

        has_values = any(v is not None for v in values)

        # A label-only row such as "Net sales:" starts a group.
        if not has_values:
            if label:
                parent_label = label.rstrip(":").strip()
                structured_rows.append(
                    {"label": label, "parent": None, "is_group_header": True, "values": values}
                )
            continue

        structured_rows.append(
            {
                "label": label,
                "parent": parent_label,
                "is_group_header": False,
                "is_total": label.lower().startswith("total"),
                "values": values,
            }
        )

        # A "Total ..." row closes the current group.
        if label.lower().startswith("total"):
            parent_label = None

    # iXBRL scale on currency values is authoritative; the unit line is
    # only a fallback (Microsoft places it where we cannot see it).
    xbrl_scales = Counter(
        int(v["xbrl"]["scale"])
        for row in structured_rows
        for v in row["values"]
        if v and v["xbrl"] and v["xbrl"].get("scale") not in (None, "")
        and is_currency_unit(v["xbrl"].get("unit_ref"))
    )

    if xbrl_scales:
        exponent = xbrl_scales.most_common(1)[0][0]
        scale = 10 ** exponent
        scale_name = {0: "units", 3: "thousands", 6: "millions", 9: "billions"}.get(
            exponent, f"1e{exponent}"
        )
        scale_source = "xbrl"
    else:
        scale_source = "text" if scale != 1 else "default"

    return {
        "table_id": table_id,
        "table_type": "financial",
        "title": context["title"],
        "unit_line": context["unit_line"],
        "scale": scale,
        "scale_name": scale_name,
        "scale_source": scale_source,
        "statement_type": statement_type,
        "section": section["name"] if section else None,
        "item": section["item"] if section else None,
        "columns": headers,
        "rows": structured_rows,
        "row_count": len(structured_rows),
        "column_count": len(columns),
    }


# ============================================================
# WHOLE FILING
# ============================================================

def iter_tables_with_sections(soup: BeautifulSoup):
    """
    Walk the document in order, tracking the current SEC section
    from headings, and yield (table, section) pairs.
    Nested tables are skipped.
    """

    current = None

    for element in soup.find_all(["p", "div", "table"]):

        if element.find_parent("table") is not None:
            continue

        # detect_sec_section rejects long text, so large containers
        # are ignored cheaply.
        section = detect_sec_section(element_text(element))

        if section:
            current = section
            # Amazon lays out "Item 1. | Business" as a small table.
            continue

        if element.name == "table":
            yield element, current


def build_facts(table: dict, metadata: dict) -> list[dict]:
    """
    Flatten a financial table into one record per numeric value.
    """

    facts = []

    for row_index, row in enumerate(table["rows"]):

        if row.get("is_group_header"):
            continue

        for column_index_, cell in enumerate(row["values"]):

            if cell is None or cell["value"] is None:
                continue

            column = table["columns"][column_index_]

            xbrl = cell["xbrl"] or {}

            # Per-value iXBRL scale is exact (shares in thousands,
            # per-share amounts unscaled). Otherwise use the table
            # scale for currency amounts only.
            if xbrl.get("scale") not in (None, ""):
                scale = 10 ** int(xbrl["scale"])
            elif cell["is_percent"] or cell["is_per_share"]:
                scale = 1
            else:
                scale = table["scale"]

            facts.append(
                {
                    "company": metadata["company_id"],
                    "filing_year": metadata["fiscal_year"],
                    "table_id": table["table_id"],
                    "table_title": table["title"],
                    "statement_type": table["statement_type"],
                    "item": table["item"],
                    "row_index": row_index,
                    "column_index": column_index_,
                    "label": row["label"],
                    "parent": row["parent"],
                    "column": column["header"],
                    "period_year": column["period_year"],
                    "raw": cell["raw"],
                    "value": cell["value"],
                    "scale": scale,
                    "value_scaled": cell["value"] * scale,
                    "unit": xbrl.get("unit_ref"),
                    "is_percent": cell["is_percent"],
                    "is_per_share": cell["is_per_share"],
                    "xbrl_value_scaled": (
                        cell["xbrl_value"] * scale
                        if cell.get("xbrl_value") is not None
                        else None
                    ),
                    "xbrl_concept": xbrl.get("concept"),
                    "xbrl_context": xbrl.get("context_ref"),
                }
            )

    return facts


def process_filing(company: str, year: str, input_file: Path) -> dict:

    print()
    print("=" * 70)
    print(f"TABLES: {company.upper()} {year}")
    print("=" * 70)

    soup = load_html(input_file)

    metadata = extract_metadata(soup, company, year, input_file)

    tables = []
    facts = []
    skipped = 0

    for table_id, (table, section) in enumerate(
        iter_tables_with_sections(soup),
        start=1,
    ):

        structured = extract_table(table, table_id, section)

        if structured is None:
            skipped += 1
            continue

        tables.append(structured)

        if structured["table_type"] == "financial":
            facts.extend(build_facts(structured, metadata))

    financial = [t for t in tables if t["table_type"] == "financial"]

    statement_counts = Counter(t["statement_type"] for t in financial)

    output_dir = TABLES_DIR / company / year
    output_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "metadata": {
            **metadata,
            "processed_at": datetime.now().isoformat(),
        },
        "statistics": {
            "html_tables": len(tables) + skipped,
            "financial_tables": len(financial),
            "text_tables": len(tables) - len(financial),
            "skipped_layout_tables": skipped,
            "facts": len(facts),
            "facts_with_xbrl": sum(1 for f in facts if f["xbrl_concept"]),
            "statement_types": dict(statement_counts),
        },
        "tables": tables,
    }

    with (output_dir / "tables.json").open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)

    with (output_dir / "facts.jsonl").open("w", encoding="utf-8") as file:
        for fact in facts:
            file.write(json.dumps(fact, ensure_ascii=False) + "\n")

    stats = output["statistics"]

    print(f"[INFO] Financial tables : {stats['financial_tables']}")
    print(f"[INFO] Text tables      : {stats['text_tables']}")
    print(f"[INFO] Layout skipped   : {stats['skipped_layout_tables']}")
    print(f"[INFO] Numeric facts    : {stats['facts']:,} "
          f"({stats['facts_with_xbrl']:,} with XBRL concept)")
    print(f"[INFO] Statement types  : {stats['statement_types']}")
    print(f"[SUCCESS] Saved: {output_dir}")

    return stats


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("FinSage - STRUCTURED TABLE EXTRACTION")
    print("=" * 70)

    filings = find_raw_filings()

    summary = {}
    failed = []

    for company, year, input_file in filings:
        try:
            summary[f"{company}/{year}"] = process_filing(company, year, input_file)
        except Exception as error:  # keep going for the other filings
            print(f"[ERROR] {company} {year}: {type(error).__name__}: {error}")
            failed.append(f"{company}/{year}")

    print()
    print("=" * 70)
    print("TABLE EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"{'Filing':<18}{'Financial':>10}{'Text':>7}{'Facts':>9}{'XBRL':>8}")

    for filing, stats in summary.items():
        print(
            f"{filing:<18}{stats['financial_tables']:>10}"
            f"{stats['text_tables']:>7}{stats['facts']:>9,}"
            f"{stats['facts_with_xbrl']:>8,}"
        )

    print(f"\nSucceeded: {len(summary)}   Failed: {len(failed)}")

    for filing in failed:
        print(f"  [FAILED] {filing}")


if __name__ == "__main__":
    main()
