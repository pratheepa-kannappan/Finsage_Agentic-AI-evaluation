"""
FinSage - SEC 10-K Document Loader

Purpose
-------
Automatically processes all SEC 10-K HTML filings stored under:

    data/raw/<company>/<year>/

Supported companies:
    Amazon
    Apple
    Microsoft

Supported years:
    2024
    2025

The loader:

1. Finds HTML/HTM filings automatically
2. Loads SEC/iXBRL HTML
3. Removes scripts/styles/navigation noise
4. Extracts SEC filing sections
5. Extracts headings
6. Extracts paragraphs
7. Extracts raw tables
8. Saves structured JSON

Output:

    data/processed/<company>/<year>/document.json

Example:

    data/
    ├── raw/
    │   ├── amazon/
    │   │   ├── 2024/
    │   │   └── 2025/
    │   ├── apple/
    │   │   ├── 2024/
    │   │   └── 2025/
    │   └── microsoft/
    │       ├── 2024/
    │       └── 2025/
    │
    └── processed/
        ├── amazon/
        │   ├── 2024/
        │   └── 2025/
        ├── apple/
        │   ├── 2024/
        │   └── 2025/
        └── microsoft/
            ├── 2024/
            └── 2025/

Run from the FinSage root:

    python src/ingestion/document_loader.py
"""


from __future__ import annotations

import codecs
import json
import re
from pathlib import Path
from datetime import datetime

from bs4 import BeautifulSoup, Comment, NavigableString, Tag


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


# ============================================================
# SUPPORTED COMPANIES AND YEARS
# ============================================================

SUPPORTED_COMPANIES = {
    "amazon",
    "apple",
    "microsoft",
}

SUPPORTED_YEARS = {
    "2024",
    "2025",
}


# ============================================================
# SECTION DEFINITIONS
# ============================================================

"""
SEC 10-K filings use standardized Item numbers.

Headings are matched on a "compact" form of the text: lowercase,
letters and digits only. This is needed because some filings
(Microsoft) split heading words across styled <span> elements, which
produces text such as "ITEM 1. B USINESS" or "MANAGEMENTS".

A heading must START with "item <number><title key>" and be short.
This prevents body paragraphs that merely cross-reference an Item
(for example "see Item 8 of this Form 10-K") from being treated as
headings.
"""

SEC_SECTIONS = [
    {"item": "Item 1",  "name": "Business",                                   "key": "business"},
    {"item": "Item 1A", "name": "Risk Factors",                               "key": "riskfactors"},
    {"item": "Item 1B", "name": "Unresolved Staff Comments",                  "key": "unresolvedstaffcomments"},
    {"item": "Item 1C", "name": "Cybersecurity",                              "key": "cybersecurity"},
    {"item": "Item 2",  "name": "Properties",                                 "key": "properties"},
    {"item": "Item 3",  "name": "Legal Proceedings",                          "key": "legalproceedings"},
    {"item": "Item 4",  "name": "Mine Safety Disclosures",                    "key": "minesafety"},
    {"item": "Item 5",  "name": "Market for Registrant's Common Equity",      "key": "marketfor"},
    {"item": "Item 6",  "name": "Reserved",                                   "key": "reserved"},
    {"item": "Item 7",  "name": "Management's Discussion and Analysis",       "key": "management"},
    {"item": "Item 7A", "name": "Quantitative and Qualitative Disclosures About Market Risk", "key": "quantitative"},
    {"item": "Item 8",  "name": "Financial Statements and Supplementary Data", "key": "financialstatements"},
    {"item": "Item 9",  "name": "Changes in and Disagreements with Accountants", "key": "changesin"},
    {"item": "Item 9A", "name": "Controls and Procedures",                    "key": "controlsandprocedures"},
    {"item": "Item 9B", "name": "Other Information",                          "key": "otherinformation"},
    {"item": "Item 9C", "name": "Disclosure Regarding Foreign Jurisdictions", "key": "disclosure"},
    {"item": "Item 10", "name": "Directors, Executive Officers and Corporate Governance", "key": "directors"},
    {"item": "Item 11", "name": "Executive Compensation",                     "key": "executivecompensation"},
    {"item": "Item 12", "name": "Security Ownership",                         "key": "securityownership"},
    {"item": "Item 13", "name": "Certain Relationships and Related Transactions", "key": "certainrelationships"},
    {"item": "Item 14", "name": "Principal Accountant Fees and Services",     "key": "principalaccount"},
    {"item": "Item 15", "name": "Exhibits and Financial Statement Schedules", "key": "exhibit"},
    {"item": "Item 16", "name": "Form 10-K Summary",                          "key": "form10ksummary"},
]

for _section in SEC_SECTIONS:
    _section["compact"] = (
        _section["item"].lower().replace(" ", "")
        + _section["key"]
    )

MAX_HEADING_LENGTH = 200


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text: str) -> str:
    """
    Normalize extracted HTML text.
    """

    if not text:
        return ""

    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Tags that start a new block of text. Inline tags such as <span> are
# joined WITHOUT a space, because filings split single words across
# styled spans ("B" + "USINESS", "Novem" + "ber").
BLOCK_TAGS = {
    "p", "div", "td", "th", "tr", "li", "br", "table",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
}


def element_text(element: Tag) -> str:
    """
    Extract readable text from an element: inline fragments are
    concatenated, block elements are separated by a space.
    """

    if element is None:
        return ""

    parts = []

    for node in element.descendants:

        if isinstance(node, Comment):
            continue

        if isinstance(node, NavigableString):
            parts.append(str(node))

        elif isinstance(node, Tag) and node.name in BLOCK_TAGS:
            parts.append(" ")

    return clean_text("".join(parts))


def normalize_for_matching(text: str) -> str:
    """
    Create normalized text for section matching.
    """

    text = clean_text(text).lower()

    # Normalize curly apostrophes
    text = text.replace("’", "'")

    return text


# ============================================================
# SECTION DETECTION
# ============================================================

def compact_text(text: str) -> str:
    """
    Lowercase and keep only letters and digits.
    "ITEM 1. B USINESS" -> "item1business"
    """

    return re.sub(r"[^a-z0-9]", "", clean_text(text).lower())


def detect_sec_section(text: str) -> dict | None:
    """
    Detect an SEC Item heading.

    Returns {"item": "Item 7", "name": "..."} when the text is a
    heading, otherwise None.
    """

    cleaned = clean_text(text)

    if not cleaned or len(cleaned) > MAX_HEADING_LENGTH:
        return None

    compact = compact_text(cleaned)

    # Headings are sometimes prefixed with "PART II".
    compact = re.sub(r"^part(iv|iii|ii|i)(?=item)", "", compact)

    for section in SEC_SECTIONS:

        if compact.startswith(section["compact"]):
            return {
                "item": section["item"],
                "name": section["name"],
            }

    return None


# ============================================================
# HTML LOADING
# ============================================================

# Number of bytes repaired in the most recent decode.
_CP1252_COUNTER = [0]


def _cp1252_fallback(error: UnicodeDecodeError):
    """
    codecs error handler: decode invalid UTF-8 bytes as Windows-1252.
    """

    bad = error.object[error.start:error.end]
    _CP1252_COUNTER[0] += len(bad)

    return bad.decode("cp1252", errors="replace"), error.end


codecs.register_error("cp1252_fallback", _cp1252_fallback)


def load_html(file_path: Path) -> BeautifulSoup:
    """
    Load SEC HTML/iXBRL document.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"HTML file not found:\n{file_path}"
        )

    print(f"[INFO] Loading:")
    print(f"       {file_path}")

    # These files are mostly UTF-8 but contain stray Windows-1252
    # bytes (0x92 = ’, 0x97 = —). Decoding with errors="ignore"
    # silently dropped apostrophes and the dashes that mean zero in
    # financial tables. Decode UTF-8 and repair only invalid bytes.
    raw_bytes = file_path.read_bytes()

    _CP1252_COUNTER[0] = 0
    html = raw_bytes.decode("utf-8", errors="cp1252_fallback")

    repaired = _CP1252_COUNTER[0]
    if repaired:
        print(f"[INFO] Repaired {repaired:,} Windows-1252 byte(s)")

    print(
        f"[INFO] HTML size: "
        f"{len(html):,} characters"
    )

    # Pass clean UTF-8 bytes with an explicit encoding. The files
    # declare charset=windows-1252, and lxml mis-parses the decoded
    # string (only 6 of 85 Microsoft tables survived).
    soup = BeautifulSoup(
        html.encode("utf-8"),
        "lxml",
        from_encoding="utf-8",
    )

    # Remove elements that should not enter RAG
    unwanted_tags = [
        "script",
        "style",
        "noscript",
        "svg",
        "iframe",
        "form",
        "canvas",
    ]

    for tag_name in unwanted_tags:

        for tag in soup.find_all(tag_name):
            tag.decompose()

    # The iXBRL header (hidden facts, contexts, units) is never
    # displayed and would leak XBRL member names into the text.
    for tag in soup.find_all("ix:header"):
        tag.decompose()

    return soup


# ============================================================
# DOCUMENT METADATA
# ============================================================

def extract_metadata(
    soup: BeautifulSoup,
    company: str,
    year: str,
    source_file: Path,
) -> dict:
    """
    Create metadata for one filing.
    """

    title = ""

    if soup.title:
        title = element_text(soup.title)

    company_names = {
        "amazon": "Amazon.com, Inc.",
        "apple": "Apple Inc.",
        "microsoft": "Microsoft Corporation",
    }

    return {
        "document_type": "SEC Form 10-K",
        "company": company_names.get(
            company.lower(),
            company.title(),
        ),
        "company_id": company.lower(),
        "fiscal_year": int(year),
        "source_format": "HTML/iXBRL",
        "source_file": source_file.name,
        "source_path": str(source_file),
        "title": title,
        "processed_at": datetime.now().isoformat(),
    }


# ============================================================
# SEC SECTION HEADINGS
# ============================================================

def extract_sec_headings(
    soup: BeautifulSoup,
) -> list[dict]:
    """
    Extract SEC Item headings from the HTML.

    Unlike the previous version, this does not depend only
    on <h1>-<h6> tags.

    It searches paragraphs/divisions/spans for SEC Item
    patterns.
    """

    headings = []

    seen = set()

    # We examine common text-bearing elements.
    tags = soup.find_all(
        [
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "p",
            "div",
            "span",
            "td",
        ]
    )

    for tag in tags:

        text = element_text(tag)

        if not text:
            continue

        # Avoid enormous parent divs.
        if len(text) > 500:
            continue

        section = detect_sec_section(text)

        if section is None:
            continue

        key = (
            section["item"],
            section["name"],
        )

        if key in seen:
            continue

        seen.add(key)

        headings.append(
            {
                "heading": (
                    f"{section['item']}. "
                    f"{section['name']}"
                ),
                "item": section["item"],
                "section": section["name"],
                "level": 1,
            }
        )

    return headings


# ============================================================
# PARAGRAPH EXTRACTION
# ============================================================

def extract_paragraphs(
    soup: BeautifulSoup,
) -> list[dict]:
    """
    Extract paragraphs while assigning them to the current
    SEC Item section.
    """

    paragraphs = []

    current_section = None

    paragraph_id = 0

    # Prefer actual paragraph elements.
    paragraph_tags = soup.find_all("p")

    # If the document has very few <p> elements, fall back
    # to div elements.
    if len(paragraph_tags) < 20:

        paragraph_tags = soup.find_all(
            ["p", "div"]
        )

    for tag in paragraph_tags:

        text = element_text(tag)

        if not text:
            continue

        # Avoid giant duplicated containers.
        if len(text) > 10000:
            continue

        # Check whether this text identifies a new SEC section.
        detected_section = detect_sec_section(text)

        if detected_section:

            current_section = detected_section

            # Section heading itself is not stored as a paragraph.
            continue

        # Ignore tiny layout fragments.
        if len(text) < 30:
            continue

        paragraph_id += 1

        paragraphs.append(
            {
                "paragraph_id": paragraph_id,
                "text": text,
                "section": (
                    current_section["name"]
                    if current_section
                    else None
                ),
                "item": (
                    current_section["item"]
                    if current_section
                    else None
                ),
            }
        )

    return paragraphs


# ============================================================
# TABLE EXTRACTION
# ============================================================

def extract_tables(
    soup: BeautifulSoup,
) -> list[dict]:
    """
    Extract raw table structures.

    Detailed financial interpretation will be performed later
    by table_extractor.py.
    """

    tables = []

    for table_id, table in enumerate(
        soup.find_all("table"),
        start=1,
    ):

        rows = []

        for tr in table.find_all("tr"):

            cells = tr.find_all(
                ["th", "td"]
            )

            row = []

            for cell in cells:

                value = element_text(cell)

                row.append(value)

            if row:
                rows.append(row)

        if not rows:
            continue

        # Find table caption.
        caption = ""

        caption_tag = table.find(
            "caption"
        )

        if caption_tag:

            caption = element_text(caption_tag)

        # Sometimes table title is immediately before table.
        if not caption:

            previous = table.find_previous(
                ["p", "div"]
            )

            if previous:

                previous_text = element_text(previous)

                if (
                    previous_text
                    and len(previous_text) < 500
                ):
                    caption = previous_text

        max_columns = max(
            len(row)
            for row in rows
        )

        tables.append(
            {
                "table_id": table_id,
                "caption": caption,
                "rows": rows,
                "row_count": len(rows),
                "column_count": max_columns,
            }
        )

    return tables


# ============================================================
# FIND RAW FILINGS
# ============================================================

def find_raw_filings() -> list[tuple[str, str, Path]]:
    """
    Automatically find every HTML/HTM filing under:

        data/raw/<company>/<year>/

    Returns:

        [
            ("amazon", "2024", Path(...)),
            ("amazon", "2025", Path(...)),
            ...
        ]
    """

    filings = []

    print()
    print("=" * 70)
    print("SEARCHING RAW SEC FILINGS")
    print("=" * 70)

    if not RAW_DIR.exists():

        raise FileNotFoundError(
            f"Raw data directory does not exist:\n"
            f"{RAW_DIR}"
        )

    for company_dir in sorted(
        RAW_DIR.iterdir()
    ):

        if not company_dir.is_dir():
            continue

        company = company_dir.name.lower()

        if company not in SUPPORTED_COMPANIES:
            continue

        for year_dir in sorted(
            company_dir.iterdir()
        ):

            if not year_dir.is_dir():
                continue

            year = year_dir.name

            if year not in SUPPORTED_YEARS:
                continue

            # Search only directly inside the year folder.
            html_files = sorted(
                list(year_dir.glob("*.html"))
                + list(year_dir.glob("*.htm"))
            )

            if not html_files:

                print(
                    f"[WARNING] No HTML file found:"
                )

                print(
                    f"          {company}/{year}"
                )

                continue

            if len(html_files) > 1:

                print(
                    f"[WARNING] Multiple HTML files found "
                    f"in {company}/{year}"
                )

                for file in html_files:
                    print(
                        f"          - {file.name}"
                    )

                print(
                    f"[WARNING] Using: "
                    f"{html_files[0].name}"
                )

            selected_file = html_files[0]

            filings.append(
                (
                    company,
                    year,
                    selected_file,
                )
            )

            print(
                f"[FOUND] {company.upper()} {year}"
            )

            print(
                f"       {selected_file.name}"
            )

    print()
    print(
        f"[INFO] Total filings found: "
        f"{len(filings)}"
    )

    return filings


# ============================================================
# PROCESS ONE FILING
# ============================================================

def process_filing(
    company: str,
    year: str,
    input_file: Path,
) -> bool:
    """
    Process one SEC filing.
    """

    print()
    print("=" * 70)

    print(
        f"PROCESSING: "
        f"{company.upper()} {year}"
    )

    print("=" * 70)

    try:

        # ----------------------------------------------------
        # Load HTML
        # ----------------------------------------------------

        soup = load_html(
            input_file
        )

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        print(
            "[INFO] Extracting metadata..."
        )

        metadata = extract_metadata(
            soup=soup,
            company=company,
            year=year,
            source_file=input_file,
        )

        # ----------------------------------------------------
        # SEC headings
        # ----------------------------------------------------

        print(
            "[INFO] Extracting SEC sections..."
        )

        headings = extract_sec_headings(
            soup
        )

        print(
            f"[INFO] SEC sections found: "
            f"{len(headings)}"
        )

        for heading in headings:

            print(
                f"       {heading['item']}: "
                f"{heading['section']}"
            )

        # ----------------------------------------------------
        # Paragraphs
        # ----------------------------------------------------

        print(
            "[INFO] Extracting paragraphs..."
        )

        paragraphs = extract_paragraphs(
            soup
        )

        print(
            f"[INFO] Paragraphs found: "
            f"{len(paragraphs):,}"
        )

        # ----------------------------------------------------
        # Tables
        # ----------------------------------------------------

        print(
            "[INFO] Extracting tables..."
        )

        tables = extract_tables(
            soup
        )

        print(
            f"[INFO] Tables found: "
            f"{len(tables):,}"
        )

        # ----------------------------------------------------
        # Section statistics
        # ----------------------------------------------------

        section_counts = {}

        for paragraph in paragraphs:

            section = paragraph.get(
                "section"
            )

            if section:

                section_counts[section] = (
                    section_counts.get(
                        section,
                        0,
                    )
                    + 1
                )

        # ----------------------------------------------------
        # Build document
        # ----------------------------------------------------

        document = {
            "metadata": metadata,

            "statistics": {
                "heading_count": len(
                    headings
                ),
                "paragraph_count": len(
                    paragraphs
                ),
                "table_count": len(
                    tables
                ),
                "section_count": len(
                    headings
                ),
                "paragraphs_by_section": (
                    section_counts
                ),
            },

            "sections": headings,

            "paragraphs": paragraphs,

            "tables": tables,
        }

        # ----------------------------------------------------
        # Output
        # ----------------------------------------------------

        output_dir = (
            PROCESSED_DIR
            / company
            / year
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_file = (
            output_dir
            / "document.json"
        )

        with output_file.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                document,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print()
        print(
            f"[SUCCESS] Saved:"
        )

        print(
            f"          {output_file}"
        )

        print()
        print(
            f"Company      : "
            f"{metadata['company']}"
        )

        print(
            f"Fiscal Year  : "
            f"{year}"
        )

        print(
            f"Sections     : "
            f"{len(headings)}"
        )

        print(
            f"Paragraphs   : "
            f"{len(paragraphs):,}"
        )

        print(
            f"Tables       : "
            f"{len(tables):,}"
        )

        return True

    except Exception as error:

        print()
        print(
            f"[ERROR] Failed to process:"
        )

        print(
            f"        {company} {year}"
        )

        print(
            f"        {input_file}"
        )

        print(
            f"        {type(error).__name__}: "
            f"{error}"
        )

        return False


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("FinSage - SEC DOCUMENT INGESTION PIPELINE")
    print("=" * 70)

    print()
    print(
        f"Project root:"
    )

    print(
        f"    {PROJECT_ROOT}"
    )

    print()
    print(
        f"Raw directory:"
    )

    print(
        f"    {RAW_DIR}"
    )

    print()
    print(
        f"Processed directory:"
    )

    print(
        f"    {PROCESSED_DIR}"
    )

    # --------------------------------------------------------
    # Find all filings
    # --------------------------------------------------------

    filings = find_raw_filings()

    if not filings:

        print()
        print(
            "[ERROR] No SEC HTML filings found."
        )

        print(
            "Check your data/raw folder."
        )

        return

    # --------------------------------------------------------
    # Process all filings
    # --------------------------------------------------------

    successful = []
    failed = []

    for company, year, input_file in filings:

        success = process_filing(
            company=company,
            year=year,
            input_file=input_file,
        )

        if success:

            successful.append(
                f"{company}/{year}"
            )

        else:

            failed.append(
                f"{company}/{year}"
            )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print()
    print()
    print("=" * 70)
    print("FIN SAGE INGESTION COMPLETE")
    print("=" * 70)

    print()
    print(
        f"Total filings found : "
        f"{len(filings)}"
    )

    print(
        f"Successfully parsed  : "
        f"{len(successful)}"
    )

    print(
        f"Failed               : "
        f"{len(failed)}"
    )

    print()

    if successful:

        print(
            "SUCCESSFUL FILINGS:"
        )

        for filing in successful:

            print(
                f"  [OK] {filing}"
            )

    if failed:

        print()
        print(
            "FAILED FILINGS:"
        )

        for filing in failed:

            print(
                f"  [FAILED] {filing}"
            )

    print()
    print(
        "Processed files are stored under:"
    )

    print(
        f"    {PROCESSED_DIR}"
    )

    print()
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()