"""
FinSage - Entity & Relationship Extractor (GraphRAG Phase 1)

Purpose
-------
Turn what earlier stages already extracted into graph-ready entities
and relationships WITH PROVENANCE, so every graph fact can be traced
back to a filing, table cell and retrieval chunk.

Inputs (per filing)
    data/raw/<company>/<year>/*.html            iXBRL header: company identity,
                                                contexts (periods + dimensions),
                                                risk-factor headings (by style)
    data/tables/<company>/<year>/tables.json    table layout
    data/tables/<company>/<year>/facts.jsonl    numeric facts (cell-level)
    data/processed/<company>/<year>/chunks.json retrieval chunks (FAISS/BM25 ids)

Output
    data/graph/<company>/<year>/graph_entities.json   {"nodes": [...], "relationships": [...]}
    data/graph/extraction_summary.json

Extraction is deterministic (rules, XBRL tags, HTML styles, small
curated gazetteers), so it is repeatable and auditable. Every node and
edge records how it was found ("method") and where ("chunk_id",
"cells", "source_file").

Graph schema
------------
Nodes (label: key)
    Company        company_id        apple | microsoft | amazon (in_dataset=true)
    Organization   org_id            external companies named in filings (Google, Oracle ...)
    Filing         filing_id         apple-2025-10k
    FiscalYear     year              2025
    Section        section_id        apple-2025-item-7
    Chunk          chunk_id          apple-2025-table-0014   (same ids as FAISS / BM25)
    Table          table_key         apple-2025-T14          (+ layout_json: headers, row labels)
    Metric         metric_key        us-gaap:NetIncomeLoss   (cross-company, aliases)
    Fact           fact_id           one reported value, with unit, period, dimensions
    Segment        entity_key        apple:aapl:AmericasSegmentMember     (XBRL segments axis)
    Product        entity_key        apple:aapl:IPhoneMember              (XBRL product/service axis)
    Geography      entity_key        amazon:country:US                    (XBRL geography axis)
    Risk           risk_key          apple:<normalized risk-factor title>
    RiskCategory   category_key      apple:macroeconomic and industry risks
    RiskTopic      topic             Cybersecurity & data privacy        (shared across companies)
    Subsidiary     subsidiary_key    microsoft:activision blizzard

Relationships
    (Company)-[:FILED]->(Filing)-[:FOR_FISCAL_YEAR]->(FiscalYear)
    (Company)-[:HAS_FISCAL_YEAR {period_end}]->(FiscalYear)
    (Filing)-[:HAS_SECTION]->(Section)-[:HAS_CHUNK]->(Chunk)
    (Filing)-[:HAS_TABLE]->(Table)-[:IN_SECTION]->(Section)
    (Chunk)-[:PART_OF_TABLE {part}]->(Table)
    (Company)-[:REPORTED_METRIC {fiscal_years}]->(Metric)
    (Company)-[:REPORTED]->(Fact)-[:OF_METRIC]->(Metric)
    (Fact)-[:FOR_PERIOD]->(FiscalYear)
    (Fact)-[:REPORTED_IN]->(Filing)
    (Fact)-[:FROM_CELL {row, column, header, raw}]->(Table)
    (Fact)-[:EVIDENCED_BY]->(Chunk)
    (Fact)-[:FOR_SEGMENT|FOR_PRODUCT|FOR_GEOGRAPHY]->(Segment|Product|Geography)
    (Company)-[:HAS_SEGMENT|HAS_PRODUCT|OPERATES_IN]->(Segment|Product|Geography)
    (Company)-[:HAS_RISK {fiscal_years}]->(Risk)-[:IN_CATEGORY]->(RiskCategory)
    (Risk)-[:ABOUT_TOPIC {in_title}]->(RiskTopic)
    (Risk)-[:DISCLOSED_IN]->(Filing)
    (Risk)-[:DESCRIBED_IN]->(Chunk)
    (Company)-[:COMPETES_WITH {context, chunk_id}]->(Company|Organization)
    (Company)-[:PEER_OF {basis}]->(Company)
    (Company)-[:ACQUIRED {date, consideration, evidence, chunk_ids}]->(Subsidiary)
        only from explicit statements ("we completed our acquisition of X")
    (Subsidiary)-[:SUBSIDIARY_OF {basis, confidence}]->(Company)
        confidence = "derived" (from a stated completed acquisition)
                   | "curated" (known subsidiary list, name mentioned in filing)
    (Company)-[:INVESTS_IN {chunk_id}]->(Organization)
    (Chunk)-[:MENTIONS]->(Company|Organization|Subsidiary|Segment|Product|Geography)

Run from the FinSage root:

    python src/graph/entity_extractor.py
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR / "ingestion"))

from document_loader import (  # noqa: E402  (also registers the cp1252 decoder)
    clean_text,
    detect_sec_section,
    element_text,
    find_raw_filings,
    load_html,
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = SRC_DIR.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "data" / "tables"
GRAPH_DIR = PROJECT_ROOT / "data" / "graph"


# ============================================================
# CURATED KNOWLEDGE (small, explicit, auditable)
# ============================================================

COMPANY_INFO = {
    "apple": {"name": "Apple Inc.", "ticker": "AAPL", "aliases": ["Apple", "Apple Inc."]},
    "microsoft": {"name": "Microsoft Corporation", "ticker": "MSFT", "aliases": ["Microsoft", "Microsoft Corporation"]},
    "amazon": {"name": "Amazon.com, Inc.", "ticker": "AMZN", "aliases": ["Amazon", "Amazon.com", "AWS", "Amazon Web Services"]},
}

# All dataset companies are U.S. large-cap technology peers.
PEER_GROUP_BASIS = "FinSage peer group: U.S. large-cap technology (curated)"

# Display names and question aliases for the main financial metrics.
CURATED_METRICS: dict[str, tuple[str, list[str]]] = {
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax": (
        "Revenue", ["revenue", "revenues", "net sales", "total net sales", "sales", "total revenue", "top line"]),
    "us-gaap:Revenues": (
        "Revenue", ["revenue", "revenues", "net sales", "total net sales", "sales", "total revenue"]),
    "us-gaap:NetIncomeLoss": (
        "Net income", ["net income", "net earnings", "profit", "net profit", "bottom line", "earnings"]),
    "us-gaap:OperatingIncomeLoss": (
        "Operating income", ["operating income", "operating profit", "income from operations"]),
    "us-gaap:GrossProfit": ("Gross margin", ["gross margin", "gross profit"]),
    "us-gaap:CostOfGoodsAndServicesSold": ("Cost of sales", ["cost of sales", "cost of revenue", "cogs"]),
    "us-gaap:CostOfRevenue": ("Cost of sales", ["cost of sales", "cost of revenue", "cogs"]),
    "us-gaap:EarningsPerShareDiluted": (
        "Diluted EPS", ["diluted eps", "diluted earnings per share", "earnings per share", "eps"]),
    "us-gaap:EarningsPerShareBasic": ("Basic EPS", ["basic eps", "basic earnings per share"]),
    "us-gaap:ResearchAndDevelopmentExpense": (
        "Research and development", ["research and development", "r&d", "research and development expense"]),
    "us-gaap:SellingGeneralAndAdministrativeExpense": (
        "Selling, general and administrative", ["selling, general and administrative", "sg&a"]),
    "us-gaap:OperatingExpenses": ("Total operating expenses", ["operating expenses", "total operating expenses", "opex"]),
    "us-gaap:IncomeTaxExpenseBenefit": (
        "Provision for income taxes", ["provision for income taxes", "income tax expense", "income taxes", "tax expense"]),
    "us-gaap:Assets": ("Total assets", ["total assets", "assets"]),
    "us-gaap:Liabilities": ("Total liabilities", ["total liabilities", "liabilities"]),
    "us-gaap:StockholdersEquity": (
        "Shareholders' equity", ["shareholders equity", "stockholders equity", "total equity", "equity"]),
    "us-gaap:CashAndCashEquivalentsAtCarryingValue": ("Cash and cash equivalents", ["cash and cash equivalents"]),
    "us-gaap:NetCashProvidedByUsedInOperatingActivities": (
        "Operating cash flow", ["operating cash flow", "cash from operations", "net cash from operations",
                                "cash generated by operating activities", "net cash provided by operating activities"]),
    "us-gaap:NetCashProvidedByUsedInInvestingActivities": (
        "Investing cash flow", ["investing cash flow", "net cash used in investing activities"]),
    "us-gaap:NetCashProvidedByUsedInFinancingActivities": (
        "Financing cash flow", ["financing cash flow", "net cash used in financing activities"]),
    "us-gaap:PaymentsForRepurchaseOfCommonStock": (
        "Share repurchases", ["share repurchases", "stock buybacks", "buybacks", "repurchases of common stock"]),
    "us-gaap:PaymentsOfDividends": ("Dividends paid", ["dividends paid", "dividends"]),
    "us-gaap:PaymentsOfDividendsCommonStock": ("Dividends paid", ["dividends paid", "dividends"]),
    "us-gaap:LongTermDebt": ("Long-term debt", ["long-term debt", "total debt"]),
    "us-gaap:InventoryNet": ("Inventories", ["inventory", "inventories"]),
    "us-gaap:AccountsReceivableNetCurrent": ("Accounts receivable", ["accounts receivable", "receivables"]),
    "us-gaap:ShareBasedCompensation": (
        "Stock-based compensation", ["stock-based compensation", "share-based compensation", "sbc"]),
    "us-gaap:ComprehensiveIncomeNetOfTax": ("Comprehensive income", ["comprehensive income"]),
    "us-gaap:PropertyPlantAndEquipmentNet": (
        "Property and equipment, net", ["property and equipment, net", "net property and equipment", "pp&e"]),
}

CAPEX_ALIASES = [
    "capital expenditures", "capex", "purchases of property and equipment",
    "spend on property and equipment", "spent on property and equipment",
    "spending on property and equipment", "payments for acquisition of property, plant and equipment",
]

# Row-label rules give aliases to metrics whatever concept the filer used
# (Amazon reports capex under a different concept than Apple/Microsoft).
LABEL_ALIAS_RULES = [
    (re.compile(r"^(purchases of property and equipment|payments for acquisition of property, plant and equipment|additions to property and equipment)$"),
     "Capital expenditures", CAPEX_ALIASES),
]

GENERIC_LABELS = {
    "total", "totals", "subtotal", "basic", "diluted", "products", "product", "services", "service",
    "net", "other", "other, net", "current", "deferred", "federal", "state", "foreign", "cash",
    "balance, beginning of period", "balance, end of period", "beginning balances", "ending balances",
    "", "u.s.", "international", "total net", "amount",
}

# Subsidiaries / acquired businesses, kept only when the filing text names them.
SUBSIDIARY_GAZETTEER = {
    "microsoft": ["LinkedIn", "GitHub", "Nuance", "Activision Blizzard"],
    "amazon": ["Whole Foods Market", "Zoox", "MGM", "Twitch", "Ring", "One Medical", "Audible", "Zappos"],
    "apple": ["Beats", "Shazam", "Claris"],
}

SUBSIDIARY_ALIASES = {
    "1life healthcare": "One Medical",
    "whole foods": "Whole Foods Market",
    "mgm holdings": "MGM",
    "nuance communications": "Nuance",
    "activision blizzard, inc": "Activision Blizzard",
}

# Strategic investments, kept only with an "invest..." sentence as evidence.
INVESTMENT_GAZETTEER = {"amazon": ["Anthropic"], "microsoft": ["OpenAI"]}

ORG_ALIASES = {
    "alphabet": "Google", "google": "Google", "meta platforms": "Meta", "facebook": "Meta", "meta": "Meta",
    "cisco systems": "Cisco", "cisco": "Cisco", "international business machines": "IBM",
    "amazon web services": "amazon", "aws": "amazon", "amazon": "amazon", "apple": "apple",
    "microsoft": "microsoft",
}

NOT_ORGANIZATIONS = {
    "we", "our", "the", "these", "this", "they", "such", "and", "other", "others", "u.s", "u.s.", "us",
    "ai", "it", "in", "for", "with", "including", "include", "examples", "competitors", "competition",
    "new", "many", "some", "certain", "various", "companies", "company", "products", "services",
    "windows", "office", "azure", "xbox", "teams", "bing", "dynamics", "surface", "edge", "copilot",
    "item", "part", "note", "chinese", "american", "european", "asian", "indian",
}

COUNTRY_NAMES = {
    "US": "United States", "CN": "China", "CA": "Canada", "DE": "Germany", "GB": "United Kingdom",
    "JP": "Japan", "IN": "India", "IE": "Ireland", "FR": "France",
}

RISK_TOPICS = {
    "Macroeconomic conditions": ["macroeconomic", "economic conditions", "inflation", "recession", "interest rate"],
    "Competition": ["compet"],
    "Cybersecurity & data privacy": ["cyber", "security breach", "data privacy", "privacy", "security vulnerabilit", "hack"],
    "Artificial intelligence": ["artificial intelligence", " ai ", " ai,", " ai.", "generative", "machine learning"],
    "Regulation & legal": ["regulat", "legal proceeding", "litigation", "antitrust", "government investigation"],
    "International & geopolitical": ["international", "geopolitic", "tariff", "trade", "foreign"],
    "Supply chain & manufacturing": ["supply", "manufactur", "component", "supplier", "outsourc", "logistics"],
    "Currency": ["currency", "exchange rate"],
    "Tax": ["tax"],
    "Intellectual property": ["intellectual property", "patent", "licens"],
    "Talent & people": ["key personnel", "talent", "employee"],
    "Infrastructure & operations": ["data center", "outage", "infrastructure", "disruption", "systems failure"],
    "Climate & environment": ["climate", "natural disaster", "environment", "sustainab"],
    "Acquisitions & investments": ["acquisition", "investment", "strategic transaction", "joint venture"],
    "Capital & stock price": ["stock price", "credit rating", "indebtedness", "debt"],
}

METRIC_LIKE_RE = re.compile(
    r"(?i)^(net|total|operating|gross|cost|income|acquisition|other adjustments|balance|depreciation)\b"
)

DIMENSION_KINDS = {
    "StatementBusinessSegmentsAxis": "Segment",
    "ProductOrServiceAxis": "Product",
    "StatementGeographicalAxis": "Geography",
}

STATEMENT_PRIORITY = {
    "income_statement": 0, "balance_sheet": 0, "cash_flow": 0, "comprehensive_income": 1,
    "stockholders_equity": 1, "segment": 2, "financial_note": 3, "mdna": 4, "other": 5,
}


# ============================================================
# GRAPH DOCUMENT
# ============================================================

class GraphDocument:
    """
    In-memory nodes + relationships with merge semantics:
    list properties are unioned, scalars keep the first non-empty value.
    """

    def __init__(self):
        self.nodes: dict[tuple[str, str], dict] = {}
        self.relationships: dict[tuple, dict] = {}

    @staticmethod
    def _merge_props(target: dict, props: dict) -> None:
        for key, value in props.items():
            if value is None or value == "" or value == []:
                continue
            if isinstance(value, list):
                existing = target.get(key) or []
                target[key] = existing + [v for v in value if v not in existing]
            elif key not in target or target[key] in (None, "", []):
                target[key] = value

    def add_node(self, node_label: str, node_key: str, **props) -> tuple[str, str]:
        node_id = (node_label, str(node_key))
        node = self.nodes.setdefault(node_id, {"label": node_label, "key": str(node_key), "properties": {}})
        self._merge_props(node["properties"], props)
        return node_id

    def add_rel(self, rel_type: str, start: tuple[str, str], end: tuple[str, str], disc: str = "", **props) -> None:
        # props must not be named rel_type/start/end/disc
        rel_id = (rel_type, start, end, disc)
        rel = self.relationships.setdefault(
            rel_id,
            {"type": rel_type, "start": {"label": start[0], "key": start[1]},
             "end": {"label": end[0], "key": end[1]}, "properties": {}},
        )
        self._merge_props(rel["properties"], props)

    def merge(self, other: "GraphDocument") -> None:
        for (label, key), node in other.nodes.items():
            self.add_node(label, key, **node["properties"])
        for (rel_type, start, end, disc), rel in other.relationships.items():
            self.add_rel(rel_type, start, end, disc, **rel["properties"])

    def to_json(self) -> dict:
        return {
            "nodes": list(self.nodes.values()),
            "relationships": [
                {**rel, "disc": rel_id[3]} for rel_id, rel in self.relationships.items()
            ],
        }

    @classmethod
    def from_json(cls, data: dict) -> "GraphDocument":
        doc = cls()
        for node in data["nodes"]:
            doc.add_node(node["label"], node["key"], **node["properties"])
        for rel in data["relationships"]:
            doc.add_rel(
                rel["type"],
                (rel["start"]["label"], rel["start"]["key"]),
                (rel["end"]["label"], rel["end"]["key"]),
                rel.get("disc", ""),
                **rel["properties"],
            )
        return doc

    def counts(self) -> dict:
        return {
            "nodes": dict(Counter(label for label, _ in self.nodes)),
            "relationships": dict(Counter(rel_type for rel_type, *_ in self.relationships)),
        }


# ============================================================
# HELPERS
# ============================================================

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_key(text: str, limit: int = 120) -> str:
    text = clean_text(text).lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9&' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def short_hash(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def humanize_member(member: str) -> str:
    """
    "aapl:WearablesHomeandAccessoriesMember" -> "Wearables Homeand Accessories"
    (used only when no table row label names the member)
    """

    local = member.split(":")[-1]
    local = re.sub(r"(Segment)?Member$", "", local)
    if local in MEMBER_NAME_OVERRIDES:
        return MEMBER_NAME_OVERRIDES[local]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", local).strip()


MEMBER_NAME_OVERRIDES = {
    "LinkedInCorporation": "LinkedIn",
    "NonUs": "Non-U.S.",
    "ServiceOther": "Service and other",
}

NUMBER_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
                "six": "6", "seven": "7", "eight": "8", "nine": "9"}


def _name_tokens(text: str) -> set[str]:
    """
    Word tokens; spelled digits are joined into numbers
    ("Three Six Five" -> "365") so XBRL member names match labels.
    """

    tokens: list[str] = []

    for word in re.findall(r"[a-z]+|\d+", text.lower()):
        word = NUMBER_WORDS.get(word, word)
        if word.isdigit() and tokens and tokens[-1].isdigit():
            tokens[-1] += word
        elif word not in ("and", "of", "the"):
            tokens.append(word)

    return set(tokens)


def best_member_name(member: str, labels: Counter) -> str:
    """
    Pick a display name for an XBRL member.

    A table row label is used only when it resembles the member name
    (fixes casing/spacing: "IPhone" -> "iPhone",
    "Microsoft Three Six Five Commercial ..." -> "Microsoft 365 Commercial ...").
    Otherwise unrelated labels such as "Goodwill - January 1, 2023"
    could name a segment, so the humanized member name is kept.
    """

    humanized = humanize_member(member)
    member_compact = re.sub(r"[^a-z0-9]", "", humanized.lower())
    member_tokens = _name_tokens(humanized)

    best, best_count = None, 0

    for label, count in labels.items():

        label_compact = re.sub(r"[^a-z0-9]", "", label.lower())
        label_tokens = _name_tokens(label)

        same = label_compact == member_compact
        overlap = len(member_tokens & label_tokens) / max(1, len(member_tokens))

        if (same or overlap >= 0.6) and count > best_count:
            best, best_count = label, count

    return best or humanized


def read_html_text(path: Path) -> str:
    raw = path.read_bytes()
    return raw.decode("utf-8", errors="cp1252_fallback")


def normalize_unit(unit_ref: str | None, is_percent: bool, is_per_share: bool) -> str | None:
    unit = (unit_ref or "").lower()
    if is_percent or unit.endswith("pure"):
        return "percent"
    if "share" in unit and ("usd" in unit or "dollar" in unit) or is_per_share:
        return "USD/share"
    if "share" in unit:
        return "shares"
    if "usd" in unit:
        return "USD"
    if "eur" in unit:
        return "EUR"
    return None


# ============================================================
# 1. XBRL HEADER: identity + contexts
# ============================================================

DEI_RE = re.compile(
    r'<ix:nonNumeric[^>]*?name="dei:(\w+)"[^>]*>(.*?)</ix:nonNumeric>',
    re.I | re.S,
)


def parse_xbrl(html: str) -> dict:
    """
    DEI cover facts and every xbrli:context (period + explicit members).
    """

    dei: dict[str, str] = {}
    for name, value in DEI_RE.findall(html):
        text = clean_text(re.sub(r"<[^>]+>", " ", value))
        if text and name not in dei:
            dei[name] = text

    contexts: dict[str, dict] = {}

    start = html.lower().find("<ix:header")
    end = html.lower().find("</ix:header>")

    if start >= 0 and end > start:

        header = BeautifulSoup(html[start:end + 12].encode("utf-8"), "lxml", from_encoding="utf-8")

        for context in header.find_all("xbrli:context"):

            period = context.find("xbrli:period")
            start_date = period.find("xbrli:startdate") if period else None
            end_date = period.find("xbrli:enddate") if period else None
            instant = period.find("xbrli:instant") if period else None

            dims = {
                member.get("dimension"): member.get_text(strip=True)
                for member in context.find_all("xbrldi:explicitmember")
            }

            contexts[context.get("id")] = {
                "period_start": start_date.get_text(strip=True) if start_date else None,
                "period_end": (end_date or instant).get_text(strip=True) if (end_date or instant) else None,
                "period_type": "instant" if instant else "duration",
                "dimensions": dims,
            }

    return {"dei": dei, "contexts": contexts}


# ============================================================
# 2. RISK FACTORS (from HTML emphasis styles)
# ============================================================

def text_emphasis(node: NavigableString, block: Tag) -> tuple[bool, bool, bool]:
    bold = italic = underline = False
    for parent in node.parents:
        style = (parent.get("style") or "").lower().replace(" ", "") if isinstance(parent, Tag) else ""
        name = parent.name if isinstance(parent, Tag) else ""
        bold |= "font-weight:700" in style or "font-weight:bold" in style or name in ("b", "strong")
        italic |= "font-style:italic" in style or name in ("i", "em")
        underline |= "text-decoration:underline" in style or name == "u"
        if parent is block:
            break
    return bold, italic, underline


def block_emphasis(block: Tag) -> tuple[bool, bool, bool] | None:
    """
    Emphasis shared by ALL text in a block, or None if the block mixes
    emphasized and plain text (i.e. a normal paragraph).
    """

    signatures = [
        text_emphasis(node, block)
        for node in block.find_all(string=True)
        if node.strip() and not isinstance(node, type(None))
    ]

    if not signatures:
        return None

    common = tuple(all(sig[i] for sig in signatures) for i in range(3))

    return common if any(common) else None


def leading_emphasis(block: Tag) -> tuple[tuple[bool, bool, bool], str, str] | None:
    """
    A paragraph that OPENS with an emphasized sentence followed by plain
    text (Microsoft style): returns (style, lead-in text, remaining text).
    """

    pieces = [(text_emphasis(node, block), str(node)) for node in block.find_all(string=True) if node.strip()]

    if not pieces or not any(pieces[0][0]):
        return None

    style = pieces[0][0]
    lead = []
    index = 0

    while index < len(pieces) and pieces[index][0] == style:
        lead.append(pieces[index][1])
        index += 1

    rest = "".join(text for _, text in pieces[index:])

    if index == len(pieces) or not rest.strip():
        return None

    return style, clean_text("".join(lead)), clean_text(rest)


def extract_risks(html_path: Path) -> list[dict]:
    """
    Item 1A risk-factor titles and categories, identified by the
    filing's own heading styles:
        Apple      category = bold,            title = bold italic
        Microsoft  category = underlined CAPS, title = bold
        Amazon     (no categories),            title = bold italic
    The title style is the most common emphasized style among
    sentence-length emphasized blocks in Item 1A.
    """

    soup = load_html(html_path)

    blocks = []
    current = None

    for element in soup.find_all(["p", "div", "table"]):

        if element.find_parent("table"):
            continue

        text = element_text(element)

        if not text:
            continue

        # Headings can be paragraphs or small layout tables (Amazon).
        section = detect_sec_section(text)
        if section:
            current = section["item"]
            continue

        if element.name == "table" or element.find(["p", "div", "table"]):
            continue

        if current == "Item 1A":

            emphasis = block_emphasis(element)

            if emphasis:
                blocks.append({"text": text, "emphasis": emphasis, "rest": ""})
                continue

            lead = leading_emphasis(element)

            if lead and len(lead[1].split()) >= 6:
                blocks.append({"text": lead[1], "emphasis": lead[0], "rest": lead[2]})
            else:
                blocks.append({"text": text, "emphasis": None, "rest": ""})

    long_emphasis = Counter(
        b["emphasis"] for b in blocks if b["emphasis"] and len(b["text"].split()) >= 6
    )

    if not long_emphasis:
        return []

    title_style = long_emphasis.most_common(1)[0][0]

    risks = []
    category = None
    current_risk = None

    for block in blocks:

        text = block["text"]
        words = len(text.split())
        style = block["emphasis"]

        is_category = (
            style is not None and style != title_style and words <= 12
            and "risk" in text.lower()      # excludes page headers like "PART I"
        )

        if is_category:
            category = text.title() if text.isupper() else text
            continue

        if style == title_style and words >= 6:
            current_risk = {"title": text, "category": category, "summary": block["rest"][:700]}
            risks.append(current_risk)
            continue

        if current_risk is not None and style is None and len(current_risk["summary"]) < 700:
            current_risk["summary"] = (current_risk["summary"] + " " + text).strip()[:700]

    return risks


def risk_topics(text: str) -> list[str]:
    lowered = f" {text.lower()} "
    return [topic for topic, keys in RISK_TOPICS.items() if any(k in lowered for k in keys)]


# ============================================================
# 3. ORGANIZATIONS IN TEXT
# ============================================================

ORG_TOKEN_RE = re.compile(r"\b([A-Z][A-Za-z0-9&.\-]*(?:\s+(?:[A-Z][A-Za-z0-9&.\-]*))*)")


def resolve_org(name: str) -> tuple[str, str]:
    """
    -> ("Company", company_id) for dataset companies, else
       ("Organization", canonical name)
    """

    cleaned = re.sub(r",?\s+(Inc\.?|Corporation|Corp\.?|Ltd\.?|LLC|Limited|plc)$", "", name.strip(), flags=re.I)
    alias = ORG_ALIASES.get(cleaned.lower(), cleaned)

    if alias in COMPANY_INFO:
        return "Company", alias

    return "Organization", alias


PLACE_NAMES = {
    "china", "eu", "european union", "european commission", "united states", "united kingdom", "california",
    "india", "japan", "europe", "asia", "germany", "france", "ireland", "canada", "korea", "taiwan", "u.s.",
}

COMPETITOR_SENTENCE_RE = re.compile(
    r"competitors? (?:to .+? )?(?:include|includes|including|such as|like)"
    r"|compete[sd]? (?:directly |primarily |vigorously )?(?:with|against)"
    r"|competition (?:from|with)"
    r"|competing (?:with|against)",
    re.I,
)

LIST_NAME_RE = re.compile(r"(?:[A-Z][A-Za-z0-9&.\-]*)(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,3}")


def extract_competitors(text: str, company_id: str) -> list[dict]:
    """
    Competitors named in explicit competitor statements, e.g.
    "Competitors to Office include ... such as Apple, Cisco Systems, Google, Meta, ..."
    Each name must be a whole list item (1-4 capitalized words).
    """

    own_aliases = [a.lower() for a in COMPANY_INFO[company_id]["aliases"]]
    found = []

    for sentence in re.split(r"(?<=[.;])\s+", text):

        statement = COMPETITOR_SENTENCE_RE.search(sentence)
        if not statement:
            continue

        context_match = (
            re.search(r"Competitors to (.+?) include", sentence)
            or re.search(r"^(.{3,60}?) compete[sd]? (?:directly |primarily )?(?:with|against)", sentence)
        )
        context = clean_text(context_match.group(1)) if context_match else None

        tail = sentence[statement.end():]
        tail = re.sub(r"^.*?\b(?:such as|including|like)\b", "", tail) or tail

        for item in re.split(r",\s*|;\s*|\s+and\s+|\s+or\s+", tail):

            name = re.sub(r"\s*\(.*?\)\s*", " ", item).strip().strip(".").strip()
            name = re.sub(r"^(?:and|or)\s+", "", name)

            if not name or not LIST_NAME_RE.fullmatch(name):
                continue

            lowered = name.lower()

            if (
                len(name) < 2
                or lowered in NOT_ORGANIZATIONS
                or lowered in PLACE_NAMES
                or any(lowered.startswith(alias) for alias in own_aliases)
            ):
                continue

            label, key = resolve_org(name)

            if label == "Company" and key == company_id:
                continue

            found.append({"label": label, "key": key, "context": context, "sentence": sentence[:300]})

    return found


LEGAL_SUFFIX_RE = re.compile(r",?\s+(?:Inc\.?|Corporation|Corp\.?|Ltd\.?|LLC|Limited|plc)\s*,?$", re.I)

# Only an explicit statement that the filer acquired a named company:
#   "On October 13, 2023, we completed our acquisition of Activision Blizzard, Inc."
#   "On February 22, 2023, we acquired 1Life Healthcare, Inc. (One Medical), for cash consideration of ..."
# Not matched: "acquired intangible assets", "acquisition of a business", passive mentions.
ACQUISITION_RE = re.compile(
    r"(?:(?:On|on|In|in)\s+(?P<date>[A-Z][a-z]+\s+(?:\d{1,2},\s+)?\d{4}),?\s+)?"
    r"we\s+(?:completed\s+(?:our|the)\s+acquisition\s+of|acquired)\s+"
    r"(?P<name>[A-Z0-9][A-Za-z0-9&'\-]*(?:\s+[A-Z][A-Za-z0-9&'\-.]*){0,4})"
    r"(?P<suffix>,?\s+(?:Inc\.?|Corporation|Corp\.?|Ltd\.?|LLC|Limited|plc))?"
    r"(?=[\s,.(]|$)"
)

ALIAS_AFTER_RE = re.compile(r"^\s*,?\s*\((?:“|\")?(?P<alias>[A-Z][^)“”\"]{1,40}?)(?:”|\")?\)")

CONSIDERATION_RE = re.compile(
    r"(?:total purchase price of|cash consideration of(?: approximately)?|for(?: approximately)?)\s+"
    r"\$\s?(?P<amount>[\d.,]+)\s+(?P<unit>billion|million)",
    re.I,
)


def canonical_subsidiary(name: str) -> str:
    name = LEGAL_SUFFIX_RE.sub("", name.strip()).strip(" ,.")
    return SUBSIDIARY_ALIASES.get(name.lower(), name)


def extract_acquisitions(text: str) -> list[dict]:
    """
    Companies the filer states it acquired, with date, consideration
    and the evidence sentence. Nothing is inferred from subsidiary status.
    """

    found = []

    for match in ACQUISITION_RE.finditer(text):

        raw_name = (match.group("name") + (match.group("suffix") or "")).strip()
        legal_name = raw_name.rstrip(",")

        if raw_name.split()[0] in ("The", "Our", "A", "An", "Intangible"):
            continue

        tail = text[match.end():match.end() + 300]
        alias = ALIAS_AFTER_RE.match(tail)
        consideration = CONSIDERATION_RE.search(tail.split(". ")[0] if alias is None else tail[:250])

        name = canonical_subsidiary(alias.group("alias") if alias else raw_name)

        start = text.rfind(".", 0, match.start()) + 1
        end = text.find(".", match.end() + (alias.end() if alias else 0) + 1)
        evidence = clean_text(text[start:end + 1 if end > 0 else None])[:300]

        found.append(
            {
                "name": name,
                "legal_name": legal_name,
                "date": match.group("date"),
                "consideration": (
                    f"${consideration.group('amount')} {consideration.group('unit')}" if consideration else None
                ),
                "evidence": evidence,
            }
        )

    return found


def curated_subsidiaries(text: str, company_id: str) -> list[str]:
    """
    Known subsidiaries from the curated list that the filing mentions.
    The subsidiary status comes from the curated list, not the text.
    """

    return [
        canonical_subsidiary(name)
        for name in SUBSIDIARY_GAZETTEER.get(company_id, [])
        if re.search(rf"\b{re.escape(name)}\b", text)
    ]


def extract_investments(text: str, company_id: str) -> list[dict]:
    found = []
    for name in INVESTMENT_GAZETTEER.get(company_id, []):
        for sentence in re.split(r"(?<=[.;])\s+", text):
            if re.search(rf"\b{re.escape(name)}\b", sentence) and re.search(r"invest", sentence, re.I):
                found.append({"name": name, "evidence": sentence[:300]})
                break
    return found


# ============================================================
# 4. METRICS
# ============================================================

def metric_identity(fact: dict) -> tuple[str, str, list[str], str]:
    """
    -> (metric_key, display name, aliases, source)
    """

    label = clean_text(re.sub(r"\(\s*[0-9a-z]\s*\)", "", fact["label"] or "")).strip(" :")
    label_lower = label.lower()

    rule_name, rule_aliases = None, []
    for pattern, name, aliases in LABEL_ALIAS_RULES:
        if pattern.match(label_lower):
            rule_name, rule_aliases = name, aliases

    label_alias = [label_lower] if label_lower not in GENERIC_LABELS and 3 < len(label_lower) <= 70 else []

    concept = fact.get("xbrl_concept")

    if concept:
        name, aliases = CURATED_METRICS.get(concept, (None, []))
        if name is None:
            name = rule_name or re.sub(r"(?<=[a-z])(?=[A-Z])", " ", concept.split(":")[-1])
        return concept, name, aliases + rule_aliases + label_alias, "xbrl"

    key = "label:" + normalize_key(f"{fact.get('parent') or ''} {label}" if label_lower in GENERIC_LABELS else label, 90)
    return key, rule_name or label or key, rule_aliases + label_alias, "table_label"


# ============================================================
# 5. ONE FILING
# ============================================================

def chunk_for_fact(fact: dict, table_chunks: dict[int, list[dict]]) -> str | None:
    """
    The table chunk (part) that contains this fact's row and value.
    """

    parts = table_chunks.get(fact["table_id"], [])

    for chunk in parts:
        content = chunk["content"]
        if (fact["label"] or "") in content and fact["raw"] in content:
            return chunk["chunk_id"]

    return parts[0]["chunk_id"] if parts else None


def extract_filing(company: str, year: str, html_path: Path) -> tuple[GraphDocument, dict]:

    print()
    print("=" * 70)
    print(f"EXTRACTING: {company.upper()} {year}")
    print("=" * 70)

    graph = GraphDocument()
    stats = Counter()

    fiscal_year = int(year)
    info = COMPANY_INFO[company]

    chunks = load_json(PROCESSED_DIR / company / year / "chunks.json")["chunks"]
    tables = load_json(TABLES_DIR / company / year / "tables.json")["tables"]
    facts = [
        json.loads(line)
        for line in (TABLES_DIR / company / year / "facts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # ---------------- identity ----------------
    xbrl = parse_xbrl(read_html_text(html_path))
    dei, contexts = xbrl["dei"], xbrl["contexts"]

    period_end = None
    if dei.get("DocumentPeriodEndDate"):
        try:
            period_end = datetime.strptime(
                re.sub(r"\s+,", ",", dei["DocumentPeriodEndDate"]), "%B %d, %Y"
            ).date().isoformat()
        except ValueError:
            period_end = dei["DocumentPeriodEndDate"]

    company_node = graph.add_node(
        "Company", company,
        name=info["name"], ticker=dei.get("TradingSymbol", info["ticker"]),
        cik=dei.get("EntityCentralIndexKey"), registrant_name=dei.get("EntityRegistrantName"),
        fiscal_year_end=dei.get("CurrentFiscalYearEndDate"), aliases=info["aliases"], in_dataset=True,
    )

    filing_id = f"{company}-{year}-10k"
    filing_node = graph.add_node(
        "Filing", filing_id,
        company_id=company, fiscal_year=fiscal_year, form=dei.get("DocumentType", "10-K"),
        period_end=period_end, source_file=html_path.name,
    )
    year_node = graph.add_node("FiscalYear", str(fiscal_year), year=fiscal_year)

    graph.add_rel("FILED", company_node, filing_node)
    graph.add_rel("FOR_FISCAL_YEAR", filing_node, year_node)
    graph.add_rel("HAS_FISCAL_YEAR", company_node, year_node, period_end=period_end, filing_id=filing_id)

    # ---------------- sections + chunks ----------------
    table_chunks: dict[int, list[dict]] = defaultdict(list)

    for chunk in chunks:

        item = chunk.get("item")
        section_id = f"{company}-{year}-{re.sub(r'[^a-z0-9]+', '-', (item or 'front matter').lower()).strip('-')}"

        section_node = graph.add_node(
            "Section", section_id, item=item, name=chunk.get("section"),
            company_id=company, fiscal_year=fiscal_year,
        )
        graph.add_rel("HAS_SECTION", filing_node, section_node)

        chunk_node = graph.add_node(
            "Chunk", chunk["chunk_id"],
            company_id=company, fiscal_year=fiscal_year, chunk_type=chunk["chunk_type"],
            item=item, section=chunk.get("section"), statement_type=chunk.get("statement_type"),
            table_id=chunk.get("table_id"), table_part=chunk.get("table_part"),
            table_title=chunk.get("table_title"), pages=chunk.get("pages") or [],
            word_count=chunk.get("word_count"), content=chunk["content"],
        )
        graph.add_rel("HAS_CHUNK", section_node, chunk_node)

        if chunk["chunk_type"] == "table" and chunk.get("table_id") is not None:
            table_chunks[chunk["table_id"]].append(chunk)

    # ---------------- tables ----------------
    table_keys: dict[int, tuple[str, str]] = {}

    for table in tables:

        table_key = f"{company}-{year}-T{table['table_id']}"
        layout = {
            "columns": [c.get("header") for c in table.get("columns", [])],
            "rows": [
                [i, r.get("label"), r.get("parent"), bool(r.get("is_total"))]
                for i, r in enumerate(table.get("rows", []))
                if isinstance(r, dict)
            ],
        }

        node = graph.add_node(
            "Table", table_key,
            company_id=company, fiscal_year=fiscal_year, table_id=table["table_id"],
            title=table.get("title"), table_type=table.get("table_type"),
            statement_type=table.get("statement_type"), item=table.get("item"),
            unit_line=table.get("unit_line"), scale_name=table.get("scale_name"),
            column_headers=layout["columns"], layout_json=json.dumps(layout, ensure_ascii=False),
        )
        table_keys[table["table_id"]] = node

        graph.add_rel("HAS_TABLE", filing_node, node)

        if table.get("item"):
            section_id = f"{company}-{year}-{re.sub(r'[^a-z0-9]+', '-', table['item'].lower()).strip('-')}"
            graph.add_rel("IN_SECTION", node, ("Section", section_id))

        for chunk in table_chunks.get(table["table_id"], []):
            graph.add_rel("PART_OF_TABLE", ("Chunk", chunk["chunk_id"]), node, part=chunk.get("table_part") or 1)

    # ---------------- metrics + facts ----------------
    member_labels: dict[str, Counter] = defaultdict(Counter)
    metric_years: dict[str, set] = defaultdict(set)

    for fact in facts:

        context = contexts.get(fact.get("xbrl_context") or "", {})
        dims = context.get("dimensions", {})

        if fact.get("value") is None:
            continue

        metric_key, metric_name, aliases, source = metric_identity(fact)

        metric_node = graph.add_node(
            "Metric", metric_key, name=metric_name, concept=fact.get("xbrl_concept"),
            aliases=sorted(set(aliases)), statement_types=[fact.get("statement_type")], source=source,
        )

        period_end_fact = context.get("period_end")
        period_year = int(period_end_fact[:4]) if period_end_fact else fact.get("period_year")

        if period_year is None:
            stats["facts_without_period"] += 1
            continue

        unit = normalize_unit(fact.get("unit"), fact.get("is_percent"), fact.get("is_per_share"))
        if unit is None and fact.get("scale", 1) > 1:
            unit = "USD"

        identity = (
            (metric_key, fact.get("xbrl_context"), round(fact["value_scaled"], 4))
            if fact.get("xbrl_concept") and fact.get("xbrl_context")
            else (metric_key, fact.get("parent"), fact["label"], period_year, fact.get("column"), fact["raw"])
        )
        fact_id = f"{company}-{year}-F{short_hash(*identity)}"

        chunk_id = chunk_for_fact(fact, table_chunks)
        cell = f"T{fact['table_id']}:R{fact['row_index']}C{fact.get('column_index', '?')}"

        scale_name = {1: "", 1_000: "thousands", 1_000_000: "millions", 1_000_000_000: "billions"}.get(fact.get("scale", 1), "")

        fact_node = graph.add_node(
            "Fact", fact_id,
            company_id=company, filing_id=filing_id, filing_year=fiscal_year,
            metric_key=metric_key, metric_name=metric_name, label=fact["label"],
            labels=[fact["label"]], parent=fact.get("parent"),
            value=fact["value"], value_scaled=fact["value_scaled"],
            xbrl_value_scaled=fact.get("xbrl_value_scaled"), raw=fact["raw"],
            unit=unit, scale=fact.get("scale"), display_unit=f"{unit or ''} {scale_name}".strip(),
            period_year=period_year, period_start=context.get("period_start"), period_end=period_end_fact,
            period_type=context.get("period_type"), column_header=fact.get("column"),
            is_percent=fact.get("is_percent"), is_per_share=fact.get("is_per_share"),
            statement_type=fact.get("statement_type"), statement_types=[fact.get("statement_type")],
            statement_priority=STATEMENT_PRIORITY.get(fact.get("statement_type"), 5),
            has_dimensions=bool(dims), dimensions_json=json.dumps(dims) if dims else None,
            xbrl_concept=fact.get("xbrl_concept"), xbrl_context=fact.get("xbrl_context"),
            cells=[cell], chunk_ids=[chunk_id] if chunk_id else [], source_format="HTML/iXBRL",
        )

        graph.add_rel("REPORTED", company_node, fact_node)
        graph.add_rel("OF_METRIC", fact_node, metric_node)
        graph.add_rel("FOR_PERIOD", fact_node, graph.add_node("FiscalYear", str(period_year), year=period_year))
        graph.add_rel("REPORTED_IN", fact_node, filing_node)
        graph.add_rel(
            "FROM_CELL", fact_node, table_keys.get(fact["table_id"], ("Table", f"{company}-{year}-T{fact['table_id']}")),
            disc=cell, row=fact["row_index"], column=fact.get("column_index"),
            header=fact.get("column"), raw=fact["raw"], cell=cell,
        )
        if chunk_id:
            graph.add_rel("EVIDENCED_BY", fact_node, ("Chunk", chunk_id))

        metric_years[metric_key].add(period_year)
        stats["facts"] += 1

        # ---- dimensions -> Segment / Product / Geography ----
        for axis, member in dims.items():

            kind = DIMENSION_KINDS.get(axis.split(":")[-1])
            if kind is None:
                continue

            # Name the entity from the row that reports it: the row label
            # ("iPhone") or, for metric rows grouped under the entity
            # ("North America" > "Net sales"), the parent label.
            if len(dims) == 1 and fact["label"]:
                candidate = clean_text(re.sub(r"\(\s*\d\s*\)", "", fact["label"]))
                if candidate.lower() in GENERIC_LABELS or METRIC_LIKE_RE.match(candidate):
                    candidate = clean_text(fact.get("parent") or "")
                if candidate and candidate.lower() not in GENERIC_LABELS and not METRIC_LIKE_RE.match(candidate):
                    member_labels[member][candidate] += 1

            entity_key = f"{company}:{member}"
            entity_node = graph.add_node(kind, entity_key, company_id=company, member=member, axis=axis)
            graph.add_rel(f"FOR_{kind.upper()}", fact_node, entity_node)
            graph.add_rel(
                {"Segment": "HAS_SEGMENT", "Product": "HAS_PRODUCT", "Geography": "OPERATES_IN"}[kind],
                company_node, entity_node,
            )

    for metric_key, years in metric_years.items():
        graph.add_rel("REPORTED_METRIC", company_node, ("Metric", metric_key), fiscal_years=sorted(years))

    # Entity names from the table rows that report them (fallback: member name).
    for (label, key), node in list(graph.nodes.items()):
        if label in ("Segment", "Product", "Geography"):
            member = node["properties"]["member"]
            if member.startswith("country:"):
                name = COUNTRY_NAMES.get(member.split(":")[1], member.split(":")[1])
            else:
                name = best_member_name(member, member_labels.get(member, Counter()))
            graph.add_node(label, key, name=name)
            stats[label] += 1

    # ---------------- risks ----------------
    for risk in extract_risks(html_path):

        risk_key = f"{company}:{normalize_key(risk['title'])}"
        risk_node = graph.add_node(
            "Risk", risk_key, company_id=company, title=risk["title"], summary=risk["summary"],
            category=risk["category"], fiscal_years=[fiscal_year], method="html_heading_style",
        )

        graph.add_rel("HAS_RISK", company_node, risk_node, fiscal_years=[fiscal_year])
        graph.add_rel("DISCLOSED_IN", risk_node, filing_node)

        if risk["category"]:
            category_node = graph.add_node(
                "RiskCategory", f"{company}:{normalize_key(risk['category'])}",
                company_id=company, name=risk["category"],
            )
            graph.add_rel("IN_CATEGORY", risk_node, category_node)

        # in_title=True when the risk TITLE names the topic (strong);
        # False when only the description mentions it (weak).
        title_topics = set(risk_topics(risk["title"]))
        for topic in risk_topics(f"{risk['title']} {risk['summary']}"):
            graph.add_rel(
                "ABOUT_TOPIC", risk_node, graph.add_node("RiskTopic", topic, name=topic),
                in_title=topic in title_topics,
            )

        prefix = risk["title"][:80]
        for chunk in chunks:
            if chunk.get("item") == "Item 1A" and prefix in chunk["content"]:
                graph.add_rel("DESCRIBED_IN", risk_node, ("Chunk", chunk["chunk_id"]))

        stats["risks"] += 1

    # ---------------- organizations from text ----------------
    for chunk in chunks:

        if chunk["chunk_type"] != "text":
            continue

        text = chunk["content"]

        for competitor in extract_competitors(text, company):
            if competitor["label"] == "Organization":
                graph.add_node("Organization", competitor["key"], name=competitor["key"], kinds=["competitor"])
            graph.add_rel(
                "COMPETES_WITH", company_node, (competitor["label"], competitor["key"]),
                disc=competitor["context"] or "", context=competitor["context"],
                fiscal_years=[fiscal_year], chunk_ids=[chunk["chunk_id"]],
                evidence=competitor["sentence"], method="competitor_list_pattern",
            )
            stats["competitor_mentions"] += 1

        for investment in extract_investments(text, company):
            org_node = graph.add_node("Organization", investment["name"], name=investment["name"], kinds=["investee"])
            graph.add_rel(
                "INVESTS_IN", company_node, org_node, fiscal_years=[fiscal_year],
                chunk_ids=[chunk["chunk_id"]], evidence=investment["evidence"], method="gazetteer_verified_in_text",
            )

    # ---------------- acquisitions + subsidiaries ----------------
    # Pass 1: ACQUIRED only from explicit acquisition statements. A
    # completed acquisition of a whole company also makes it a
    # subsidiary (basis recorded as "derived").
    # Merge repeated mentions of one acquisition: keep the most specific
    # date ("October 13, 2023" over "October 2023"), the stated price,
    # the full legal name, and every evidence chunk.
    acquisitions: dict[str, dict] = {}

    for chunk in chunks:
        if chunk["chunk_type"] != "text":
            continue

        for acq in extract_acquisitions(chunk["content"]):
            sub_key = f"{company}:{normalize_key(acq['name'])}"
            entry = acquisitions.setdefault(
                sub_key, {"name": acq["name"], "legal_names": [], "dates": [], "consideration": None,
                          "chunk_ids": [], "evidence": []},
            )
            if acq["legal_name"] not in entry["legal_names"]:
                entry["legal_names"].append(acq["legal_name"])
            if acq["date"]:
                entry["dates"].append(acq["date"])
            entry["consideration"] = entry["consideration"] or acq["consideration"]
            if chunk["chunk_id"] not in entry["chunk_ids"]:
                entry["chunk_ids"].append(chunk["chunk_id"])
                entry["evidence"].append(acq["evidence"])

    acquired_keys: set[str] = set(acquisitions)

    for sub_key, acq in acquisitions.items():

        legal_name = max(acq["legal_names"], key=len)
        date = max(acq["dates"], key=len) if acq["dates"] else None
        evidence = max(acq["evidence"], key=lambda e: (bool(CONSIDERATION_RE.search(e)), len(e)))

        sub_node = graph.add_node(
            "Subsidiary", sub_key, name=acq["name"], legal_name=legal_name,
            company_id=company, aliases=acq["legal_names"],
        )
        graph.add_rel(
            "ACQUIRED", company_node, sub_node,
            date=date, consideration=acq["consideration"], legal_name=legal_name,
            fiscal_years=[fiscal_year], chunk_ids=acq["chunk_ids"], evidence=evidence,
            basis="stated", confidence="stated", method="acquisition_statement",
        )
        graph.add_rel(
            "SUBSIDIARY_OF", sub_node, company_node,
            basis="completed acquisition stated in filing", confidence="derived",
            fiscal_years=[fiscal_year], chunk_ids=acq["chunk_ids"], evidence=evidence,
            method="from_acquisition_statement",
        )
        stats["acquisitions"] += 1

    # Pass 2: curated known subsidiaries mentioned in the filing.
    for chunk in chunks:
        if chunk["chunk_type"] != "text":
            continue

        for name in curated_subsidiaries(chunk["content"], company):
            sub_key = f"{company}:{normalize_key(name)}"
            sub_node = graph.add_node("Subsidiary", sub_key, name=name, company_id=company)
            graph.add_rel(
                "SUBSIDIARY_OF", sub_node, company_node,
                basis=(
                    "completed acquisition stated in filing" if sub_key in acquired_keys
                    else "curated list of known subsidiaries; name mentioned in filing"
                ),
                confidence="derived" if sub_key in acquired_keys else "curated",
                fiscal_years=[fiscal_year], chunk_ids=[chunk["chunk_id"]],
                method="from_acquisition_statement" if sub_key in acquired_keys else "curated_gazetteer",
            )

    # ---------------- mentions ----------------
    mention_targets: list[tuple[tuple[str, str], re.Pattern]] = []

    for (label, key), node in graph.nodes.items():
        name = node["properties"].get("name")
        if label in ("Segment", "Product", "Geography", "Subsidiary", "Organization") and name:
            if len(name) >= 3 and name.lower() not in GENERIC_LABELS and name.lower() not in {"products", "services", "other"}:
                mention_targets.append(((label, key), re.compile(rf"\b{re.escape(name)}\b")))

    for other, other_info in COMPANY_INFO.items():
        if other != company:
            pattern = "|".join(re.escape(a) for a in other_info["aliases"])
            mention_targets.append((("Company", other), re.compile(rf"\b(?:{pattern})\b")))

    for chunk in chunks:
        for target, pattern in mention_targets:
            if pattern.search(chunk["content"]):
                graph.add_rel("MENTIONS", ("Chunk", chunk["chunk_id"]), target)
                stats["mentions"] += 1

    summary = {"company": company, "fiscal_year": fiscal_year, **graph.counts(), "stats": dict(stats)}

    output_dir = GRAPH_DIR / company / year
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "graph_entities.json").open("w", encoding="utf-8") as file:
        json.dump(graph.to_json(), file, ensure_ascii=False)

    print(f"[INFO] Facts: {stats['facts']:,}   Risks: {stats['risks']}   "
          f"Segments: {stats['Segment']}   Products: {stats['Product']}   Geographies: {stats['Geography']}")
    print(f"[INFO] Nodes: {sum(summary['nodes'].values()):,}   Relationships: {sum(summary['relationships'].values()):,}")
    print(f"[SUCCESS] {output_dir / 'graph_entities.json'}")

    return graph, summary


# ============================================================
# MAIN
# ============================================================

def add_peer_edges(graph: GraphDocument) -> None:
    companies = sorted(key for label, key in graph.nodes if label == "Company" and key in COMPANY_INFO)
    for a in companies:
        for b in companies:
            if a != b:
                graph.add_rel("PEER_OF", ("Company", a), ("Company", b), basis=PEER_GROUP_BASIS, method="curated")


def main():

    print()
    print("=" * 70)
    print("FinSage - GRAPH ENTITY EXTRACTION")
    print("=" * 70)

    combined = GraphDocument()
    summaries = []

    for company, year, html_path in find_raw_filings():
        graph, summary = extract_filing(company, year, html_path)
        combined.merge(graph)
        summaries.append(summary)

    add_peer_edges(combined)

    peers = GraphDocument()
    for rel_id, rel in combined.relationships.items():
        if rel_id[0] == "PEER_OF":
            peers.add_rel(rel_id[0], rel_id[1], rel_id[2], rel_id[3], **rel["properties"])

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    with (GRAPH_DIR / "peer_edges.json").open("w", encoding="utf-8") as file:
        json.dump(peers.to_json(), file, ensure_ascii=False, indent=2)

    totals = combined.counts()

    with (GRAPH_DIR / "extraction_summary.json").open("w", encoding="utf-8") as file:
        json.dump({"filings": summaries, "combined": totals, "created_at": datetime.now().isoformat()}, file, indent=2)

    print()
    print("=" * 70)
    print("EXTRACTION COMPLETE (all filings merged)")
    print("=" * 70)
    print("Nodes:")
    for label, count in sorted(totals["nodes"].items(), key=lambda x: -x[1]):
        print(f"  {label:<14}{count:>8,}")
    print("Relationships:")
    for rel_type, count in sorted(totals["relationships"].items(), key=lambda x: -x[1]):
        print(f"  {rel_type:<16}{count:>8,}")


if __name__ == "__main__":
    main()
