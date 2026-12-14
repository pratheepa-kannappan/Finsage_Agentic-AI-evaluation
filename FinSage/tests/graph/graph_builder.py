"""
FinSage - Neo4j Graph Builder (GraphRAG Phase 2)

Purpose
-------
Load the entities and relationships produced by entity_extractor.py
into Neo4j, with constraints, lookup indexes and full-text indexes for
the graph retriever.

    data/graph/<company>/<year>/graph_entities.json
    data/graph/peer_edges.json
                    |
             graph_builder.py
                    |
                  Neo4j
    (Company)-[:REPORTED]->(Fact)-[:OF_METRIC]->(Metric)
    (Fact)-[:FROM_CELL]->(Table)   (Fact)-[:EVIDENCED_BY]->(Chunk)  ...

Conventions
-----------
- Every FinSage node has the extra label :FinSage and a unique `key`
  per label, so rebuilds are idempotent (MERGE on key) and a reset only
  removes FinSage data.
- Relationships carry a `disc` property so several edges of one type
  between the same pair can coexist (e.g. one FROM_CELL per table cell).
- Nested structures are stored as JSON strings (layout_json,
  dimensions_json) because Neo4j properties must be primitives or lists.

Connection settings come from environment variables or the project
.env file (D1-VIT/.env or FinSage/.env):

    NEO4J_URI=bolt://localhost:7687
    NEO4J_USER=neo4j
    NEO4J_PASSWORD=...
    NEO4J_DATABASE=neo4j

Run from the FinSage root (Neo4j must be running):

    python src/graph/entity_extractor.py     # once, or after data changes
    python src/graph/graph_builder.py        # reset + load + verify
    python src/graph/graph_builder.py --no-reset
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR / "graph"))

from entity_extractor import GRAPH_DIR, GraphDocument  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent

BATCH_SIZE = 1000

# label -> properties to index for lookups (besides the unique key)
LOOKUP_INDEXES = {
    "Fact": ["company_id", "metric_key", "period_year", "filing_id"],
    "Metric": ["name", "concept"],
    "Chunk": ["company_id", "fiscal_year"],
    "Risk": ["company_id"],
    "Table": ["company_id", "statement_type"],
}

FULLTEXT_INDEXES = {
    "metric_text": ("Metric", ["name", "aliases_text"]),
    "risk_text": ("Risk", ["title", "summary"]),
    "entity_text": ("Segment|Product|Geography|Organization|Subsidiary|Company", ["name", "aliases_text"]),
}


# ============================================================
# CONNECTION
# ============================================================

def load_settings() -> dict:
    """
    Environment variables first, then the first .env found.
    """

    settings = {}

    for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    settings.setdefault(key.strip(), value.strip().strip('"').strip("'"))

    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD", "NEO4J_DATABASE"):
        if os.environ.get(key):
            settings[key] = os.environ[key]

    settings.setdefault("NEO4J_URI", "bolt://localhost:7687")
    settings.setdefault("NEO4J_USER", "neo4j")
    settings.setdefault("NEO4J_DATABASE", "neo4j")

    if not settings.get("NEO4J_PASSWORD"):
        raise RuntimeError("NEO4J_PASSWORD is not set (environment or .env).")

    return settings


def connect():
    settings = load_settings()
    # Notifications off: optional properties (e.g. Chunk.pages, only set
    # for PDF sources) otherwise trigger "property does not exist" warnings.
    driver = GraphDatabase.driver(
        settings["NEO4J_URI"],
        auth=(settings["NEO4J_USER"], settings["NEO4J_PASSWORD"]),
        notifications_min_severity="OFF",
    )
    driver.verify_connectivity()
    return driver, settings["NEO4J_DATABASE"]


# ============================================================
# LOAD GRAPH FILES
# ============================================================

def load_graph_files() -> GraphDocument:

    files = sorted(GRAPH_DIR.glob("*/*/graph_entities.json"))

    if not files:
        raise FileNotFoundError(f"No graph_entities.json under {GRAPH_DIR}. Run entity_extractor.py first.")

    combined = GraphDocument()

    for path in files:
        with path.open("r", encoding="utf-8") as file:
            combined.merge(GraphDocument.from_json(json.load(file)))
        print(f"[INFO] Loaded {path.relative_to(PROJECT_ROOT)}")

    peers = GRAPH_DIR / "peer_edges.json"
    if peers.exists():
        with peers.open("r", encoding="utf-8") as file:
            combined.merge(GraphDocument.from_json(json.load(file)))

    return combined


def clean_props(props: dict) -> dict:
    """
    Drop empty values; lists must hold primitives of one type.
    """

    cleaned = {}

    for key, value in props.items():

        if value is None or value == [] or value == "":
            continue

        if isinstance(value, list):
            value = [v for v in value if v is not None]
            if not value:
                continue
            if len({type(v) for v in value}) > 1:
                value = [str(v) for v in value]

        elif isinstance(value, dict):
            value = json.dumps(value, ensure_ascii=False)

        cleaned[key] = value

    return cleaned


# ============================================================
# WRITE
# ============================================================

def run_batches(session, query: str, rows: list[dict]) -> int:
    total = 0
    for start in range(0, len(rows), BATCH_SIZE):
        result = session.run(query, rows=rows[start:start + BATCH_SIZE])
        total += result.single()["n"]
    return total


def reset(session) -> None:
    """
    Remove FinSage nodes only (other data in the database is untouched).
    """

    deleted = 0
    while True:
        count = session.run(
            "MATCH (n:FinSage) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS n"
        ).single()["n"]
        deleted += count
        if count == 0:
            break
    print(f"[INFO] Reset: removed {deleted:,} FinSage nodes")


def create_schema(session, labels: set[str]) -> None:

    for label in sorted(labels):
        session.run(
            f"CREATE CONSTRAINT finsage_{label.lower()}_key IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.key IS UNIQUE"
        )

    for label, props in LOOKUP_INDEXES.items():
        for prop in props:
            session.run(
                f"CREATE INDEX finsage_{label.lower()}_{prop} IF NOT EXISTS FOR (n:{label}) ON (n.{prop})"
            )

    for name, (label_expr, props) in FULLTEXT_INDEXES.items():
        fields = ", ".join(f"n.{p}" for p in props)
        session.run(
            f"CREATE FULLTEXT INDEX {name} IF NOT EXISTS FOR (n:{label_expr}) ON EACH [{fields}]"
        )

    session.run("CALL db.awaitIndexes(300)")
    print(f"[INFO] Schema: {len(labels)} key constraints, lookup + full-text indexes ready")


def write_nodes(session, graph: GraphDocument) -> dict[str, int]:

    by_label: dict[str, list[dict]] = defaultdict(list)

    for (label, key), node in graph.nodes.items():
        props = clean_props(node["properties"])
        if isinstance(props.get("aliases"), list):
            props["aliases_text"] = " | ".join(props["aliases"])
        by_label[label].append({"key": key, "props": props})

    counts = {}

    for label, rows in sorted(by_label.items()):
        query = (
            f"UNWIND $rows AS row "
            f"MERGE (n:{label}:FinSage {{key: row.key}}) "
            f"SET n += row.props "
            f"RETURN count(n) AS n"
        )
        counts[label] = run_batches(session, query, rows)
        print(f"[INFO] {label:<14}{counts[label]:>8,} nodes")

    return counts


def write_relationships(session, graph: GraphDocument) -> dict[str, int]:

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)

    for (rel_type, start, end, disc), rel in graph.relationships.items():
        groups[(rel_type, start[0], end[0])].append(
            {"s": start[1], "e": end[1], "disc": disc or "", "props": clean_props(rel["properties"])}
        )

    counts: dict[str, int] = defaultdict(int)
    expected: dict[str, int] = defaultdict(int)

    for (rel_type, start_label, end_label), rows in sorted(groups.items()):
        query = (
            f"UNWIND $rows AS row "
            f"MATCH (a:{start_label} {{key: row.s}}) "
            f"MATCH (b:{end_label} {{key: row.e}}) "
            f"MERGE (a)-[r:{rel_type} {{disc: row.disc}}]->(b) "
            f"SET r += row.props "
            f"RETURN count(r) AS n"
        )
        counts[rel_type] += run_batches(session, query, rows)
        expected[rel_type] += len(rows)

    for rel_type in sorted(counts):
        missing = expected[rel_type] - counts[rel_type]
        note = f"   ({missing} skipped: endpoint not in graph)" if missing else ""
        print(f"[INFO] {rel_type:<16}{counts[rel_type]:>8,} relationships{note}")

    return dict(counts)


# ============================================================
# VERIFY
# ============================================================

VERIFY_QUERIES = {
    "Apple net income by fiscal year (with provenance)": """
        MATCH (c:Company {key: 'apple'})-[:REPORTED]->(f:Fact)-[:OF_METRIC]->(m:Metric {key: 'us-gaap:NetIncomeLoss'})
        WHERE NOT f.has_dimensions
        WITH f ORDER BY f.period_year DESC, f.filing_year DESC
        WITH f.period_year AS year, collect(f)[0] AS f
        RETURN year, f.raw AS value, f.display_unit AS unit, f.cells[0] AS cell, f.chunk_ids[0] AS chunk
        ORDER BY year DESC
    """,
    "Microsoft competitors (named in filings)": """
        MATCH (:Company {key: 'microsoft'})-[r:COMPETES_WITH]->(o)
        RETURN coalesce(o.name, o.key) AS competitor, collect(DISTINCT r.context)[0..3] AS contexts
        ORDER BY competitor LIMIT 12
    """,
    "Risk topics shared by all three companies": """
        MATCH (c:Company)-[:HAS_RISK]->(:Risk)-[:ABOUT_TOPIC]->(t:RiskTopic)
        WITH t, collect(DISTINCT c.key) AS companies, count(*) AS risks
        WHERE size(companies) = 3
        RETURN t.name AS topic, risks ORDER BY risks DESC LIMIT 8
    """,
    "Apple iPhone revenue by year": """
        MATCH (:Company {key: 'apple'})-[:HAS_PRODUCT]->(p:Product {name: 'iPhone'})<-[:FOR_PRODUCT]-(f:Fact)
              -[:OF_METRIC]->(:Metric {key: 'us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax'})
        WITH f.period_year AS year, collect(DISTINCT f.raw) AS values
        RETURN year, values ORDER BY year DESC
    """,
    "Acquisitions (only where the filing states them)": """
        MATCH (c:Company)-[r:ACQUIRED]->(s:Subsidiary)
        RETURN c.key AS company, s.name AS acquired, r.legal_name AS legal_name,
               r.date AS date, r.consideration AS consideration
        ORDER BY company, date
    """,
    "Subsidiaries with basis": """
        MATCH (s:Subsidiary)-[r:SUBSIDIARY_OF]->(c:Company)
        RETURN c.key AS company, s.name AS subsidiary, r.confidence AS confidence
        ORDER BY company, confidence, subsidiary
    """,
    "Investments": """
        MATCH (c:Company)-[r:INVESTS_IN]->(o)
        RETURN c.key AS company, o.name AS investee
    """,
}


def verify(session) -> None:

    print()
    print("=" * 70)
    print("GRAPH VERIFICATION")
    print("=" * 70)

    totals = session.run(
        "MATCH (n:FinSage) RETURN count(n) AS nodes"
    ).single()["nodes"]
    rels = session.run(
        "MATCH (:FinSage)-[r]->(:FinSage) RETURN count(r) AS rels"
    ).single()["rels"]
    orphans = session.run(
        "MATCH (f:Fact) WHERE NOT (f)-[:EVIDENCED_BY]->(:Chunk) RETURN count(f) AS n"
    ).single()["n"]

    print(f"[CHECK] {totals:,} nodes, {rels:,} relationships")
    print(f"[CHECK] Facts without an evidence chunk: {orphans}")

    for title, query in VERIFY_QUERIES.items():
        print(f"\n{title}:")
        for record in session.run(query):
            print("   ", dict(record))


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(description="Load FinSage entities into Neo4j")
    parser.add_argument("--no-reset", action="store_true", help="keep existing FinSage nodes")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    print()
    print("=" * 70)
    print("FinSage - NEO4J GRAPH BUILDER")
    print("=" * 70)

    driver, database = connect()
    print(f"[INFO] Connected to Neo4j ({database})")

    try:
        with driver.session(database=database) as session:

            if not args.verify_only:

                graph = load_graph_files()
                started = time.time()

                if not args.no_reset:
                    reset(session)

                create_schema(session, {label for label, _ in graph.nodes})
                write_nodes(session, graph)
                write_relationships(session, graph)

                print(f"[SUCCESS] Graph loaded in {time.time() - started:.0f}s")

            verify(session)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
