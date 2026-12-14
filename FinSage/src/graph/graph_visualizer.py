"""
FinSage - Knowledge Graph Visualizer

Purpose
-------
Render interactive views of the FinSage Neo4j graph as self-contained
HTML pages (vis-network). Open them in any browser: drag, zoom, hover
for details, click a node to see all its properties.

Views
-----
    schema     node labels and relationship types with counts (the data model)
    overview   the 3 companies: PEER_OF, COMPETES_WITH, ACQUIRED,
               INVESTS_IN, subsidiaries, shared risk topics
    company    one company: filings, segments, products, geographies,
               subsidiaries / acquisitions, competitors, risk categories
               and topics, key reported metrics
    question   the graph evidence for one question, exactly as the graph
               retriever finds it:
               Company -> Fact -> Metric / FiscalYear / Segment
                            \-> Table (cell) -> Chunk (citation)

Output
    data/graph/visualizations/<view>.html

Run from the FinSage root (Neo4j running):

    python src/graph/graph_visualizer.py --view all --open
    python src/graph/graph_visualizer.py --view company --company microsoft --open
    python src/graph/graph_visualizer.py --view question --question "Compare Apple and Microsoft net income in 2025" --open

Tip: Neo4j Browser (http://localhost:7474) is also available for ad-hoc
Cypher; this script adds curated, shareable views with a legend.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import webbrowser
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR / "graph"))
sys.path.insert(0, str(SRC_DIR))

from graph_builder import connect  # noqa: E402

PROJECT_ROOT = SRC_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "graph" / "visualizations"

# Colour + shape per node label (colour-blind-friendly palette).
STYLE = {
    "Company":      {"color": "#1f4e9c", "shape": "dot", "size": 34},
    "Organization": {"color": "#7f7f7f", "shape": "dot", "size": 16},
    "Filing":       {"color": "#5b8def", "shape": "box", "size": 14},
    "FiscalYear":   {"color": "#9ecae1", "shape": "ellipse", "size": 14},
    "Section":      {"color": "#c6dbef", "shape": "box", "size": 12},
    "Chunk":        {"color": "#bdbdbd", "shape": "box", "size": 10},
    "Table":        {"color": "#6baed6", "shape": "box", "size": 12},
    "Metric":       {"color": "#e6550d", "shape": "diamond", "size": 18},
    "Fact":         {"color": "#fd8d3c", "shape": "dot", "size": 14},
    "Segment":      {"color": "#31a354", "shape": "triangle", "size": 18},
    "Product":      {"color": "#74c476", "shape": "triangle", "size": 15},
    "Geography":    {"color": "#a1d99b", "shape": "triangleDown", "size": 15},
    "Risk":         {"color": "#de2d26", "shape": "dot", "size": 12},
    "RiskCategory": {"color": "#a50f15", "shape": "hexagon", "size": 18},
    "RiskTopic":    {"color": "#fb6a4a", "shape": "hexagon", "size": 20},
    "Subsidiary":   {"color": "#756bb1", "shape": "star", "size": 18},
}

EDGE_COLORS = {
    "PEER_OF": "#1f4e9c", "COMPETES_WITH": "#7f7f7f", "ACQUIRED": "#756bb1",
    "SUBSIDIARY_OF": "#9e9ac8", "INVESTS_IN": "#54278f", "HAS_RISK": "#de2d26",
    "ABOUT_TOPIC": "#fb6a4a", "REPORTED": "#fd8d3c", "OF_METRIC": "#e6550d",
    "EVIDENCED_BY": "#636363", "FROM_CELL": "#6baed6",
}

KEY_METRICS = [
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax", "us-gaap:NetIncomeLoss",
    "us-gaap:OperatingIncomeLoss", "us-gaap:EarningsPerShareDiluted", "us-gaap:Assets",
    "us-gaap:NetCashProvidedByUsedInOperatingActivities", "us-gaap:ResearchAndDevelopmentExpense",
]


# ============================================================
# GRAPH COLLECTOR
# ============================================================

class VisGraph:
    """
    Collects nodes/edges (deduplicated) in vis-network format.
    """

    def __init__(self, title: str, subtitle: str = ""):
        self.title = title
        self.subtitle = subtitle
        self.nodes: dict[str, dict] = {}
        self.edges: dict[tuple, dict] = {}

    def node(self, label: str, key: str, name: str | None = None, props: dict | None = None, size=None) -> str:
        node_id = f"{label}:{key}"
        if node_id not in self.nodes:
            style = STYLE.get(label, {"color": "#999999", "shape": "dot", "size": 12})
            caption = (name or key)
            caption = caption if len(caption) <= 38 else caption[:36] + "…"
            details = {k: v for k, v in (props or {}).items() if v not in (None, "", [])}
            self.nodes[node_id] = {
                "id": node_id,
                "label": caption,
                "group": label,
                "shape": style["shape"],
                "size": size or style["size"],
                "color": style["color"],
                "title": f"{label}: {name or key}",
                "details": {"label": label, "key": key, **details},
            }
        return node_id

    def edge(self, source: str, target: str, rel_type: str, label: str | None = None, props: dict | None = None,
             width: float = 1.0, dashes: bool = False) -> None:
        key = (source, target, rel_type, label)
        if key in self.edges:
            return
        self.edges[key] = {
            "from": source, "to": target, "label": label if label is not None else rel_type,
            "arrows": "to", "color": EDGE_COLORS.get(rel_type, "#9e9e9e"), "width": width,
            "dashes": dashes, "title": rel_type + (f" — {json.dumps(props, ensure_ascii=False)[:300]}" if props else ""),
        }

    def write(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_html(self), encoding="utf-8")
        return path


# ============================================================
# QUERIES
# ============================================================

def run(session, query: str, **params) -> list[dict]:
    return [r.data() for r in session.run(query, **params)]


def short_props(node: dict, keep: tuple[str, ...]) -> dict:
    return {k: node.get(k) for k in keep if node.get(k) not in (None, "", [])}


def build_schema(session) -> VisGraph:

    g = VisGraph("FinSage graph schema", "Node labels and relationship types (counts from Neo4j)")

    counts = run(session, """
        MATCH (n:FinSage)
        WITH [l IN labels(n) WHERE l <> 'FinSage'][0] AS label, count(*) AS n
        RETURN label, n ORDER BY n DESC
    """)
    for row in counts:
        size = 14 + min(30, row["n"] ** 0.4)
        g.node(row["label"], row["label"], f"{row['label']} ({row['n']:,})", {"count": row["n"]}, size=size)

    rels = run(session, """
        MATCH (a:FinSage)-[r]->(b:FinSage)
        WITH [l IN labels(a) WHERE l <> 'FinSage'][0] AS s, type(r) AS t,
             [l IN labels(b) WHERE l <> 'FinSage'][0] AS e, count(*) AS n
        RETURN s, t, e, n ORDER BY n DESC
    """)
    for row in rels:
        g.edge(f"{row['s']}:{row['s']}", f"{row['e']}:{row['e']}", row["t"],
               label=f"{row['t']} ({row['n']:,})", props={"count": row["n"]},
               width=1 + min(6, row["n"] ** 0.25))
    return g


def build_overview(session) -> VisGraph:

    g = VisGraph("FinSage overview", "Companies, peers, competitors, acquisitions, investments and shared risk topics")

    companies = run(session, "MATCH (c:Company) WHERE c.in_dataset RETURN c")
    ids = {}
    for row in companies:
        c = row["c"]
        ids[c["key"]] = g.node("Company", c["key"], c["name"], short_props(c, ("ticker", "cik", "fiscal_year_end")))

    for row in run(session, "MATCH (a:Company)-[r:PEER_OF]->(b:Company) WHERE a.key < b.key RETURN a.key AS a, b.key AS b"):
        g.edge(ids[row["a"]], ids[row["b"]], "PEER_OF", dashes=True)

    for row in run(session, """
        MATCH (c:Company)-[r:COMPETES_WITH]->(o)
        RETURN c.key AS c, labels(o) AS labels, o.key AS key, coalesce(o.name, o.key) AS name,
               collect(DISTINCT r.context) AS contexts
    """):
        label = "Company" if "Company" in row["labels"] else "Organization"
        target = g.node(label, row["key"], row["name"])
        g.edge(ids[row["c"]], target, "COMPETES_WITH", label="competes", props={"contexts": row["contexts"]})

    for row in run(session, """
        MATCH (c:Company)-[r:ACQUIRED]->(s:Subsidiary)
        RETURN c.key AS c, s.key AS key, s.name AS name, r.date AS date, r.consideration AS price, r.legal_name AS legal
    """):
        target = g.node("Subsidiary", row["key"], row["name"], {"legal_name": row["legal"]})
        g.edge(ids[row["c"]], target, "ACQUIRED", label=f"acquired {row['date'] or ''}".strip(),
               props={"date": row["date"], "consideration": row["price"]}, width=2)

    for row in run(session, """
        MATCH (s:Subsidiary)-[r:SUBSIDIARY_OF]->(c:Company) WHERE r.confidence = 'curated'
        RETURN c.key AS c, s.key AS key, s.name AS name
    """):
        target = g.node("Subsidiary", row["key"], row["name"])
        g.edge(target, ids[row["c"]], "SUBSIDIARY_OF", label="subsidiary (curated)", dashes=True)

    for row in run(session, "MATCH (c:Company)-[:INVESTS_IN]->(o) RETURN c.key AS c, o.key AS key, o.name AS name"):
        g.edge(ids[row["c"]], g.node("Organization", row["key"], row["name"]), "INVESTS_IN", label="invests in", width=2)

    # Risk topics, edge width = number of that company's risks on the topic.
    for row in run(session, """
        MATCH (c:Company)-[:HAS_RISK]->(:Risk)-[a:ABOUT_TOPIC]->(t:RiskTopic)
        WITH c, t, count(*) AS n, sum(CASE WHEN a.in_title THEN 1 ELSE 0 END) AS titled
        RETURN c.key AS c, t.key AS topic, n, titled
    """):
        topic = g.node("RiskTopic", row["topic"], row["topic"])
        g.edge(ids[row["c"]], topic, "ABOUT_TOPIC", label=str(row["n"]),
               props={"risks": row["n"], "topic_in_title": row["titled"]}, width=0.5 + row["n"] / 3)
    return g


def build_company(session, company: str) -> VisGraph:

    rows = run(session, "MATCH (c:Company {key: $k}) RETURN c", k=company)
    if not rows:
        raise ValueError(f"Company '{company}' not in graph")
    c = rows[0]["c"]

    g = VisGraph(f"{c['name']} — knowledge graph", "Filings, business structure, ownership, competition, risks and key metrics")
    cid = g.node("Company", company, c["name"], short_props(c, ("ticker", "cik", "fiscal_year_end", "registrant_name")))

    for row in run(session, "MATCH (:Company {key:$k})-[:FILED]->(f:Filing) RETURN f", k=company):
        f = row["f"]
        g.edge(cid, g.node("Filing", f["key"], f"10-K FY{f['fiscal_year']}", short_props(f, ("period_end", "source_file"))), "FILED")

    for rel, label in (("HAS_SEGMENT", "Segment"), ("HAS_PRODUCT", "Product"), ("OPERATES_IN", "Geography")):
        for row in run(session, f"MATCH (:Company {{key:$k}})-[:{rel}]->(e:{label}) RETURN e", k=company):
            e = row["e"]
            if (e.get("name") or "").lower() in ("product", "service", "service and other"):
                continue
            g.edge(cid, g.node(label, e["key"], e.get("name"), short_props(e, ("member", "axis"))), rel,
                   label=rel.replace("HAS_", "").replace("_", " ").lower())

    for row in run(session, """
        MATCH (s:Subsidiary)-[r:SUBSIDIARY_OF]->(:Company {key:$k})
        OPTIONAL MATCH (:Company {key:$k})-[a:ACQUIRED]->(s)
        RETURN s, r.confidence AS conf, a.date AS date, a.consideration AS price
    """, k=company):
        s = row["s"]
        sid = g.node("Subsidiary", s["key"], s["name"], short_props(s, ("legal_name",)))
        if row["date"]:
            g.edge(cid, sid, "ACQUIRED", label=f"acquired {row['date']}", props={"consideration": row["price"]}, width=2)
        else:
            g.edge(sid, cid, "SUBSIDIARY_OF", label=f"subsidiary ({row['conf']})", dashes=True)

    for row in run(session, """
        MATCH (:Company {key:$k})-[r:COMPETES_WITH]->(o)
        RETURN o.key AS key, coalesce(o.name, o.key) AS name, labels(o) AS labels, collect(DISTINCT r.context) AS ctx
    """, k=company):
        label = "Company" if "Company" in row["labels"] else "Organization"
        g.edge(cid, g.node(label, row["key"], row["name"]), "COMPETES_WITH", label="competes",
               props={"contexts": row["ctx"]})

    for row in run(session, "MATCH (:Company {key:$k})-[:INVESTS_IN]->(o) RETURN o", k=company):
        g.edge(cid, g.node("Organization", row["o"]["key"], row["o"]["name"]), "INVESTS_IN", label="invests in")

    # Risks grouped by category, each risk linked to its topics.
    for row in run(session, """
        MATCH (:Company {key:$k})-[:HAS_RISK]->(r:Risk)
        OPTIONAL MATCH (r)-[:IN_CATEGORY]->(cat:RiskCategory)
        OPTIONAL MATCH (r)-[a:ABOUT_TOPIC]->(t:RiskTopic) WHERE a.in_title
        RETURN r, cat, collect(t.key) AS topics
    """, k=company):
        r = row["r"]
        rid = g.node("Risk", r["key"], r["title"], short_props(r, ("title", "category", "fiscal_years", "summary")))
        if row["cat"]:
            cat = g.node("RiskCategory", row["cat"]["key"], row["cat"]["name"])
            g.edge(cid, cat, "HAS_RISK", label="")
            g.edge(cat, rid, "IN_CATEGORY", label="")
        else:
            g.edge(cid, rid, "HAS_RISK", label="")
        for topic in row["topics"]:
            g.edge(rid, g.node("RiskTopic", topic, topic), "ABOUT_TOPIC", label="")

    # Key metrics with their latest reported values.
    for row in run(session, """
        MATCH (:Company {key:$k})-[:REPORTED]->(f:Fact)-[:OF_METRIC]->(m:Metric)
        WHERE m.key IN $metrics AND NOT f.has_dimensions
        WITH m, f ORDER BY f.period_year DESC, f.filing_year DESC
        WITH m, collect(f)[0] AS f
        RETURN m, f
    """, k=company, metrics=KEY_METRICS):
        m, f = row["m"], row["f"]
        mid = g.node("Metric", m["key"], m["name"], {"concept": m.get("concept")})
        g.edge(cid, mid, "REPORTED_METRIC", label=f"FY{f['period_year']}: {f['raw']} {f.get('display_unit', '')}",
               props={"cell": (f.get("cells") or [None])[0], "chunk": (f.get("chunk_ids") or [None])[0]})
    return g


def build_question(session, question: str) -> VisGraph:

    from graph_retriever import GraphRetriever

    retriever = GraphRetriever.load()
    try:
        context = retriever.retrieve(question)
    finally:
        retriever.close()

    analysis = context["analysis"]
    g = VisGraph(
        "Graph evidence for a question",
        f"Q: {question} — companies {analysis['companies']}, years {analysis['years']}, "
        f"metrics {analysis['metric_phrases']}, intents {analysis['intents']}",
    )

    fact_ids = [f["fact_id"] for f in context["facts"]]

    for row in run(session, """
        MATCH (c:Company)-[:REPORTED]->(f:Fact) WHERE f.key IN $ids
        MATCH (f)-[:OF_METRIC]->(m:Metric)
        MATCH (f)-[:FOR_PERIOD]->(y:FiscalYear)
        OPTIONAL MATCH (f)-[cell:FROM_CELL]->(t:Table)
        OPTIONAL MATCH (f)-[:EVIDENCED_BY]->(ch:Chunk)
        OPTIONAL MATCH (f)-[:FOR_SEGMENT|FOR_PRODUCT|FOR_GEOGRAPHY]->(d)
        RETURN c, f, m, y, collect(DISTINCT {t: t, cell: cell.cell}) AS cells,
               collect(DISTINCT ch) AS chunks, collect(DISTINCT d) AS dims
    """, ids=fact_ids):
        c, f, m = row["c"], row["f"], row["m"]
        cid = g.node("Company", c["key"], c["name"])
        fid = g.node("Fact", f["key"], f"{f['raw']} {f.get('display_unit', '')}",
                     short_props(f, ("label", "period_year", "period_end", "value_scaled", "statement_type",
                                     "filing_id", "cells", "xbrl_concept")))
        g.edge(cid, fid, "REPORTED", label="reported")
        g.edge(fid, g.node("Metric", m["key"], m["name"]), "OF_METRIC", label="metric")
        g.edge(fid, g.node("FiscalYear", str(row["y"]["year"]), f"FY{row['y']['year']}"), "FOR_PERIOD", label="period")
        for d in row["dims"]:
            if d:
                label = next(l for l in d.labels if l != "FinSage") if hasattr(d, "labels") else "Segment"
                g.edge(fid, g.node(label, d["key"], d.get("name")), "FOR_SEGMENT", label="for")
        for item in row["cells"][:2]:
            t = item.get("t")
            if t:
                tid = g.node("Table", t["key"], t.get("title") or t["key"], short_props(t, ("statement_type", "unit_line")))
                g.edge(fid, tid, "FROM_CELL", label=item.get("cell") or "cell")
        for ch in row["chunks"][:2]:
            g.edge(fid, g.node("Chunk", ch["key"], ch["key"], {"content": (ch.get("content") or "")[:600]}),
                   "EVIDENCED_BY", label="cites")

    for rel in context["relations"]:
        src = g.node("Company", rel["source"], rel["source"]) if rel["relation"] != "SUBSIDIARY_OF" else g.node("Subsidiary", rel["source"], rel["source"])
        tgt_label = {"ACQUIRED": "Subsidiary", "SUBSIDIARY_OF": "Company", "INVESTS_IN": "Organization"}.get(rel["relation"], "Organization")
        tgt = g.node(tgt_label, rel["target"], rel["target"])
        g.edge(src, tgt, rel["relation"], label=(rel.get("context") or rel["relation"])[:40])
        for chunk_id in (rel.get("chunk_ids") or [])[:2]:
            g.edge(src if rel["relation"] == "SUBSIDIARY_OF" else tgt, g.node("Chunk", chunk_id, chunk_id), "EVIDENCED_BY", label="cites")

    for risk in context["risks"]:
        cid = g.node("Company", risk["company_id"], risk["company_id"].title())
        rid = g.node("Risk", risk["risk_key"], risk["title"], {"title": risk["title"], "match": risk.get("match"), "topics": risk.get("topics")})
        g.edge(cid, rid, "HAS_RISK", label=risk.get("match", ""))
        for chunk_id in (risk.get("chunk_ids") or [])[:2]:
            g.edge(rid, g.node("Chunk", chunk_id, chunk_id), "EVIDENCED_BY", label="cites")

    if not g.nodes:
        g.node("Organization", "none", "No graph evidence for this question")
    return g


# ============================================================
# HTML
# ============================================================

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  :root { --bg:#ffffff; --fg:#1d1d1f; --muted:#6e6e73; --panel:#f5f5f7; --border:#d2d2d7; }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#16181d; --fg:#e8e8ed; --muted:#a1a1a6; --panel:#20232a; --border:#3a3d45; }
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background:var(--bg); color:var(--fg); }
  header { padding:12px 16px; border-bottom:1px solid var(--border); }
  h1 { font-size:18px; margin:0 0 4px; }
  header p { margin:0; color:var(--muted); font-size:13px; }
  main { display:flex; height: calc(100vh - 64px); }
  #graph { flex:1; min-width:0; }
  aside { width:340px; max-width:40vw; border-left:1px solid var(--border); background:var(--panel); padding:12px; overflow:auto; font-size:13px; }
  .legend span { display:inline-flex; align-items:center; gap:6px; margin:0 10px 6px 0; }
  .legend i { width:12px; height:12px; border-radius:3px; display:inline-block; }
  #details pre { white-space:pre-wrap; word-break:break-word; font-size:12px; background:var(--bg); padding:8px; border-radius:6px; border:1px solid var(--border); }
  input { width:100%; padding:6px 8px; margin:8px 0; border:1px solid var(--border); border-radius:6px; background:var(--bg); color:var(--fg); }
  @media (max-width: 700px) { main { flex-direction:column; height:auto; } #graph { height:70vh; } aside { width:auto; max-width:none; border-left:none; } }
</style>
</head>
<body>
<header><h1>__TITLE__</h1><p>__SUBTITLE__</p></header>
<main>
  <div id="graph"></div>
  <aside>
    <div class="legend">__LEGEND__</div>
    <input id="search" placeholder="Find a node (press Enter)">
    <div id="details"><p>Click a node or edge to see its properties. Drag to move, scroll to zoom.</p></div>
    <p style="color:var(--muted)">__COUNTS__</p>
  </aside>
</main>
<script>
const nodes = new vis.DataSet(__NODES__);
const edges = new vis.DataSet(__EDGES__);
const dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
const network = new vis.Network(document.getElementById('graph'), {nodes, edges}, {
  nodes: { font: { color: dark ? '#e8e8ed' : '#1d1d1f', size: 13 }, borderWidth: 1 },
  edges: { font: { size: 10, color: dark ? '#a1a1a6' : '#555', strokeWidth: 0, align: 'middle' },
           smooth: { type: 'dynamic' }, arrows: { to: { scaleFactor: 0.5 } } },
  physics: { solver: 'forceAtlas2Based', forceAtlas2Based: { gravitationalConstant: -60, springLength: 120 },
             stabilization: { iterations: 250 } },
  interaction: { hover: true, tooltipDelay: 120 }
});
const details = document.getElementById('details');
function show(obj) {
  const box = document.createElement('div');
  const pre = document.createElement('pre');
  pre.textContent = JSON.stringify(obj, null, 2);
  box.appendChild(pre);
  details.replaceChildren(box);
}
network.on('click', params => {
  if (params.nodes.length) show(nodes.get(params.nodes[0]).details);
  else if (params.edges.length) { const e = edges.get(params.edges[0]); show({relationship: e.title}); }
});
document.getElementById('search').addEventListener('keydown', ev => {
  if (ev.key !== 'Enter') return;
  const q = ev.target.value.toLowerCase();
  const hit = nodes.get().find(n => (n.label || '').toLowerCase().includes(q) || n.id.toLowerCase().includes(q));
  if (hit) { network.selectNodes([hit.id]); network.focus(hit.id, { scale: 1.3, animation: true }); show(hit.details); }
});
</script>
</body>
</html>
"""


def safe_json(data) -> str:
    # Prevent "</script>" inside data from closing the script tag.
    return json.dumps(data, ensure_ascii=False, default=str).replace("</", "<\\/")


def render_html(g: VisGraph) -> str:
    used = sorted({n["group"] for n in g.nodes.values()})
    legend = "".join(
        f'<span><i style="background:{STYLE.get(label, {}).get("color", "#999")}"></i>{html.escape(label)}</span>'
        for label in used
    )
    return (
        HTML_TEMPLATE
        .replace("__TITLE__", html.escape(g.title))
        .replace("__SUBTITLE__", html.escape(g.subtitle))
        .replace("__LEGEND__", legend)
        .replace("__COUNTS__", f"{len(g.nodes)} nodes, {len(g.edges)} edges")
        .replace("__NODES__", safe_json(list(g.nodes.values())))
        .replace("__EDGES__", safe_json(list(g.edges.values())))
    )


# ============================================================
# MAIN
# ============================================================

def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def main():

    parser = argparse.ArgumentParser(description="Visualize the FinSage knowledge graph")
    parser.add_argument("--view", choices=["schema", "overview", "company", "question", "all"], default="all")
    parser.add_argument("--company", default="apple", help="for --view company (apple | microsoft | amazon)")
    parser.add_argument("--question", default="Compare Apple and Microsoft net income in 2025")
    parser.add_argument("--open", action="store_true", help="open the result(s) in the browser")
    args = parser.parse_args()

    driver, database = connect()
    written: list[Path] = []

    try:
        with driver.session(database=database) as session:

            if args.view in ("schema", "all"):
                written.append(build_schema(session).write(OUTPUT_DIR / "schema.html"))

            if args.view in ("overview", "all"):
                written.append(build_overview(session).write(OUTPUT_DIR / "overview.html"))

            if args.view == "company":
                written.append(build_company(session, args.company).write(OUTPUT_DIR / f"company_{args.company}.html"))
            elif args.view == "all":
                for company in ("apple", "microsoft", "amazon"):
                    written.append(build_company(session, company).write(OUTPUT_DIR / f"company_{company}.html"))

            if args.view in ("question", "all"):
                written.append(build_question(session, args.question).write(
                    OUTPUT_DIR / f"question_{slug(args.question)}.html"))
    finally:
        driver.close()

    for path in written:
        print(f"[SUCCESS] {path}")

    if args.open:
        for path in written:
            webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
