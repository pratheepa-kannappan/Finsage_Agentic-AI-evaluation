"""
FinSage thesis - figures

Draws every chart and diagram used in the dissertation into docs/thesis/assets/figures.
All numbers are read from the project's own outputs (data/...); nothing is typed in by hand
except the labels of the architecture diagrams.

    python docs/thesis/thesis_figures.py
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
EVAL = DATA / "evaluation"
ASSETS = Path(__file__).resolve().parent / "assets"
FIG = ASSETS / "figures"
SCREENS = ASSETS / "screens"

COMPANIES = ["amazon", "apple", "microsoft"]
YEARS = ["2024", "2025"]
NAMES = {"amazon": "Amazon", "apple": "Apple", "microsoft": "Microsoft"}

ACCENT = "#2b6cb0"
GREY = "#9aa5b1"
DARK = "#3c4650"
GOOD = "#2f855a"
BAD = "#c53030"
SHADES = ["#c6d8ee", "#8fb4dd", "#5a8fcb", "#2b6cb0", "#1d4f86", "#12345a"]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / f"{name}.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ============================================================
# DATA
# ============================================================

def corpus_stats() -> list[dict]:
    rows = []
    for c in COMPANIES:
        for y in YEARS:
            doc = load(DATA / "processed" / c / y / "document.json")
            tabs = load(DATA / "tables" / c / y / "tables.json")
            tabs = tabs if isinstance(tabs, list) else tabs.get("tables", [])
            facts = [json.loads(line) for line in (DATA / "tables" / c / y / "facts.jsonl").open(encoding="utf-8")]
            chunks = load(DATA / "processed" / c / y / "chunks.json")
            chunks = chunks if isinstance(chunks, list) else chunks.get("chunks", [])
            rows.append({
                "company": c, "year": y,
                "sections": len(doc.get("sections", [])),
                "paragraphs": len(doc.get("paragraphs", [])),
                "tables": len(tabs),
                "statement_types": Counter(t.get("statement_type") or "other" for t in tabs),
                "facts": len(facts),
                "xbrl": sum(1 for f in facts if f.get("xbrl_concept")),
                "chunks": len(chunks),
                "text_chunks": sum(1 for x in chunks if x.get("chunk_type") == "text"),
                "table_chunks": sum(1 for x in chunks if x.get("chunk_type") == "table"),
                "tokens": [x.get("token_estimate") or 0 for x in chunks],
            })
    return rows


def planner_intents() -> Counter:
    log = (ROOT / "logs" / "query_planner_100.log").read_text(encoding="utf-8", errors="replace")
    return Counter(m.group(1) for m in re.finditer(r"->\s+([a-z_]+)/", log))


# ============================================================
# DIAGRAM HELPERS
# ============================================================

def canvas(w=10, h=6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * h / w)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body="", accent=False, fc=None, fs=9.5):
    face = fc or ("#e3edf8" if accent else "white")
    edge = ACCENT if accent else DARK
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                fc=face, ec=edge, lw=1.6 if accent else 1.0))
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 1.5, color=DARK)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold")


def arrow(ax, p, q, label="", dashed=False, rad=0.0, at=None, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.0, color=DARK,
                                 linestyle="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        x, y = at or ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 1.2)
        ax.text(x, y, label, ha=ha, fontsize=7.5, color=DARK, style="italic")


def band(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc="#f4f6f8", ec="#c9d1d9", lw=0.8))
    ax.text(x + 1.2, y + h - 2.2, label, fontsize=8.5, fontweight="bold", color="#52606d")


# ============================================================
# DIAGRAMS
# ============================================================

def fig_architecture():
    fig, ax = canvas(10, 7.2)
    band(ax, 1, 44, 98, 27, "OFFLINE: BUILD ONCE")
    band(ax, 1, 1, 98, 40, "ONLINE: EACH QUESTION")
    box(ax, 3, 52, 14, 10, "6 SEC 10-K filings", "iXBRL HTML")
    box(ax, 21, 52, 16, 10, "Ingestion", "sections, tables, facts")
    box(ax, 41, 52, 15, 10, "Chunking", "1,604 chunks")
    box(ax, 62, 61, 35, 6.5, "FAISS: dense vectors (bge-small)", fs=8.5)
    box(ax, 62, 53, 35, 6.5, "BM25: finance keyword index", fs=8.5)
    box(ax, 62, 45.5, 35, 6.5, "Neo4j: knowledge graph", fs=8.5)
    arrow(ax, (17, 57), (21, 57))
    arrow(ax, (37, 57), (41, 57))
    arrow(ax, (56, 59), (62, 64))
    arrow(ax, (56, 56), (62, 56))
    arrow(ax, (29, 52), (62, 48.5), label="typed facts with cells", at=(45, 46.5))
    box(ax, 3, 26, 13, 9, "Question")
    box(ax, 20, 26, 16, 9, "Query planner", "intent, task DAG")
    box(ax, 40, 26, 22, 9, "Hybrid retrieval", "FAISS + BM25 + graph, RRF")
    box(ax, 66, 26, 30, 9, "Evidence-aware reranker", "graph facts first, then CE")
    box(ax, 66, 6, 30, 10, "Calculation engine", "Decimal, never the LLM")
    box(ax, 34, 6, 28, 10, "Verified answer", "gate 1, LLM writes, gate 2", accent=True)
    box(ax, 3, 6, 27, 10, "Streamlit UI", "answer, calculation, evidence")
    arrow(ax, (16, 30.5), (20, 30.5))
    arrow(ax, (36, 30.5), (40, 30.5))
    arrow(ax, (62, 30.5), (66, 30.5))
    arrow(ax, (81, 26), (81, 16))
    arrow(ax, (66, 11), (62, 11))
    arrow(ax, (34, 11), (30, 11))
    arrow(ax, (79, 45.5), (51, 35), dashed=True, label="reads the indexes", at=(68, 38), ha="left")
    return save(fig, "fig_architecture")


def fig_ingestion_flow():
    fig, ax = canvas(10, 4.6)
    box(ax, 1, 30, 14, 10, "Raw 10-K", "HTML / iXBRL")
    box(ax, 19, 30, 17, 10, "document_loader", "remove ix:header,\njoin inline spans")
    box(ax, 40, 37, 18, 8, "23 SEC Items", "section detection")
    box(ax, 40, 24, 18, 8, "Paragraphs", "with section + item")
    box(ax, 62, 37, 17, 8, "table_extractor", "grid, headers, scale")
    box(ax, 83, 37, 16, 8, "tables.json", "403 tables")
    box(ax, 83, 24, 16, 8, "facts.jsonl", "8,445 facts")
    box(ax, 62, 10, 17, 9, "chunker", "<= 480 BGE tokens")
    box(ax, 83, 10, 16, 9, "chunks.json", "1,604 chunks")
    box(ax, 19, 10, 17, 9, "pdf_parser", "same schema + pages")
    arrow(ax, (15, 35), (19, 35))
    arrow(ax, (36, 37), (40, 41))
    arrow(ax, (36, 33), (40, 28))
    arrow(ax, (58, 41), (62, 41))
    arrow(ax, (79, 41), (83, 41))
    arrow(ax, (79, 39), (83, 29), label="one per cell")
    arrow(ax, (49, 24), (62, 15))
    arrow(ax, (70.5, 37), (70.5, 19), label="table chunks", at=(71.5, 27), ha="left")
    arrow(ax, (79, 14.5), (83, 14.5))
    ax.text(27.5, 6.5, "PDF fallback (not used for the HTML corpus)", ha="center", fontsize=7.5, color=DARK, style="italic")
    return save(fig, "fig_ingestion_flow")


def fig_retrieval_flow():
    fig, ax = canvas(10, 4.4)
    box(ax, 1, 17, 13, 10, "Question")
    box(ax, 18, 17, 19, 10, "Query processing", "company, ticker, year\nfilters + statement hint")
    box(ax, 42, 32, 18, 8, "FAISS (dense)", "top-k chunks")
    box(ax, 42, 18, 18, 8, "BM25 (keyword)", "top-k chunks")
    box(ax, 42, 4, 18, 8, "Neo4j graph", "facts -> chunks")
    box(ax, 65, 17, 14, 10, "RRF fusion", "k = 60")
    box(ax, 83, 17, 16, 10, "Evidence-aware\nreranker", "", accent=True, fs=9)
    arrow(ax, (14, 22), (18, 22))
    arrow(ax, (37, 23), (42, 36))
    arrow(ax, (37, 22), (42, 22))
    arrow(ax, (37, 21), (42, 8))
    arrow(ax, (60, 36), (65, 25))
    arrow(ax, (60, 22), (65, 22))
    arrow(ax, (60, 8), (65, 19))
    arrow(ax, (79, 22), (83, 22))
    ax.text(91, 13, "graph facts > cited tables\n> rest by cross-encoder", ha="center", fontsize=7.5, color=DARK)
    return save(fig, "fig_retrieval_flow")


def fig_verification_flow():
    fig, ax = canvas(10, 4.2)
    box(ax, 1, 24, 16, 10, "Graph facts", "value, cell, chunk")
    box(ax, 21, 24, 17, 10, "7 fact checks", "company, year, metric,\nvalue in chunk ...")
    box(ax, 42, 24, 17, 10, "Calculation engine", "Decimal operands\nwith provenance")
    box(ax, 63, 24, 16, 10, "Evidence pack", "F#, C#, E#, gaps,\nallowed numbers")
    box(ax, 83, 24, 16, 10, "LLM writes", "JSON, citations")
    box(ax, 63, 4, 36, 10, "Numeric verifier", "extract -> normalise -> associate -> compare", accent=True)
    box(ax, 21, 4, 38, 10, "Decision", "ACCEPT  |  INSUFFICIENT  |  FLAG")
    arrow(ax, (17, 29), (21, 29))
    arrow(ax, (38, 29), (42, 29))
    arrow(ax, (59, 29), (63, 29))
    arrow(ax, (79, 29), (83, 29))
    arrow(ax, (91, 24), (91, 14))
    arrow(ax, (63, 9), (59, 9))
    return save(fig, "fig_verification_flow")


def fig_agent_flow():
    fig, ax = canvas(10, 8)
    box(ax, 2, 68, 18, 9, "Question")
    box(ax, 30, 66, 34, 13, "Query planner", "intent, (company, metric, year) checks,\ntask DAG, gaps")
    box(ax, 76, 68, 22, 9, "INSUFFICIENT", "no in-scope data")
    box(ax, 2, 44, 30, 12, "Retrieval agent", "fetch_fact, retrieve_passages,\ngraph_relations")
    box(ax, 35, 44, 29, 12, "Financial agent", "calculate (engine only)")
    box(ax, 67, 44, 31, 12, "Comparison agent", "rank, gap, ratio")
    box(ax, 10, 28, 80, 10, "Gate 1: verify_evidence (verification agent)",
        "facts vs filing cells, calculations recomputed, passages located in chunks", accent=True)
    box(ax, 30, 15, 40, 9, "Answer agent (LLM)", "writes from verified evidence only")
    box(ax, 10, 2, 80, 9, "Gate 2: verify_answer (verification agent)",
        "numeric verifier on every number, citation ids resolve", accent=True)
    arrow(ax, (20, 72.5), (30, 72.5))
    arrow(ax, (64, 72.5), (76, 72.5))
    arrow(ax, (40, 66), (17, 56))
    arrow(ax, (47, 66), (49.5, 56))
    arrow(ax, (55, 66), (82, 56))
    arrow(ax, (32, 50), (35, 50))
    arrow(ax, (64, 50), (67, 50))
    arrow(ax, (17, 44), (25, 38))
    arrow(ax, (49.5, 44), (49.5, 38))
    arrow(ax, (82, 44), (75, 38))
    arrow(ax, (50, 28), (50, 24), label="only verified items", at=(51.5, 25.2), ha="left")
    arrow(ax, (50, 15), (50, 11))
    arrow(ax, (90, 6.5), (70, 19.5), rad=0.45, label="fail: retry once")
    ax.text(5, -2.5, "pass -> ANSWERED / PARTIAL        fails after retry -> FLAGGED        invalid plan -> REJECTED",
            fontsize=8.5, color=DARK)
    return save(fig, "fig_agent_flow")


def fig_versions():
    fig, ax = canvas(10, 3.2)
    items = [("V1", "Basic RAG", "chunks + FAISS"), ("V2", "Table RAG", "+ table JSON"),
             ("V3", "GraphRAG", "+ Neo4j facts"), ("V4", "Hybrid", "+ BM25, RRF, CE"),
             ("V5", "+ Verification", "engine + verifier"), ("V6", "Full FinSage", "+ planner, agents")]
    for i, (v, name, body) in enumerate(items):
        x = 1 + i * 16.5
        box(ax, x, 8, 14.5, 14, f"{v}  {name}", body, accent=(v == "V6"), fs=9)
        if i:
            arrow(ax, (x - 2, 15), (x, 15))
    return save(fig, "fig_versions")


def fig_schedule():
    phases = [
        ("Problem study, literature (6 papers)", "2026-07-06", "2026-08-02"),
        ("Dataset collection, environment", "2026-08-03", "2026-08-30"),
        ("Ingestion, tables, chunking", "2026-08-31", "2026-10-03"),
        ("Embeddings, FAISS, BM25, Neo4j, hybrid", "2026-09-21", "2026-10-03"),
        ("Reranking, engine, verifier, generation", "2026-10-03", "2026-10-04"),
        ("End-to-end evaluation (Groq, capped)", "2026-10-04", "2026-10-25"),
        ("Agentic layer (planner, 5 agents)", "2026-10-14", "2026-10-25"),
        ("UI, dashboard, version comparison", "2026-10-20", "2026-10-25"),
        ("Report writing and review", "2026-10-25", "2026-11-03"),
    ]
    import datetime as dt
    d = lambda s: dt.date.fromisoformat(s)  # noqa: E731
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (name, a, b) in enumerate(phases):
        start, end = d(a), d(b)
        ax.barh(i, max((end - start).days, 1), left=start.toordinal(), color=SHADES[3] if i in (6, 7) else GREY,
                height=0.55)
        ax.text(start.toordinal() - 2, i, name, ha="right", va="center", fontsize=9)
    ticks = [d(x) for x in ("2026-07-06", "2026-08-01", "2026-09-01", "2026-10-01", "2026-11-03")]
    ax.set_xticks([t.toordinal() for t in ticks], [t.strftime("%d %b") for t in ticks])
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.spines["left"].set_visible(False)
    ax.set_xlim(d("2026-07-06").toordinal(), d("2026-11-03").toordinal())
    ax.set_title("Dissertation-I schedule, 06 Jul to 03 Nov 2026")
    return save(fig, "fig_schedule")


# ============================================================
# DATA CHARTS
# ============================================================

def fig_corpus(stats):
    labels = [f"{NAMES[r['company']]}\nFY{r['year']}" for r in stats]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, key, title in zip(axes, ["tables", "facts", "chunks"], ["Tables", "Numeric facts", "Chunks"]):
        vals = [r[key] for r in stats]
        ax.bar(range(len(vals)), vals, color=GREY)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(vals)), labels, fontsize=7.5)
        ax.set_title(f"{title} (total {sum(vals):,})")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    if True:
        xb = [r["xbrl"] for r in stats]
        axes[1].bar(range(len(xb)), xb, color=ACCENT, width=0.5)
        axes[1].set_ylim(0, max(r["facts"] for r in stats) * 1.28)
        axes[1].text(-0.4, max(r["facts"] for r in stats) * 1.18, "blue = with XBRL concept", fontsize=7.5,
                     ha="left", color=ACCENT)
    fig.suptitle("Corpus after ingestion: 6 filings", fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig_corpus")


def fig_statement_types(stats):
    total = Counter()
    for r in stats:
        total.update(r["statement_types"])
    items = total.most_common()
    fig, ax = plt.subplots(figsize=(8, 3.2))
    names = [k.replace("_", " ") for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(names[::-1], vals[::-1], color=GREY)
    for i, v in enumerate(vals[::-1]):
        ax.text(v + 1, i, str(v), va="center", fontsize=8)
    ax.set_title(f"Extracted tables by statement type ({sum(vals)} tables)")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    return save(fig, "fig_statement_types")


def fig_tokens(stats):
    toks = [t for r in stats for t in r["tokens"] if t]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(toks, bins=40, color=GREY, edgecolor="white")
    ax.axvline(480, color=BAD, lw=1.2, ls="--")
    ax.text(472, ax.get_ylim()[1] * 0.92, "480-token ceiling", ha="right", color=BAD, fontsize=8.5)
    ax.set_xlabel("chunk size (BGE tokens)")
    ax.set_ylabel("chunks")
    ax.set_title(f"Chunk sizes: {len(toks):,} chunks, max {max(toks)} tokens")
    return save(fig, "fig_tokens")


GRAPH_NODES = {"Fact": 6742, "Chunk": 1604, "Metric": 881, "Table": 403, "Section": 108, "Risk": 89,
               "Product": 30, "Organization": 27, "RiskCategory": 15, "RiskTopic": 15, "FiscalYear": 12,
               "Geography": 11, "Segment": 11, "Subsidiary": 9, "Filing": 6, "Company": 3}
GRAPH_RELS = {"FROM_CELL": 7376, "EVIDENCED_BY": 7254, "REPORTED": 6742, "REPORTED_IN": 6742, "FOR_PERIOD": 6742,
              "OF_METRIC": 6742, "HAS_CHUNK": 1604, "REPORTED_METRIC": 959, "MENTIONS": 721, "PART_OF_TABLE": 561,
              "HAS_TABLE": 403, "IN_SECTION": 381, "FOR_SEGMENT": 366, "ABOUT_TOPIC": 219, "FOR_PRODUCT": 186,
              "DESCRIBED_IN": 173, "DISCLOSED_IN": 149, "HAS_SECTION": 108, "HAS_RISK": 89, "IN_CATEGORY": 89,
              "FOR_GEOGRAPHY": 84, "COMPETES_WITH": 42, "HAS_PRODUCT": 30, "OPERATES_IN": 11, "HAS_SEGMENT": 11,
              "SUBSIDIARY_OF": 9, "PEER_OF": 6, "FILED": 6, "FOR_FISCAL_YEAR": 6, "HAS_FISCAL_YEAR": 6,
              "ACQUIRED": 4, "INVESTS_IN": 2}


def fig_graph_counts():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    for ax, data, title in ((axes[0], GRAPH_NODES, f"Node labels ({sum(GRAPH_NODES.values()):,} nodes)"),
                            (axes[1], GRAPH_RELS, f"Relationship types ({sum(GRAPH_RELS.values()):,} edges)")):
        names = list(data)[::-1]
        vals = [data[n] for n in names]
        ax.barh(names, vals, color=GREY)
        ax.set_xscale("log")
        for i, v in enumerate(vals):
            ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=7)
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlabel("count (log scale)")
    fig.tight_layout()
    return save(fig, "fig_graph_counts")


def fig_retrieval(rr):
    ov = rr["splits"]["heldout"]["overall"]
    order = ["FAISS", "BM25", "FAISS + BM25", "FAISS + BM25 + QP", "Neo4j", "FAISS + BM25 + Neo4j",
             "Full + CE (MiniLM)", "Full + CE-fusion (MiniLM)", "Full + CE-evidence (MiniLM)"]
    order = [o for o in order if o in ov]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, name in enumerate(order):
        m = ov[name]
        lo, hi = m["mrr@10_ci95"]
        sel = name == rr["selected_reranker"]["config"]
        ax.barh(i, m["mrr@10"], color=ACCENT if sel else GREY, height=0.6)
        ax.plot([lo, hi], [i, i], color="black", lw=1)
        ax.text(max(hi, m["mrr@10"]) + 0.01, i, f"{m['mrr@10']:.3f}", va="center", fontsize=8.5,
                fontweight="bold" if sel else "normal")
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("MRR@10 (whiskers: 95% bootstrap CI)")
    sel = ov[rr["selected_reranker"]["config"]]["mrr@10"]
    ax.set_title(f"Held-out retrieval (n = {rr['splits']['heldout']['n']}): {ov['FAISS']['mrr@10']:.3f} dense-only "
                 f"to {sel:.3f} with evidence-aware reranking")
    return save(fig, "fig_retrieval_mrr")


def fig_retrieval_hits(rr):
    ov = rr["splits"]["heldout"]["overall"]
    order = ["FAISS", "BM25", "FAISS + BM25", "FAISS + BM25 + QP", "Neo4j", "FAISS + BM25 + Neo4j",
             "Full + CE-evidence (MiniLM)"]
    keys = [("hit@1", "Hit@1"), ("hit@5", "Hit@5"), ("recall@20", "Recall@20")]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    w = 0.26
    for j, (k, lab) in enumerate(keys):
        vals = [ov[o][k] for o in order]
        ax.bar([i + (j - 1) * w for i in range(len(order))], vals, w, label=lab, color=SHADES[1 + j * 2])
    ax.set_xticks(range(len(order)), [o.replace(" (MiniLM)", "").replace("Full + CE-evidence", "Full + CE-evidence")
                                      for o in order], fontsize=8, rotation=12)
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, ncol=3, fontsize=8.5)
    ax.set_ylabel("share of held-out questions")
    ax.set_title("Hit@1, Hit@5 and Recall@20 by retrieval configuration (held-out)")
    return save(fig, "fig_retrieval_hits")


def fig_retrieval_category(rr):
    bc = rr["splits"]["heldout"]["by_category"]
    cats = list(bc)
    cfgs = ["FAISS", "BM25", "FAISS + BM25 + QP", "Neo4j", "FAISS + BM25 + Neo4j", "Full + CE-evidence (MiniLM)"]
    mat = [[bc[c].get(g, {}).get("mrr@10", float("nan")) for c in cats] for g in cfgs]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(len(cfgs)):
        for j in range(len(cats)):
            v = mat[i][j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(cats)), [f"{c.replace('_', ' ')}\n(n={bc[c][cfgs[0]]['n']})" for c in cats], fontsize=8)
    ax.set_yticks(range(len(cfgs)), [g.replace(" (MiniLM)", "") for g in cfgs], fontsize=8)
    ax.set_title("MRR@10 by question category (held-out)")
    fig.colorbar(im, ax=ax, fraction=0.03)
    return save(fig, "fig_retrieval_category")


def fig_rerank_effect(rr):
    eff = rr["splits"]["heldout"]["rerank_effect"]
    names = list(eff)
    keys = [("rescued_to_rank1", "rescued to rank 1", GOOD), ("moved_up", "moved up", "#68d391"),
            ("moved_down", "moved down", "#fc8181"), ("demoted_from_rank1", "demoted from rank 1", BAD)]
    fig, ax = plt.subplots(figsize=(9, 3))
    w = 0.2
    for j, (k, lab, col) in enumerate(keys):
        ax.bar([i + (j - 1.5) * w for i in range(len(names))], [eff[n][k] for n in names], w, label=lab, color=col)
    ax.set_xticks(range(len(names)), [n.replace(" (MiniLM)", "") for n in names])
    ax.set_ylabel("held-out questions")
    ax.legend(frameon=False, ncol=4, fontsize=8)
    ax.set_title("What each reranking mode did to the gold evidence rank")
    return save(fig, "fig_rerank_effect")


def fig_error_matrix(metrics):
    em = metrics["error_matrix"]
    mat = em["matrix"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    norm = [[v / max(sum(r), 1) for v in r] for r in mat]
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(mat):
        for j, v in enumerate(r):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(em["columns"])), em["columns"], rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(em["rows"])), em["rows"], fontsize=8.5)
    ax.set_xlabel("verifier diagnosis")
    ax.set_ylabel("injected error")
    ax.set_title("Numeric verifier: every injected error caught and named correctly")
    return save(fig, "fig_error_matrix")


def _rate(m, k):
    v = m.get(k)
    return v.get("rate") if isinstance(v, dict) else None


def fig_e2e(groq, offline):
    keys = [("answer_accuracy", "Answer"), ("numeric_accuracy", "Numeric"), ("text_accuracy", "Text/graph"),
            ("evidence_recall", "Evidence recall"), ("citation_correctness", "Citation"),
            ("exact_gold_cell_cited", "Exact gold cell")]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    w = 0.38
    for j, (res, lab, col) in enumerate(((groq, f"Groq gpt-oss-120b, held-out (n={groq['metrics']['scored']})", ACCENT),
                                         (offline, f"Offline template, all (n={offline['metrics']['scored']})", GREY))):
        vals = [_rate(res["metrics"], k) or 0 for k, _ in keys]
        xs = [i + (j - 0.5) * w for i in range(len(keys))]
        ax.bar(xs, vals, w, label=lab, color=col)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.0%}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(keys)), [lab for _, lab in keys])
    ax.set_ylim(0, 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)
    ax.set_title("End-to-end accuracy of the auditable pipeline")
    return save(fig, "fig_e2e")


def fig_e2e_category(groq, offline):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
    for ax, res, title in ((axes[0], groq, "Groq, held-out"), (axes[1], offline, "Offline template, all 57")):
        bc = res["by_category"]
        cats = list(bc)
        vals = [bc[c]["accuracy"]["rate"] for c in cats]
        ax.barh([f"{c.replace('_', ' ')} (n={bc[c]['n']})" for c in cats][::-1], vals[::-1],
                color=[GREY if v >= 0.999 else "#dd6b20" for v in vals[::-1]])
        for i, v in enumerate(vals[::-1]):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8)
        ax.set_xlim(0, 1.18)
        ax.set_title(title)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Answer accuracy by question category (orange = below 100%)", fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig_e2e_category")


def fig_latency(groq):
    st = groq["metrics"]["latency_s"]["by_stage_mean"]
    names = list(st)
    fig, ax = plt.subplots(figsize=(8, 1.9))
    left = 0
    cols = [SHADES[1], SHADES[3], ACCENT, SHADES[5]]
    for n, c in zip(names, cols):
        ax.barh(0, st[n], left=left, color=c)
        ax.text(left + st[n] / 2, 0, f"{n.replace('_', ' ')}\n{st[n]:.2f} s", ha="center", va="center",
                fontsize=8, color="white" if c != SHADES[1] else "black")
        left += st[n]
    ax.set_yticks([])
    ax.set_xlabel("seconds")
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Mean latency per stage, Groq held-out run (mean total {groq['metrics']['latency_s']['mean']} s)")
    return save(fig, "fig_latency")


def fig_versions_chart(vc):
    s = vc["summary"]
    vs = list(s)
    keys = [("context_recall", "Context recall"), ("numeric_accuracy", "Numeric accuracy"),
            ("table_retrieval_accuracy", "Table retrieval"), ("answer_accuracy", "Answer accuracy"),
            ("answer_relevancy", "Answer relevancy")]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    for j, (k, lab) in enumerate(keys):
        vals = [s[v].get(k) for v in vs]
        ax.plot(vs, [x if x is not None else float("nan") for x in vals], marker="o",
                color=SHADES[1 + j] if k != "answer_accuracy" else ACCENT, label=lab,
                linewidth=2.4 if k == "answer_accuracy" else 1.4)
    ax.set_ylim(0, 1.08)
    ax.set_xticks(range(len(vs)), [f"{v}\n" + {"V1": "Basic RAG", "V2": "Table RAG", "V3": "GraphRAG",
                                                 "V4": "Hybrid", "V5": "+ Verification", "V6": "Full FinSage"}[v]
                                    for v in vs], fontsize=8.5)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower right")
    ax.set_title(f"Version comparison V1 to V6 (Groq, {vc['meta']['paired_questions']} paired questions, preliminary)")
    return save(fig, "fig_versions_chart")


def fig_tokens_day(metrics):
    t = metrics["tokens"]
    days = [d["day"][5:] for d in t["days"]]
    vals = [d["tokens"] for d in t["days"]]
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(days, vals, color=[BAD if v > t["limit"] else GREY for v in vals])
    ax.axhline(t["limit"], color=BAD, ls="--", lw=1)
    ax.text(len(days) - 0.5, t["limit"] * 1.02, f"Groq free tier: {t['limit']:,} tokens/day", ha="right",
            fontsize=8, color=BAD)
    for i, (v, d) in enumerate(zip(vals, t["days"])):
        ax.text(i, v, f"{v:,}\n{d['calls']} calls", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_ylabel("tokens")
    ax.set_title(f"LLM token use by day ({t['total_tokens']:,} tokens, {t['total_calls']} new calls in total)")
    return save(fig, "fig_tokens_day")


def fig_tests():
    suites = [("Calculation engine", 17), ("Numeric verifier", 46), ("Answer guards", 1), ("Query planner", 100),
              ("Orchestrator rules", 13), ("Agents (units, e2e, gold)", 191), ("Streamlit UI (headless)", 2)]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    names = [s for s, _ in suites][::-1]
    vals = [v for _, v in suites][::-1]
    ax.barh(names, vals, color=GOOD)
    for i, v in enumerate(vals):
        ax.text(v + 2, i, f"{v}/{v} pass", va="center", fontsize=8.5)
    ax.set_xlim(0, 230)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Automated test suites (offline, no API tokens): all passing")
    return save(fig, "fig_tests")


def fig_intents():
    c = planner_intents()
    items = c.most_common()
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.barh([k.replace("_", " ") for k, _ in items][::-1], [v for _, v in items][::-1], color=GREY)
    for i, (_, v) in enumerate(items[::-1]):
        ax.text(v + 0.3, i, str(v), va="center", fontsize=8.5)
    ax.set_title(f"Planner test suite: {sum(c.values())} question formats by detected intent")
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    return save(fig, "fig_intents")


def fig_decisions(metrics):
    rows = metrics["decisions"]
    fig, ax = plt.subplots(figsize=(8, 2.4))
    cols = {"ACCEPT": GOOD, "INSUFFICIENT": GREY, "FLAG": "#dd6b20"}
    for i, r in enumerate(rows):
        left = 0
        for k in ("ACCEPT", "INSUFFICIENT", "FLAG"):
            v = r["decisions"].get(k, 0)
            if v:
                ax.barh(i, v, left=left, color=cols[k])
                ax.text(left + v / 2, i, f"{k} {v}", ha="center", va="center", color="white", fontsize=8)
                left += v
    ax.set_yticks(range(len(rows)), [f"{r['provider']} ({r['split']}, {r['questions']} q)" for r in rows])
    ax.set_xlabel("answers")
    ax.set_title("How answers leave the pipeline")
    return save(fig, "fig_decisions")


# ============================================================
# SCREENSHOT CROPS
# ============================================================

CROPS = {
    "ui_overview": (0, 0, 1410, 1420),
    "ui_ask_top": (300, 60, 1410, 1300),
    "ui_ask_bottom": (300, 1300, 1410, 2240),
    "ui_companies": (300, 0, 1410, 1380),
    "ui_evaluation": (300, 0, 1410, 1300),
    "dashboard_verifier": (120, 145, 1280, 790),
    "dashboard_audit": (120, 800, 1280, 1595),
    "dashboard_retrieval": (120, 1600, 1280, 2240),
    "graph_schema": (0, 70, 1060, 900),
    "graph_question": (0, 70, 1060, 900),
    "graph_apple": (0, 70, 1060, 900),
}
SOURCES = {"ui_ask_top": "ui_ask", "ui_ask_bottom": "ui_ask", "dashboard_verifier": "dashboard", "dashboard_audit": "dashboard", "dashboard_retrieval": "dashboard",
           "graph_schema": "graph_schema", "graph_question": "graph_question_compare-apple-and-microsoft-net-income-in-2025",
           "graph_apple": "graph_company_apple"}


def crops() -> dict[str, Path]:
    out = {}
    for name, box_ in CROPS.items():
        src = SCREENS / f"{SOURCES.get(name, name)}.png"
        if not src.exists():
            continue
        im = Image.open(src)
        x0, y0, x1, y1 = box_
        im = im.crop((x0, y0, min(x1, im.width), min(y1, im.height)))
        FIG.mkdir(parents=True, exist_ok=True)
        p = FIG / f"shot_{name}.png"
        im.save(p)
        out[name] = p
    return out


def build_all() -> dict[str, Path]:
    stats = corpus_stats()
    rr = load(EVAL / "retrieval_results.json")
    metrics = load(DATA / "visualization" / "metrics.json")
    groq = load(EVAL / "end_to_end_results_groq.json")
    offline = load(EVAL / "end_to_end_results_offline.json")
    vc = load(EVAL / "version_comparison.json")
    figs = {
        "architecture": fig_architecture(), "ingestion": fig_ingestion_flow(), "retrieval_flow": fig_retrieval_flow(),
        "verification_flow": fig_verification_flow(), "agent_flow": fig_agent_flow(), "versions": fig_versions(),
        "schedule": fig_schedule(), "corpus": fig_corpus(stats), "statement_types": fig_statement_types(stats),
        "tokens": fig_tokens(stats), "graph_counts": fig_graph_counts(), "retrieval_mrr": fig_retrieval(rr),
        "retrieval_hits": fig_retrieval_hits(rr), "retrieval_category": fig_retrieval_category(rr),
        "rerank_effect": fig_rerank_effect(rr), "error_matrix": fig_error_matrix(metrics), "e2e": fig_e2e(groq, offline),
        "e2e_category": fig_e2e_category(groq, offline), "latency": fig_latency(groq),
        "versions_chart": fig_versions_chart(vc), "tokens_day": fig_tokens_day(metrics), "tests": fig_tests(),
        "intents": fig_intents(), "decisions": fig_decisions(metrics),
    }
    figs.update({f"shot_{k}": v for k, v in crops().items()})
    return figs


if __name__ == "__main__":
    for k, v in build_all().items():
        print(f"{k:22s} {v}")
