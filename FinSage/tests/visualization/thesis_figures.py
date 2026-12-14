"""
FinSage - Thesis figures (print-ready)

Static figures for the thesis / paper, drawn with matplotlib from the project's
own outputs. Every figure is written as vector PDF (for LaTeX / Word) and as a
300-dpi PNG, sized for a single text column (16 cm wide):

    data/visualization/thesis/
        fig1_retrieval_ablation.(pdf|png)     MRR@10 + 95% CI per retrieval configuration (held-out)
        fig2_verifier_confusion.(pdf|png)     injected error x verifier diagnosis
        fig3_version_progression.(pdf|png)    V1 Basic RAG -> V6 Full FinSage (paired questions)
        fig4_accuracy_by_category.(pdf|png)   held-out accuracy, LLM vs template, Wilson 95% CIs
        fig5_latency_by_stage.(pdf|png)       mean seconds per pipeline stage
        fig6_audit_trail.(pdf|png)            worked example: filing facts -> Decimal engine -> verification
        figures.tex                           \\begin{figure} blocks with captions (n, source)
        results_table.tex                     end-to-end held-out metrics with 95% CIs

Sources: data/visualization/metrics.json (collect_metrics.py), data/evaluation/
retrieval_results.json, version_comparison.json, end_to_end_results_<provider>.json.

Run from the FinSage root:

    python src/visualization/collect_metrics.py     # refresh metrics.json first (Neo4j running)
    python src/visualization/thesis_figures.py
    python src/visualization/thesis_figures.py --font serif     # match a serif thesis body font
"""

from __future__ import annotations

import argparse
import json
import math
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "data" / "evaluation"
METRICS = ROOT / "data" / "visualization" / "metrics.json"
OUT_DIR = ROOT / "data" / "visualization" / "thesis"

TEXT_WIDTH = 6.3                      # inches (16 cm): one A4 text column

# validated light-mode palette (same as the dashboard)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL = "#e1e0d9", "#c3c2b7", "#c3c2b7"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GOOD, CRITICAL, GOOD_TEXT = "#0ca30c", "#d03b3b", "#006300"
SEQ = ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95"]


def style(font: str) -> None:
    plt.rcParams.update({
        "font.family": "serif" if font == "serif" else "sans-serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType: editable text in the PDF
    })


def save(fig, name: str) -> str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", facecolor="white")
    plt.close(fig)
    return name


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ============================================================
# FIGURES
# ============================================================

READABLE = {"Full + CE (MiniLM)": "Full + plain CE", "Full + CE-fusion (MiniLM)": "Full + CE (fusion)",
            "Full + CE-evidence (MiniLM)": "Full + evidence-aware CE", "FAISS + BM25 + QP": "FAISS + BM25 + query proc.",
            "FAISS + BM25 + Neo4j": "FAISS + BM25 + Neo4j (RRF)", "FAISS": "FAISS (dense only)", "BM25": "BM25 (keyword)",
            "Neo4j": "Neo4j graph only"}


def fig_retrieval(metrics: dict, split: str = "heldout") -> dict:
    R = metrics["retrieval"]
    block = R["splits"][split]
    configs = block["configs"]
    names = [READABLE.get(c["name"], c["name"]) for c in configs]
    mrr = [c["mrr@10"] for c in configs]
    lo = [c["mrr@10"] - c["mrr@10_ci95"][0] for c in configs]
    hi = [c["mrr@10_ci95"][1] - c["mrr@10"] for c in configs]
    colors = [S1 if c["name"] == R["selected"] else NEUTRAL for c in configs]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.4))
    y = range(len(configs))
    ax.barh(y, mrr, color=colors, height=0.62, edgecolor="white", linewidth=1)
    ax.errorbar(mrr, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2.5)
    for i, (m, c) in enumerate(zip(mrr, configs)):
        x = c["mrr@10_ci95"][1] + 0.015
        ax.text(min(x, 1.02), i, f"{m:.3f}", va="center", fontsize=8,
                color=INK if c["name"] == R["selected"] else INK2,
                fontweight="bold" if c["name"] == R["selected"] else "normal")
    ax.set_yticks(list(y), names)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("MRR@10 (95% bootstrap CI)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title(f"Retrieval ablation, held-out questions (n = {block['n']})")
    save(fig, "fig1_retrieval_ablation")

    by = {c["name"]: c for c in configs}
    best = by[R["selected"]]
    return {"n": block["n"], "faiss": by["FAISS"]["mrr@10"], "bm25": by["BM25"]["mrr@10"],
            "best": best["mrr@10"], "best_name": READABLE.get(R["selected"], R["selected"])}


def fig_confusion(metrics: dict) -> dict:
    E = metrics["error_matrix"]
    rows = [f"{r} (n={d['answers']})" for r, d in zip(E["rows"], E["detection"])]
    share = [[v / max(1, sum(r)) for v in r] for r in E["matrix"]]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.9))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, r in enumerate(E["matrix"]):
        for j, v in enumerate(r):
            if v:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8,
                        color="white" if share[i][j] > 0.55 else INK)
    ax.set_xticks(range(len(E["columns"])), E["columns"], rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks([x - 0.5 for x in range(1, len(E["columns"]))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    clean = sum(1 for d in E["detection"] if d["clean"])
    ax.axhline(clean - 0.5, color=INK2, linewidth=0.9)
    ax.set_xlabel("Numeric Verifier diagnosis")
    ax.set_ylabel("Injected error")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("share of row", color=INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelcolor=INK2)
    ax.set_title("Verifier diagnosis of injected numeric errors (counts = answers)")
    save(fig, "fig2_verifier_confusion")

    errors = [d for d in E["detection"] if not d["clean"]]
    return {"caught": sum(round(d["rate"] * d["answers"]) for d in errors),
            "errors": sum(d["answers"] for d in errors),
            "clean": sum(d["answers"] for d in E["detection"] if d["clean"]),
            "false_alarms": sum(d["answers"] - round(d["rate"] * d["answers"]) for d in E["detection"] if d["clean"]),
            "controlled": E["controlled_answers"], "self_test": E["self_test_answers"]}


VERSION_NAMES = {"V1": "V1 Basic RAG", "V2": "V2 Table RAG", "V3": "V3 GraphRAG", "V4": "V4 Hybrid",
                 "V5": "V5 + Verification", "V6": "V6 Full FinSage"}


def fig_versions() -> dict | None:
    data = load(EVAL_DIR / "version_comparison.json")
    if not data:
        return None
    S = data["summary"]
    versions = [v for v in data["meta"]["versions"] if v in S]
    panels = [("answer_accuracy", "Answer accuracy"), ("context_recall", "Context recall"),
              ("numeric_accuracy", "Numeric accuracy"), ("answer_relevancy", "Answer relevancy")]

    fig, axes = plt.subplots(1, len(panels), figsize=(TEXT_WIDTH, 2.6), sharey=True)
    x = list(range(len(versions)))
    for ax, (key, title) in zip(axes, panels):
        vals = [S[v][key] if S[v][key] is not None else float("nan") for v in versions]
        if key == "answer_accuracy":
            ci = [S[v].get("answer_accuracy_ci95") or [vals[i], vals[i]] for i, v in enumerate(versions)]
            ax.fill_between(x, [c[0] for c in ci], [c[1] for c in ci], color=S1, alpha=0.12, linewidth=0)
        ax.plot(x, vals, color=S1, linewidth=2, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=1)
        ax.annotate(f"{vals[-1]:.2f}", (x[-1], vals[-1]), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color=INK)
        ax.annotate(f"{vals[0]:.2f}", (x[0], vals[0]), xytext=(0, -12), textcoords="offset points",
                    ha="center", fontsize=8, color=INK2)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(x, [v for v in versions])
        ax.set_ylim(0, 1.08)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("score (0-1)")
    n = data["meta"]["paired_questions"]
    fig.suptitle(f"From basic RAG to full FinSage (questions answered by every version, n = {n})",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig3_version_progression")
    return {"n": n, "versions": {v: S[v] for v in versions}, "model": data["meta"]["model"]}


CATEGORY_NAMES = {"single_numeric": "Single figure", "table_specific": "Table-specific", "cross_company": "Cross-company",
                  "year_comparison": "Year-over-year", "qualitative": "Qualitative", "graph_entity": "Graph entity",
                  "calculation": "Calculation", "unsupported": "Unsupported"}


def _by_category(questions: list[dict], ids: set[str]) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = {}
    for q in questions:
        if q["id"] in ids and q.get("decision"):
            k = out.setdefault(q["category"], [0, 0])
            k[0] += bool(q["answer_correct"])
            k[1] += 1
    return {c: (k, n) for c, (k, n) in out.items()}


def fig_categories() -> dict | None:
    llm = load(EVAL_DIR / "end_to_end_results_groq.json")
    template = load(EVAL_DIR / "end_to_end_results_offline.json")
    if not llm:
        return None
    ids = {q["id"] for q in llm["questions"] if q.get("decision")}
    series = [(f"LLM ({llm['meta']['model']})", _by_category(llm["questions"], ids), S1)]
    if template:
        series.append(("Template, no LLM", _by_category(template["questions"], ids), S2))
    cats = sorted(series[0][1], key=lambda c: -series[0][1][c][1])

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.0))
    h = 0.36
    for s, (label, data, color) in enumerate(series):
        ys = [i + (s - (len(series) - 1) / 2) * (h + 0.04) for i in range(len(cats))]
        rates = [data.get(c, (0, 0))[0] / max(1, data.get(c, (0, 1))[1]) for c in cats]
        cis = [wilson(*data.get(c, (0, 0))) for c in cats]
        ax.barh(ys, rates, height=h, color=color, label=label, edgecolor="white", linewidth=1)
        ax.errorbar(rates, ys, xerr=[[r - c[0] for r, c in zip(rates, cis)], [c[1] - r for r, c in zip(rates, cis)]],
                    fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
        for y, c in zip(ys, cats):
            k, n = data.get(c, (0, 0))
            ax.text(1.03, y, f"{k}/{n}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(cats)), [f"{CATEGORY_NAMES.get(c, c)} (n={series[0][1][c][1]})" for c in cats])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("answer accuracy (Wilson 95% CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(series))
    ax.set_title(f"Held-out accuracy by question category (n = {len(ids)})", pad=22)
    save(fig, "fig4_accuracy_by_category")

    totals = {label: (sum(k for k, _ in d.values()), sum(n for _, n in d.values())) for label, d, _ in series}
    return {"n": len(ids), "totals": totals, "metrics": llm["metrics"], "model": llm["meta"]["model"],
            "provider": llm["meta"]["provider"]}


STAGES = [("retrieval_rerank", "Retrieval + rerank", S1), ("reasoning_evidence", "Reasoning + evidence", S2),
          ("generation", "LLM generation", S3), ("verification", "Verification", S4)]


def fig_latency() -> dict | None:
    runs = [(p, load(EVAL_DIR / f"end_to_end_results_{p}.json")) for p in ("groq", "offline")]
    runs = [(p, d) for p, d in runs if d]
    if not runs:
        return None
    labels = [f"{d['meta']['provider']} ({d['meta']['split']}, n={d['metrics']['scored']})" for _, d in runs]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 1.9))
    left = [0.0] * len(runs)
    for key, name, color in STAGES:
        vals = [d["metrics"]["latency_s"]["by_stage_mean"].get(key, 0) for _, d in runs]
        ax.barh(range(len(runs)), vals, left=left, color=color, label=name, height=0.55, edgecolor="white", linewidth=1.5)
        for i, (v, l0) in enumerate(zip(vals, left)):
            if v >= 0.6:
                ax.text(l0 + v / 2, i, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color=INK if color == S4 else "white")
        left = [a + b for a, b in zip(left, vals)]
    for i, total in enumerate(left):
        ax.text(total + 0.1, i, f"{total:.1f} s", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(runs)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.15)
    ax.set_xlabel("mean seconds per question (CPU laptop)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    ax.set_title("Latency by pipeline stage", pad=20)
    save(fig, "fig5_latency_by_stage")
    return {"runs": {p: d["metrics"]["latency_s"] for p, d in runs}}


LINE = 0.052          # line height in axes units (figure 6 is 3.8 in tall)


def _wrap(lines: list[str], chars: int) -> list[str]:
    return [part for line in lines for part in (textwrap.wrap(line, chars, subsequent_indent="  ") or [""])]


def _height(lines: list[str], chars: int) -> float:
    """Box height that fits the title and the wrapped body lines."""
    return 0.03 + 1.5 * LINE + len(_wrap(lines, chars)) * LINE + 0.02


def _box(ax, x, y, w, h, title, lines, edge, chars):
    """Rounded box with a coloured edge strip; body lines are wrapped to `chars` characters."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                facecolor="white", edgecolor=AXIS, linewidth=0.8))
    ax.add_patch(FancyBboxPatch((x, y), 0.007, h, boxstyle="square,pad=0", facecolor=edge, edgecolor="none"))
    ax.text(x + 0.02, y + h - 0.03, title, fontsize=8, fontweight="bold", va="top", color=INK)
    for i, line in enumerate(_wrap(lines, chars)):
        ax.text(x + 0.02, y + h - 0.03 - 1.5 * LINE - i * LINE, line, fontsize=6.8, va="top", color=INK2)


def _camel(name: str) -> str:
    """us-gaap:RevenueFromContractWithCustomer... -> 'Revenue From Contract With Customer ...' (wraps)."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name.split(":")[-1])


def fig_audit(metrics: dict, trail_id: str = "E01") -> dict | None:
    audit = metrics.get("audit")
    if not audit:
        return None
    trail = next((t for t in audit["trails"] if t["id"] == trail_id), audit["trails"][0])
    calc = trail["calculations"][0]
    facts = calc["inputs"]

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 3.8))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.0)
    ax.axis("off")
    x_fact, w_fact = 0.0, 0.33
    x_calc, w_calc = 0.39, 0.29
    x_ver, w_ver = 0.74, 0.26
    for x, t in ((x_fact, "1  Filing facts"), (x_calc, "2  Decimal calculation engine"),
                 (x_ver, "3  Answer verification")):
        ax.text(x, 0.99, t, fontsize=7.5, color=MUTED, va="top")

    h_fact = 0.46
    ys = [0.48, 0.0] if len(facts) > 1 else [0.25]
    scale_word = {10 ** 3: "thousands", 10 ** 6: "millions", 10 ** 9: "billions"}
    for f, y in zip(facts, ys):
        _box(ax, x_fact, y, w_fact, h_fact, f"{f['company'].title()} {f['label']} FY{f['period']}",
             [f"value: {f['printed']}", f"scale: x10^{len(str(f['scale'])) - 1} ({scale_word.get(f['scale'], 'units')})",
              f"filing: {f['filing']}, cell {f['cell']}", f"chunk: {f['chunk']}",
              f"XBRL: {_camel(f['concept'])}" if f["concept"] else "XBRL: - (table-label metric)"], S1, 36)

    mid = 0.47                                   # vertical centre of steps 2 and 3
    lhs, _, rhs = calc["formula"].partition("=")
    checks = f"{sum(c['passed'] for c in calc['checks'])}/{len(calc['checks'])}"
    calc_lines = [f"result: {calc['display']}", lhs.strip(), f"= {rhs.strip()}",
                  "Python Decimal arithmetic, no LLM arithmetic", f"{checks} input checks passed"]
    h = _height(calc_lines, 29)
    _box(ax, x_calc, mid - h / 2, w_calc, h, calc["operation"].replace("_", " "), calc_lines, S2, 29)

    ok = trail["status"] == "VERIFIED"
    c = trail["counts"]
    ver_lines = [f"{c['VERIFIED']} verified, {c['MISMATCH']} mismatch, {c['UNVERIFIED']} unverified figures",
                 "every figure in the written answer is re-checked against the filing facts"]
    h = _height(ver_lines, 27)
    _box(ax, x_ver, mid - h / 2, w_ver, h, trail["status"], ver_lines, GOOD if ok else CRITICAL, 27)

    arrow = dict(arrowstyle="-|>", mutation_scale=9, color=INK2, linewidth=1, shrinkA=0, shrinkB=0)
    for y in ys:
        ax.add_patch(FancyArrowPatch((x_fact + w_fact + 0.008, y + h_fact / 2), (x_calc - 0.006, mid), **arrow))
    ax.add_patch(FancyArrowPatch((x_calc + w_calc + 0.008, mid), (x_ver - 0.006, mid), **arrow))
    ax.set_title(f"Calculation audit trail ({trail['id']}): \u201c{trail['question']}\u201d", fontsize=9, pad=10)
    save(fig, "fig6_audit_trail")
    return {"id": trail["id"], "question": trail["question"], "traced": audit["traced_inputs"], "inputs": audit["inputs"],
            "verified": audit["verified_answers"], "trails": len(audit["trails"])}


# ============================================================
# LaTeX
# ============================================================

def latex(info: dict) -> None:
    def fig(name, caption, label):
        return ("\\begin{figure}[t]\n  \\centering\n"
                f"  \\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}\n"
                f"  \\caption{{{caption}}}\n  \\label{{fig:{label}}}\n\\end{{figure}}\n")

    blocks = []
    r = info["retrieval"]
    blocks.append(fig("fig1_retrieval_ablation",
        f"Retrieval ablation on the held-out questions (n = {r['n']}, never used for tuning). Bars show MRR@10 with "
        f"95\\% bootstrap confidence intervals. Dense retrieval alone reaches {r['faiss']:.3f} and BM25 {r['bm25']:.3f}; "
        f"the selected configuration ({r['best_name']}) reaches {r['best']:.3f}. Source: retrieval\\_results.json.",
        "retrieval-ablation"))
    v = info["verifier"]
    blocks.append(fig("fig2_verifier_confusion",
        f"Numeric Verifier diagnosis of injected errors. Rows are the error injected into an otherwise correct answer, "
        f"columns the verifier's diagnosis; the first two rows are correct answers that must be accepted. "
        f"{v['caught']} of {v['errors']} erroneous answers were caught, each under the matching diagnosis, with "
        f"{v['false_alarms']} false alarms on {v['clean']} correct answers. {v['controlled']} controlled template "
        f"answers plus {v['self_test']} verifier self-test cases (sign, company and metric errors; n = 1 each, so these "
        f"rows show coverage, not a rate).", "verifier-confusion"))
    if info.get("versions"):
        vv = info["versions"]
        blocks.append(fig("fig3_version_progression",
            f"System versions from basic RAG (V1) to full FinSage (V6) on the {vv['n']} questions answered by every "
            f"version with the same LLM ({vv['model'].replace('_', chr(92) + '_')}) and the same metrics. The shaded band on answer accuracy "
            f"is the 95\\% Wilson interval; with n = {vv['n']} differences between adjacent versions are indicative only. "
            f"Context recall and answer relevancy are deterministic RAGAS-style proxies. Source: version\\_comparison.json.",
            "version-progression"))
    if info.get("categories"):
        c = info["categories"]
        totals = "; ".join(f"{k}: {a}/{b}" for k, (a, b) in c["totals"].items())
        blocks.append(fig("fig4_accuracy_by_category",
            f"End-to-end answer accuracy on the held-out questions (n = {c['n']}) by category, for the LLM pipeline and "
            f"for the deterministic template answer generated from the same verified evidence. Whiskers are Wilson 95\\% "
            f"intervals; labels give correct/total ({totals.replace('_', chr(92) + '_')}).", "accuracy-by-category"))
    if info.get("latency"):
        blocks.append(fig("fig5_latency_by_stage",
            "Mean latency per question by pipeline stage on a 4-core CPU laptop. Generation time for the LLM run "
            "includes network latency to the hosted model; replayed answers are timed as originally generated.",
            "latency"))
    if info.get("audit"):
        a = info["audit"]
        blocks.append(fig("fig6_audit_trail",
            f"Deterministic calculation audit trail for question {a['id']}. Each input is a reported filing fact with its "
            f"XBRL concept, scale, table cell and chunk; the derived value is computed with Python \\texttt{{Decimal}} "
            f"arithmetic; the written answer is then verified figure by figure. Across all {a['trails']} calculation "
            f"questions, {a['traced']}/{a['inputs']} inputs are traceable to a filing cell and chunk and "
            f"{a['verified']}/{a['trails']} answers are VERIFIED.", "audit-trail"))
    (OUT_DIR / "figures.tex").write_text(
        "% FinSage thesis figures - generated by src/visualization/thesis_figures.py\n"
        "% Copy the PDFs to your thesis' figures/ folder; requires \\usepackage{graphicx}\n\n" + "\n".join(blocks),
        encoding="utf-8")

    if info.get("categories"):
        m, c = info["categories"]["metrics"], info["categories"]

        def row(label, block):
            if not block or not block.get("n"):
                return None
            lo, hi = block["ci95"]
            return f"{label} & {block['k']}/{block['n']} & {100 * block['rate']:.1f}\\% & {100 * lo:.0f}--{100 * hi:.0f}\\% \\\\"

        rows = [row("Answer accuracy", m["answer_accuracy"]), row("Numeric accuracy", m["numeric_accuracy"]),
                row("Text / graph accuracy", m["text_accuracy"]), row("Evidence recall", m["evidence_recall"]),
                row("Citation validity", m["citation_validity"]), row("Citation correctness", m["citation_correctness"]),
                row("Exact gold cell cited", m["exact_gold_cell_cited"]), row("Hallucinated answers", m["hallucinated_answers"])]
        table = (
            "% generated by src/visualization/thesis_figures.py - requires \\usepackage{booktabs}\n"
            "\\begin{table}[t]\n  \\centering\n  \\small\n  \\begin{tabular}{lrrr}\n    \\toprule\n"
            "    Metric & $k/n$ & Rate & 95\\% CI \\\\\n    \\midrule\n"
            + "\n".join("    " + r for r in rows if r) +
            f"\n    \\midrule\n    Verifier false alarms (answers) & \\multicolumn{{3}}{{r}}{{{m['verifier_false_alarm_answers']}}} \\\\"
            f"\n    Accepted but wrong (answers) & \\multicolumn{{3}}{{r}}{{{m['accepted_but_wrong']}}} \\\\"
            f"\n    Mean latency & \\multicolumn{{3}}{{r}}{{{m['latency_s']['mean']:.1f} s}} \\\\"
            "\n    \\bottomrule\n  \\end{tabular}\n"
            f"  \\caption{{End-to-end results on the held-out questions (n = {c['n']}), "
            f"{c['provider']} / \\texttt{{{c['model'].replace('_', chr(92) + '_')}}}. "
            "Intervals are Wilson 95\\% confidence intervals.}\n"
            "  \\label{tab:e2e-heldout}\n\\end{table}\n")
        (OUT_DIR / "results_table.tex").write_text(table, encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Build print-ready thesis figures")
    parser.add_argument("--font", choices=["sans", "serif"], default="sans", help="match the thesis body font")
    parser.add_argument("--example", default="E01", help="calculation question for the audit-trail figure")
    args = parser.parse_args()

    metrics = load(METRICS)
    if not metrics:
        raise SystemExit(f"{METRICS} not found - run src/visualization/collect_metrics.py first")
    style(args.font)

    info = {
        "retrieval": fig_retrieval(metrics),
        "verifier": fig_confusion(metrics),
        "versions": fig_versions(),
        "categories": fig_categories(),
        "latency": fig_latency(),
        "audit": fig_audit(metrics, args.example),
    }
    latex(info)
    made = sorted(p.name for p in OUT_DIR.glob("*") if p.suffix in (".pdf", ".tex"))
    print(f"Saved to {OUT_DIR.relative_to(ROOT)}: " + ", ".join(made))


if __name__ == "__main__":
    main()
