"""
FinSage - Metrics dashboard builder

Turns data/visualization/metrics.json (from collect_metrics.py) into one
self-contained HTML page that opens offline in any browser:

    data/visualization/metrics_dashboard.html

Panels
    1. Financial discrepancy & scale-error matrix   (heatmap + detection rates)
    2. Deterministic calculation audit trail         (fact -> Decimal engine -> verification DAG)
    3. Retrieval ablation & RRF fusion gain          (grouped bars with 95% CIs)
    4. Decision guardrails & token budget            (decision stack, tokens/day, gauge, health)

Every chart has a table view; light and dark themes follow the OS setting
(toggle in the page). The charts are drawn by plotly.js, embedded inline.

Run from the FinSage root:

    python src/visualization/collect_metrics.py      # refresh the numbers (Neo4j running)
    python src/visualization/build_dashboard.py      # build the page
    python src/visualization/build_dashboard.py --open
"""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

import plotly.offline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METRICS = ROOT / "data" / "visualization" / "metrics.json"
OUT_FILE = ROOT / "data" / "visualization" / "metrics_dashboard.html"
TEMPLATE = HERE / "dashboard_template.html"


def build(metrics_path: Path = METRICS, out_path: Path = OUT_FILE) -> Path:
    if not metrics_path.exists():
        raise SystemExit(f"{metrics_path} not found - run src/visualization/collect_metrics.py first")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    # "</" inside the embedded JSON would end the <script> block early
    data = json.dumps(metrics, default=str).replace("</", "<\\/")

    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("/*PLOTLY_JS*/", plotly.offline.get_plotlyjs()).replace("/*METRICS_JSON*/", data)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the FinSage metrics dashboard")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()

    path = build()
    print(f"Saved {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
    if args.open:
        webbrowser.open(path.as_uri())


if __name__ == "__main__":
    main()
