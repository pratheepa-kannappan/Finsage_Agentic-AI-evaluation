"""
FinSage - Auditable financial QA (Streamlit UI, POC Phase 8)

Pages
    Overview      introduction, live corpus stats, headline results, how it works,
                  income-statement waterfall and FY2024 vs FY2025 comparison
    Ask FinSage   the auditable answer: ANSWER, chart, CALCULATION, EVIDENCE,
                  SOURCES, VERIFICATION, plan and trace
    Companies     KPI tiles, income waterfall, margins and growth per company
    Evaluation    retrieval ablation, verifier test, end-to-end and V1-V6 comparison

Every figure shown comes from verified graph facts (filing table cells);
bridging steps are calculated by the calculation engine. Hover any bar to see
its filing cell.

Run from the FinSage root (Neo4j running):
    streamlit run src/ui/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import charts  # noqa: E402
from finsage_service import FinSageService, load_evaluation  # noqa: E402
from theme import (COMPANY_COLOR, COMPANY_NAME, CSS, badge, esc, hero, kpi, md_safe, pipeline,  # noqa: E402
                   section)

PROVIDERS = ["groq", "offline", "ollama", "claude"]
EXAMPLES = {
    "Growth vs peer": "Compare Apple's and Microsoft's revenue growth between fiscal 2024 and 2025 and explain which company grew faster",
    "Margin": "What was Amazon's operating margin in 2025?",
    "Ranking": "Which company had the highest net income in 2025?",
    "Peers (graph)": "How does Apple's net income compare with its peers in fiscal 2025?",
    "Acquisitions": "Which companies did Microsoft acquire?",
    "Risks": "What cybersecurity risks does Microsoft describe?",
    "Out of corpus": "What was Tesla's revenue in 2025?",
}
PLOT_CONFIG = {"displayModeBar": False}

st.set_page_config(page_title="FinSage", page_icon="📊", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading FinSage (retrieval models, Neo4j graph, agents)...")
def load_service(mode: str, provider: str) -> FinSageService:
    return FinSageService(mode=mode, provider=provider)


@st.cache_data(show_spinner=False)
def evaluation_data() -> dict:
    return load_evaluation()


def default_provider() -> str:
    wanted = os.environ.get("FINSAGE_UI_PROVIDER") or os.environ.get("FINSAGE_LLM_PROVIDER") or "offline"
    return wanted if wanted in PROVIDERS else "offline"


def show(fig) -> None:
    st.plotly_chart(fig, config=PLOT_CONFIG, width="stretch")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 📊 FinSage")
    st.caption("Auditable GraphRAG over SEC 10-K filings")
    mode_label = st.radio("Engine", ["Full FinSage (agents)", "Auditable pipeline"], key="mode")
    mode = "agents" if mode_label.startswith("Full") else "pipeline"
    provider = st.selectbox("LLM provider", PROVIDERS, index=PROVIDERS.index(default_provider()), key="provider",
                            help="offline = template writer (no API calls). groq uses your daily free quota.")
    st.divider()
    st.markdown("**History**")
    history = st.session_state.get("history", [])
    if not history:
        st.caption("No questions yet.")
    for past in reversed(history[-8:]):
        st.caption(f"{past['status']} · {past['question'][:58]}")

try:
    service = load_service(mode, provider)
except Exception as error:                                     # Neo4j down, missing index, ...
    st.error(f"FinSage could not start: {error}")
    st.code('& "$env:USERPROFILE\\tools\\neo4j-community-5.26.12\\bin\\neo4j.bat" console', language="powershell")
    st.stop()

snapshot = service.financial_snapshot()
stats = service.corpus_stats()
evaluation = evaluation_data()
companies = [c for c in snapshot if snapshot[c]]
years = sorted({y for c in companies for y in snapshot[c] if isinstance(y, int)})
latest = years[-1] if years else None

tab_overview, tab_ask, tab_companies, tab_eval = st.tabs(["🏠  Overview", "💬  Ask FinSage", "🏢  Companies",
                                                          "📈  Evaluation"])

# ================================================================== OVERVIEW
with tab_overview:
    st.markdown(hero(
        "FinSage Financial AI",
        "Ask questions about the 10-K annual reports of Apple, Microsoft and Amazon. FinSage retrieves evidence with "
        "a hybrid vector + keyword + knowledge-graph search, computes every figure with a deterministic calculation "
        "engine, and verifies each number against the filing table cell it came from before the answer is shown.",
        [f"{len(companies)} companies", "FY" + "–FY".join(str(y) for y in (years[0], years[-1])) if years else "",
         f"{stats['filings']} filings", f"{stats['facts']:,} numeric facts", f"{stats['tables']:,} tables",
         f"{stats['chunks']:,} chunks" if stats.get("chunks") else "",
         f"{stats['nodes']:,} graph nodes" if stats.get("nodes") else "", "5 agents · 2 verification gates"]),
        unsafe_allow_html=True)

    retrieval = (evaluation.get("retrieval") or {}).get("splits", {}).get("heldout", {}).get("overall", {})
    verifier = evaluation.get("verifier") or {}
    graph_fact = (evaluation.get("retrieval") or {}).get("splits", {}).get("heldout", {}).get("graph_numeric_fact", {})
    e2e = (evaluation.get("e2e_offline") or {}).get("metrics", {})
    cols = st.columns(4)
    best = retrieval.get("Full + CE-evidence (MiniLM)", {}).get("mrr@10")
    dense = retrieval.get("FAISS", {}).get("mrr@10")
    cols[0].markdown(kpi("Retrieval MRR@10 (held-out)", f"{best:.3f}" if best else "n/a",
                         f"dense-only baseline {dense:.3f}" if dense else "", accent="#2a78d6"), unsafe_allow_html=True)
    cols[1].markdown(kpi("Graph numeric facts", f"{100 * graph_fact['accuracy']:.0f}%" if graph_fact else "n/a",
                         f"{graph_fact.get('correct')}/{graph_fact.get('numeric_questions')} held-out numeric questions"
                         if graph_fact else "", accent="#1baf7a"), unsafe_allow_html=True)
    cols[2].markdown(kpi("Verifier error detection", f"{100 * verifier['detection_rate']:.0f}%" if verifier else "n/a",
                         f"false alarms {100 * verifier['false_alarm_rate']:.0f}% (controlled test)" if verifier else "",
                         accent="#6250d6"), unsafe_allow_html=True)
    acc = e2e.get("answer_accuracy", {})
    cols[3].markdown(kpi("End-to-end accuracy", f"{100 * acc['rate']:.0f}%" if acc.get("rate") is not None else "n/a",
                         f"{acc.get('k')}/{acc.get('n')} questions · {e2e.get('hallucinated_answers', {}).get('k', 0)} "
                         "hallucinated (no-LLM run)" if acc else "", accent="#eb6834"), unsafe_allow_html=True)

    st.write("")
    with st.container(border=True):
        st.markdown(section("HOW FINSAGE ANSWERS"), unsafe_allow_html=True)
        st.markdown(pipeline([("Query Planner", "intent, data scope, task graph"),
                              ("Retrieval Agent", "FAISS + BM25 + Neo4j, reranked"),
                              ("Financial Agent", "Decimal calculation engine"),
                              ("Comparison Agent", "rankings, gaps, growth"),
                              ("Verification Agent", "cells, recomputation, sources"),
                              ("Answer Agent", "LLM writes from verified evidence"),
                              ("Answer check", "every number re-verified")]), unsafe_allow_html=True)

    left, right = st.columns([3, 2])
    with left.container(border=True):
        st.markdown(section("INCOME STATEMENT WATERFALL"), unsafe_allow_html=True)
        pick = st.segmented_control("Company", companies, default=companies[0] if companies else None,
                                    format_func=lambda c: COMPANY_NAME.get(c, c), key="overview_company")
        pick = pick or (companies[0] if companies else None)
        if pick and latest in snapshot[pick] and snapshot[pick][latest]["steps"]:
            show(charts.income_waterfall(snapshot[pick][latest]["steps"], pick, latest))
            st.caption("Blue = reported totals · red = costs · hover a bar for its filing cell; bridging steps are "
                       "calculated by the calculation engine.")
    with right.container(border=True):
        st.markdown(section(f"REVENUE FY{years[0]} VS FY{latest}" if years else "REVENUE"), unsafe_allow_html=True)
        show(charts.year_comparison(snapshot, "revenue", ""))
        st.caption(f"Faded bar = FY{years[0]}, solid bar = FY{latest} · growth (calculation engine):")
        growth = {c: snapshot[c].get("growth", {}).get("revenue") for c in companies}
        st.markdown(" · ".join(f'<span class="fs-dot" style="background:{COMPANY_COLOR[c]}"></span>'
                               f'{COMPANY_NAME[c]} {growth[c]:+.2f}%' for c in companies if growth.get(c) is not None),
                    unsafe_allow_html=True)

# ================================================================== ASK
with tab_ask:
    st.markdown("### Ask FinSage")
    st.caption(f"engine: {'agents (Full FinSage)' if mode == 'agents' else 'auditable pipeline'} · LLM: "
               f"{service.provider} ({service.model}) · scope: FY" + ", FY".join(str(y) for y in years) + " 10-K filings")
    chosen = st.pills("Try an example", list(EXAMPLES), key="example")
    if chosen and st.session_state.get("_last_example") != chosen:
        st.session_state["question"] = EXAMPLES[chosen]
        st.session_state["_last_example"] = chosen
    question = st.text_area("Ask your financial question...", key="question", height=80,
                            placeholder="e.g. Compare Apple's and Microsoft's revenue growth between fiscal 2024 and 2025")
    analyze = st.button("Analyze", type="primary", key="analyze")

    if analyze and (question or "").strip():
        with st.spinner("Planning, retrieving, calculating and verifying..."):
            view = service.ask(question.strip())
        st.session_state["view"] = view
        st.session_state.setdefault("history", []).append({"question": question.strip(), "status": view["status"]})

    view = st.session_state.get("view")
    if not view:
        st.info("Ask a question about Apple, Microsoft or Amazon (fiscal 2024-2025). Every figure in the answer is "
                "traced to a filing table cell and verified before it is shown.")
    else:
        # ---------------- ANSWER
        with st.container(border=True):
            st.markdown(section("ANSWER"), unsafe_allow_html=True)
            st.markdown(badge(view["status"], view["status_text"], view["status_kind"]), unsafe_allow_html=True)
            st.markdown(f'<div class="fs-answer">{esc(view["answer"])}</div>', unsafe_allow_html=True)
            if view["limitations"]:
                with st.expander(f"Limitations ({len(view['limitations'])})", expanded=view["status"] != "ANSWERED"):
                    for item in view["limitations"]:
                        st.markdown(f"- {md_safe(item)}")

        # ---------------- chart for the answer
        facts = view["facts"]
        companies_in = {f["company"] for f in facts}
        years_in = sorted({f["year"] for f in facts})
        if len(facts) >= 2 and len(companies_in) == 1 and len(years_in) >= 2:
            metric = facts[0]["metric"]
            same = [f for f in facts if f["metric"] == metric]
            if len(same) >= 2:
                old, new = same[0], same[-1]
                to_bn = lambda f: float(str(f["value"]).replace(",", "").strip("()")) / (1000 if "million" in str(f["unit"]) else 1)  # noqa: E731
                with st.container(border=True):
                    st.markdown(section("CHANGE BRIDGE"), unsafe_allow_html=True)
                    show(charts.growth_bridge(f"FY{old['year']}", to_bn(old), to_bn(new) - to_bn(old), f"FY{new['year']}",
                                              f"{COMPANY_NAME.get(old['company'], old['company'])} {metric}"))
        elif len(companies_in) >= 2:
            metric = facts[0]["metric"]
            latest_year = max(years_in)
            values = {}
            for f in facts:
                if f["year"] == latest_year and f["metric"] == metric and "million" in str(f["unit"]):
                    values[f["company"]] = float(str(f["value"]).replace(",", "").strip("()")) / 1000
            if len(values) >= 2:
                with st.container(border=True):
                    st.markdown(section("COMPARISON"), unsafe_allow_html=True)
                    show(charts.company_bars(values, f"{metric} · FY{latest_year}"))

        left, right = st.columns(2)
        # ---------------- CALCULATION
        with left.container(border=True):
            st.markdown(section("CALCULATION"), unsafe_allow_html=True)
            if view["calculations"]:
                for calc in view["calculations"]:
                    st.markdown(f"**{md_safe(calc['label'])}**" + (f" · {calc['direction']}" if calc.get("direction") else ""))
                    st.code(f"{calc['formula']}\n= {calc['result']}", language=None)
                    if calc.get("inputs"):
                        st.caption(f"inputs: {md_safe(calc['inputs'])}")
            else:
                st.caption("No calculation needed for this question.")
        # ---------------- EVIDENCE
        with right.container(border=True):
            st.markdown(section("EVIDENCE"), unsafe_allow_html=True)
            for fact in facts:
                color = COMPANY_COLOR.get(fact["company"], "#6b7489")
                st.markdown(f'<div class="fs-fact"><span><span class="fs-dot" style="background:{color}"></span>'
                            f'✔ {esc(COMPANY_NAME.get(fact["company"], fact["company"]))} {esc(fact["metric"])} '
                            f'FY{fact["year"]}</span><b>{esc(fact["value"])} {esc(fact["unit"] or "")}</b></div>',
                            unsafe_allow_html=True)
            for passage in view["passages"][:6]:
                with st.expander(f"✔ {passage['id']} {passage['kind']} · {passage['title'][:70]}"):
                    st.write(md_safe(passage["text"][:1500]))
                    st.caption(passage["source"])
            if not facts and not view["passages"]:
                st.caption("No verified evidence.")

        # ---------------- SOURCES
        with st.container(border=True):
            st.markdown(section("SOURCES"), unsafe_allow_html=True)
            if view["sources"]:
                st.dataframe(pd.DataFrame(view["sources"])[["id", "type", "filing", "cell", "chunk", "description"]],
                             hide_index=True, width="stretch")
            elif facts:
                st.dataframe(pd.DataFrame(facts)[["id", "company", "metric", "year", "value", "filing", "cell", "chunk"]],
                             hide_index=True, width="stretch")
            else:
                st.caption("No sources cited.")

        # ---------------- VERIFICATION
        with st.container(border=True):
            st.markdown(section("VERIFICATION"), unsafe_allow_html=True)
            v = view["verification"]
            if v["claims_total"]:
                ok = v["claims_verified"] == v["claims_total"]
                st.markdown(badge(f"{v['claims_verified']}/{v['claims_total']} numerical claims verified", v["status"] or "",
                                  "success" if ok else "error"), unsafe_allow_html=True)
                if v.get("annotated"):
                    st.markdown(f'<div class="fs-muted" style="margin-top:10px">{esc(v["annotated"])}</div>',
                                unsafe_allow_html=True)
            else:
                st.markdown(badge("No numerical claims", v.get("status") or "n/a", "info"), unsafe_allow_html=True)
            if v["evidence_items"]:
                st.dataframe(pd.DataFrame(v["evidence_items"]), hide_index=True, width="stretch")
            for attempt in v["answer_attempts"]:
                st.caption(f"answer check attempt {attempt['attempt']}: {'passed' if attempt['passed'] else 'failed'}"
                           + (f" - {md_safe('; '.join(attempt['failures']))}" if attempt["failures"] else ""))
            for problem in v.get("problems", []):
                st.error(problem)

        if view["plan"]:
            with st.expander(f"Plan ({view['intent']}) and execution trace"):
                for note in view["notes"]:
                    st.caption(md_safe(note))
                st.dataframe(pd.DataFrame(view["plan"]), hide_index=True, width="stretch")
                if view["trace"]:
                    st.dataframe(pd.DataFrame(view["trace"]), hide_index=True, width="stretch")
        st.caption(f"timings (ms): {view['timings']}")

# ================================================================== COMPANIES
with tab_companies:
    company = st.segmented_control("Company", companies, default=companies[0] if companies else None,
                                   format_func=lambda c: COMPANY_NAME.get(c, c), key="company_tab")
    company = company or (companies[0] if companies else None)
    if company:
        data, growth = snapshot[company].get(latest, {}), snapshot[company].get("growth", {})
        f = data.get("facts", {})
        color = COMPANY_COLOR.get(company)
        cols = st.columns(4)
        for col, key, label in ((cols[0], "revenue", "Revenue"), (cols[1], "operating_income", "Operating income"),
                                (cols[2], "net_income", "Net income")):
            if key in f:
                col.markdown(kpi(f"{label} FY{latest}", charts.bn(f[key]["value_bn"]),
                                 f"{f[key]['filing']} · cell {f[key]['cell']}", delta=growth.get(key), accent=color),
                             unsafe_allow_html=True)
        if data.get("kpis", {}).get("operating_margin") is not None:
            cols[3].markdown(kpi(f"Operating margin FY{latest}", f"{data['kpis']['operating_margin']:.2f}%",
                                 f"net margin {data['kpis'].get('net_margin', 0):.2f}% (calculation engine)", accent=color),
                             unsafe_allow_html=True)
        st.write("")
        left, right = st.columns([3, 2])
        with left.container(border=True):
            year = st.segmented_control("Fiscal year", years, default=latest, format_func=lambda y: f"FY{y}",
                                        key="company_year") or latest
            steps = snapshot[company].get(year, {}).get("steps")
            if steps:
                show(charts.income_waterfall(steps, company, year, height=420))
        with right.container(border=True):
            st.markdown(section("MARGINS (CALCULATION ENGINE)"), unsafe_allow_html=True)
            margins = {c: snapshot[c].get(latest, {}).get("kpis", {}).get("operating_margin") for c in companies}
            margins = {c: v for c, v in margins.items() if v is not None}
            if margins:
                show(charts.company_bars(margins, f"Operating margin FY{latest}", suffix="%", prefix=""))
            st.markdown(section("REPORTED LINES"), unsafe_allow_html=True)
            rows = [{"line": v["label"], "FY": year, "value": charts.bn(v["value_bn"]), "filing": v["filing"],
                     "cell": v["cell"], "source": "derived (engine)" if v["derived"] else "filing"}
                    for v in snapshot[company].get(year, {}).get("facts", {}).values()]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        st.caption(f"Faded bars = FY{years[0]}, solid bars = FY{latest}.")
        with c1.container(border=True):
            show(charts.year_comparison(snapshot, "operating_income", "Operating income by fiscal year"))
        with c2.container(border=True):
            show(charts.year_comparison(snapshot, "net_income", "Net income by fiscal year"))

# ================================================================== EVALUATION
with tab_eval:
    st.markdown("### Evaluation")
    st.caption("Held-out results (questions never used for tuning) unless stated. Source: data/evaluation/.")
    if retrieval:
        with st.container(border=True):
            labels = list(retrieval)
            show(charts.highlight_bars(labels, [retrieval[k]["mrr@10"] for k in labels], "Full + CE-evidence (MiniLM)",
                                       "Retrieval MRR@10 by configuration (held-out, n=25)", height=380))
    c1, c2 = st.columns(2)
    if verifier.get("summary"):
        with c1.container(border=True):
            summary = verifier["summary"]
            names = {"correct": "correct answers (accepted)", "rounded": "rounded answers (accepted)",
                     "perturbed": "perturbed value", "scale_error": "scale error ×1000", "wrong_year": "wrong fiscal year",
                     "wrong_direction": "wrong direction"}
            rates = {}
            for key, s in summary.items():
                rate = (s["all_verified"] if key in ("correct", "rounded") else s["flagged"]) / s["answers"] if s["answers"] else 0
                rates[names.get(key, key)] = 100 * rate
            show(charts.highlight_bars(list(rates), list(rates.values()), "", "Numeric verifier: accepted / detected (%)",
                                       fmt="{:.0f}%"))
    versions = (evaluation.get("versions") or {}).get("summary")
    with c2.container(border=True):
        if versions:
            metrics = [("faithfulness", "Faithfulness"), ("context_recall", "Context recall"),
                       ("numeric_accuracy", "Numeric acc."), ("citation_accuracy", "Citation acc."),
                       ("table_retrieval_accuracy", "Table retrieval"), ("answer_accuracy", "Answer acc.")]
            names = {"V1": "Basic RAG", "V2": "Table RAG", "V3": "GraphRAG", "V4": "Hybrid GraphRAG",
                     "V5": "+ Verification", "V6": "Full FinSage"}
            show(charts.heatmap([f"{v} {names.get(v, v)}" for v in versions], [m[1] for m in metrics],
                                [[versions[v].get(m[0]) for m in metrics] for v in versions],
                                "Version comparison (POC section 20)"))
            meta = evaluation["versions"].get("meta", {})
            st.caption(f"LLM {meta.get('provider')}/{meta.get('model')} · {meta.get('paired_questions')} paired questions"
                       + (" · offline run: harness check only" if meta.get("provider") == "offline" else ""))
        else:
            st.caption("Version comparison not run yet: python src/evaluation/version_comparison.py --split heldout")
    if e2e:
        with st.container(border=True):
            st.markdown(section("END-TO-END (NO-LLM BASELINE, 57 QUESTIONS)"), unsafe_allow_html=True)
            cols = st.columns(4)
            for col, (label, key) in zip(cols, (("Answer accuracy", "answer_accuracy"), ("Numeric accuracy", "numeric_accuracy"),
                                                ("Citation correctness", "citation_correctness"),
                                                ("Evidence recall", "evidence_recall"))):
                m = e2e.get(key) or {}
                col.markdown(kpi(label, f"{100 * m['rate']:.1f}%" if m.get("rate") is not None else "n/a",
                                 f"{m.get('k')}/{m.get('n')}" if m else ""), unsafe_allow_html=True)
