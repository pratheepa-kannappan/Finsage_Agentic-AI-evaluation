"""
FinSage - UI service layer

Runs a question through FinSage and returns a plain VIEW MODEL (dicts and
lists) for the Streamlit page. No financial logic here: it only reads the
results of the existing components.

    mode "agents"    agents/agent_orchestrator.AgentOrchestrator   (Full FinSage, V6)
    mode "pipeline"  generation/answer_generation.FinSageAnswerer  (Auditable GraphRAG, V5)

View model
    status, status_kind (success | warning | info | error), answer, limitations
    calculations  [{label, formula, result, direction, inputs}]
    facts         [{id, company, metric, year, value, unit, filing, cell, chunk, verified}]
    passages      [{id, kind, title, source, text}]
    sources       [{id, type, filing, cell, chunk, description}]
    verification  {claims_verified, claims_total, status, annotated, evidence_items, answer_attempts}
    plan, trace, notes, timings, provider, mode
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
for sub in ("", "agents", "generation", "reasoning", "graph", "reranking", "retrieval", "embeddings", "vectorstore"):
    path = str(SRC_DIR / sub) if sub else str(SRC_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)

STATUS_KIND = {"ANSWERED": "success", "ACCEPT": "success", "PARTIAL": "warning", "INSUFFICIENT": "info",
               "FLAGGED": "error", "FLAG": "error", "ERROR": "error", "REJECTED": "error"}
STATUS_TEXT = {
    "ANSWERED": "Answered - every figure verified against the filings",
    "ACCEPT": "Answered - every figure verified against the filings",
    "PARTIAL": "Partly answered - some requested data is missing or out of scope",
    "INSUFFICIENT": "Not answerable from the verified evidence",
    "FLAGGED": "Flagged - the answer failed verification",
    "FLAG": "Flagged - the answer is not fully verified",
    "ERROR": "Error - no answer could be produced",
    "REJECTED": "Rejected - the plan was invalid",
}


class FinSageService:

    def __init__(self, mode: str = "agents", provider: str | None = None):
        self.mode = mode
        if mode == "agents":
            import agent_orchestrator as ao
            from query_planner import QueryPlanner

            planner = QueryPlanner.load()
            self.engine = ao.AgentOrchestrator.load(planner, provider=provider)
            self.provider = self.engine.agents["answer"].llm.name
            self.model = self.engine.agents["answer"].llm.model
            self.coverage = planner.coverage
            self.reasoner = planner.reasoner
        else:
            from answer_generation import FinSageAnswerer
            from query_planner import DataCoverage

            self.engine = FinSageAnswerer.load(provider)
            self.provider, self.model = self.engine.llm.name, self.engine.llm.model
            self.coverage = DataCoverage()
            self.reasoner = self.engine.reasoner
        self._snapshot = None
        self._stats = None

    def close(self) -> None:
        self.engine.close()

    # ---------- dashboards (verified graph facts; bridges computed by the calculation engine) ----------

    def financial_snapshot(self) -> dict:
        """
        Per company and in-scope fiscal year: the income-statement lines as verified graph facts
        (with filing / cell / chunk) and the waterfall steps between them.

            Revenue -> Cost of sales -> Gross profit -> Operating expenses -> Operating income
                    -> Other items and taxes -> Net income

        Bridging steps are calculation_engine.difference() results, gross profit is the reported
        line or engine.gross_profit() (Amazon reports none). Facts that fail validation are skipped.
        """
        if self._snapshot is not None:
            return self._snapshot
        import calculation_engine as engine
        import numerical_reasoning as nr
        from calculation_engine import Operand

        lines = [("revenue", "Revenue", nr.REVENUE), ("cost_of_sales", "Cost of sales", nr.COST_OF_SALES),
                 ("gross_profit", "Gross profit", nr.GROSS_PROFIT),
                 ("operating_income", "Operating income", nr.OPERATING_INCOME),
                 ("net_income", "Net income", nr.NET_INCOME)]
        snapshot: dict = {}
        for company in sorted(self.coverage.filing_years):
            snapshot[company] = {}
            for year in sorted(self.coverage.in_scope(company)):
                facts, operands = {}, {}
                for key, label, concepts in lines:
                    fact = self.reasoner.fetch_fact(company, concepts, year)
                    if fact is None:
                        continue
                    checks, _ = self.reasoner.validate([(key, company, year, concepts, fact)], same_metric=False)
                    if not all(c.passed for c in checks):
                        continue
                    operand = Operand.from_fact(fact)
                    operands[key] = operand
                    facts[key] = {"label": label, "value_bn": float(operand.base_value) / 1e9, "raw": fact["raw"],
                                  "unit": fact.get("unit"), "filing": fact.get("filing_id"),
                                  "cell": (fact.get("cells") or ["?"])[0], "chunk": (fact.get("chunk_ids") or ["?"])[0],
                                  "row": fact.get("label"), "derived": False}
                if "gross_profit" not in operands and {"revenue", "cost_of_sales"} <= set(operands):
                    result = engine.gross_profit(operands["revenue"], operands["cost_of_sales"])
                    scale = (result.details or {}).get("scale", 1) or 1
                    operands["gross_profit"] = Operand(result.value, unit=result.unit, scale=scale, company=company,
                                                       period=year)
                    facts["gross_profit"] = {"label": "Gross profit", "value_bn": float(result.value * scale) / 1e9,
                                             "raw": None, "filing": "-", "cell": "-", "chunk": "-",
                                             "row": result.formula, "derived": True}
                steps = []
                if {"revenue", "gross_profit", "operating_income", "net_income"} <= set(operands):
                    def bridge(a, b):
                        r = engine.difference(operands[a], operands[b])
                        return float(r.value * ((r.details or {}).get("scale", 1) or 1)) / 1e9, r.formula
                    opex, opex_formula = bridge("gross_profit", "operating_income")
                    other, other_formula = bridge("operating_income", "net_income")
                    steps = [
                        ("Revenue", "absolute", facts["revenue"]["value_bn"], facts["revenue"]),
                        ("Cost of sales", "relative", -facts["cost_of_sales"]["value_bn"], facts.get("cost_of_sales"))
                        if "cost_of_sales" in facts else None,
                        ("Gross profit", "total", facts["gross_profit"]["value_bn"], facts["gross_profit"]),
                        ("Operating expenses", "relative", opex, {"row": opex_formula, "derived": True}),
                        ("Operating income", "total", facts["operating_income"]["value_bn"], facts["operating_income"]),
                        ("Other items & taxes", "relative", other, {"row": other_formula, "derived": True}),
                        ("Net income", "total", facts["net_income"]["value_bn"], facts["net_income"]),
                    ]
                    steps = [s for s in steps if s]
                kpis = {}
                if {"operating_income", "revenue"} <= set(operands):
                    kpis["operating_margin"] = float(engine.margin(operands["operating_income"], operands["revenue"]).value)
                if {"net_income", "revenue"} <= set(operands):
                    kpis["net_margin"] = float(engine.margin(operands["net_income"], operands["revenue"]).value)
                snapshot[company][year] = {"facts": facts, "steps": steps, "kpis": kpis, "operands": operands}
            years = sorted(snapshot[company])
            if len(years) >= 2:
                old, new = snapshot[company][years[-2]]["operands"], snapshot[company][years[-1]]["operands"]
                growth = {}
                for key in ("revenue", "operating_income", "net_income"):
                    if key in old and key in new:
                        growth[key] = float(engine.percentage_change(old[key], new[key]).value)
                snapshot[company]["growth"] = growth
        self._snapshot = snapshot
        return snapshot

    def corpus_stats(self) -> dict:
        """Counts shown on the front page (read from the built data, not hard-coded)."""
        if self._stats is not None:
            return self._stats
        import json
        root = SRC_DIR.parent / "data"
        facts = sum(sum(1 for _ in p.open(encoding="utf-8")) for p in root.glob("tables/*/*/facts.jsonl"))
        tables = sum(len(json.loads(p.read_text(encoding="utf-8")).get("tables", []))
                     for p in root.glob("tables/*/*/tables.json"))
        try:
            chunks = json.loads((root / "vectorstore" / "metadata.json").read_text(encoding="utf-8")).get("total_vectors")
        except (OSError, ValueError):
            chunks = None
        try:
            nodes = self.reasoner.graph._run("MATCH (n:FinSage) RETURN count(n) AS n")[0]["n"]
            rels = self.reasoner.graph._run("MATCH (:FinSage)-[r]->(:FinSage) RETURN count(r) AS n")[0]["n"]
        except Exception:
            nodes = rels = None
        self._stats = {"filings": sum(len(v) for v in self.coverage.filing_years.values()), "facts": facts,
                       "tables": tables, "chunks": chunks, "nodes": nodes, "relationships": rels}
        return self._stats


    def scope(self) -> dict:
        return {company: sorted(self.coverage.in_scope(company)) for company in sorted(self.coverage.filing_years)}

    def ask(self, question: str) -> dict:
        return self._agents(question) if self.mode == "agents" else self._pipeline(question)

    # ---------- agents (V6) ----------

    def _agents(self, question: str) -> dict:
        response = self.engine.run(question)
        context = self.engine.last_context
        answer = next((r for r in context.results.values() if r.action == "generate_answer"), None)
        answer_out = answer.output if answer is not None and answer.ok else {}
        pack = answer_out.get("pack")
        gate = next((r for r in context.results.values() if r.action == "verify_answer"), None)
        gate_details = (gate.output or {}).get("details", {}) if gate is not None and gate.ok else {}

        facts = []
        for item in response.facts:
            out = item["output"]
            facts.append({"id": item["task_id"], "company": out.get("company"), "metric": out.get("label") or out.get("metric"),
                          "year": out.get("period_year"), "value": out.get("value"), "unit": out.get("unit"),
                          "filing": out.get("filing"), "cell": out.get("cell"), "chunk": out.get("chunk"),
                          "verified": True})

        labels = {r.task_id: _short_label(r) for r in context.results.values()}
        calculations = [{"id": item["task_id"], "label": item["output"].get("label"), "formula": item["output"].get("formula"),
                         "result": item["output"].get("display"), "direction": item["output"].get("direction"),
                         "inputs": ", ".join(labels.get(i, i) for i in item["output"].get("inputs") or [])}
                        for item in response.calculations + response.comparisons]

        passages = []
        for item in response.evidence:
            keep = set((context.verdicts.get(item["task_id"]) or {}).get("verified_items") or [])
            for p in item["output"].get("items", []):
                if p["id"] in keep:
                    passages.append({"id": p["id"], "kind": p.get("kind"), "title": p.get("title") or p.get("section") or "",
                                     "source": ", ".join(p.get("chunk_ids") or [p.get("chunk_id") or ""]),
                                     "text": p.get("text", "")})

        evidence_items = []
        for tid, verdict in context.verdicts.items():
            task = context.plan.task(tid)
            evidence_items.append({"task": tid, "item": task.description, "verified": bool(verdict.get("passed")),
                                   "reason": verdict.get("reason", ""),
                                   "checks": ", ".join(f"{c['check']} {'ok' if c['passed'] else 'FAILED'}"
                                                       for c in verdict.get("checks", []))})

        counts = gate_details.get("counts") or {}
        return {
            "mode": "agents", "provider": self.provider, "model": self.model, "question": question,
            "status": response.status, "status_kind": STATUS_KIND.get(response.status, "info"),
            "status_text": STATUS_TEXT.get(response.status, response.status),
            "answer": response.answer or "(no answer)",
            "limitations": [u["detail"] for u in response.unsupported],
            "calculations": calculations, "facts": facts, "passages": passages,
            "sources": _sources(pack, answer_out.get("citations") or []),
            "verification": {
                "claims_verified": counts.get("VERIFIED", 0), "claims_total": sum(counts.values()) if counts else 0,
                "status": gate_details.get("status"), "annotated": gate_details.get("annotated"),
                "evidence_items": evidence_items,
                "answer_attempts": (response.verification.get("answer_gate") or {}).get("attempts", []),
                "problems": response.verification.get("problems", []),
            },
            "plan": [{"id": t["id"], "agent": t["agent"], "action": t["action"], "description": t["description"],
                      "depends_on": ", ".join(t["depends_on"])} for t in response.plan.get("tasks", [])],
            "intent": response.plan.get("intent"), "notes": response.plan.get("notes", []),
            "trace": response.trace, "timings": response.timings_ms,
        }

    # ---------- pipeline (V5) ----------

    def _pipeline(self, question: str) -> dict:
        result = self.engine.answer(question)
        pack, report = result.pack, result.verification
        facts = [{"id": f["id"], "company": f["company"], "metric": f["metric"], "year": f["period_year"],
                  "value": f["value"], "unit": f["unit"], "filing": f["filing"], "cell": f["cell"], "chunk": f["chunk"],
                  "verified": True} for f in pack.facts]
        calculations = [{"id": c["id"], "label": c.get("readable_label") or c["label"], "formula": c["formula"],
                         "result": c["display"], "direction": c["direction"], "inputs": ", ".join(c["inputs"])}
                        for c in pack.calculations]
        passages = [{"id": p["id"], "kind": p["kind"], "title": p["title"], "source": p["source"], "text": p["text"]}
                    for p in pack.passages]
        status = result.decision
        return {
            "mode": "pipeline", "provider": self.provider, "model": self.model, "question": question,
            "status": status, "status_kind": STATUS_KIND.get(status, "info"),
            "status_text": STATUS_TEXT.get(status, "Not answerable from the verified evidence"),
            "answer": result.answer, "limitations": list(pack.gaps) + list(result.issues),
            "calculations": calculations, "facts": facts, "passages": passages,
            "sources": _sources(pack, result.llm.parsed.get("citations") or []),
            "verification": {"claims_verified": report.counts.get("VERIFIED", 0), "claims_total": sum(report.counts.values()),
                             "status": report.overall_status, "annotated": report.annotated,
                             "evidence_items": [], "answer_attempts": [], "problems": []},
            "plan": [], "intent": pack.intent, "notes": [], "trace": [], "timings": result.timings_ms,
        }


def _short_label(result) -> str:
    out = result.output or {}
    if result.action == "fetch_fact":
        return f"{out.get('company')} {out.get('label') or out.get('metric')} FY{out.get('period_year')}"
    return out.get("label") or result.task_id


def _sources(pack, citations: list) -> list[dict]:
    if pack is None:
        return []
    rows = []
    for ref in dict.fromkeys(citations):
        item = pack.source_of(ref)
        if item is None:
            continue
        if ref.startswith("F"):
            rows.append({"id": ref, "type": "verified fact", "filing": item.get("filing"), "cell": item.get("cell"),
                         "chunk": item.get("chunk"),
                         "description": f"{item['company']} {item['metric']} FY{item['period_year']} = {item['value']} {item['unit']}"})
        elif ref.startswith("C"):
            rows.append({"id": ref, "type": "calculation", "filing": "-", "cell": "-", "chunk": "-",
                         "description": f"{item.get('readable_label') or item['label']}: {item['formula']}"})
        else:
            rows.append({"id": ref, "type": item.get("kind"), "filing": f"FY{item.get('fiscal_year') or '-'}",
                         "cell": "-", "chunk": item.get("source"), "description": (item.get("title") or "")[:90]})
    return rows


def load_evaluation() -> dict:
    """Saved evaluation results (data/evaluation); a missing file is simply absent."""
    import json
    folder = SRC_DIR.parent / "data" / "evaluation"
    out = {}
    for key, name in (("retrieval", "retrieval_results.json"), ("verifier", "verification_results.json"),
                      ("e2e_offline", "end_to_end_results_offline.json"), ("e2e_groq", "end_to_end_results_groq.json"),
                      ("versions", "version_comparison.json")):
        try:
            out[key] = json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return out
