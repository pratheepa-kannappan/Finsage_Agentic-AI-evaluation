"""
FinSage - Retrieval Agent (POC Phase 7)

Finds filing evidence. It does not calculate or judge; it returns what the
existing retrieval stack returns, with provenance.

    fetch_fact         one reported figure       NumericalReasoner.fetch_fact()
                                                 (graph metric facts with filing, cell, chunk)
                       scope: prefers the fact printed in the SAME fiscal year's own 10-K;
                       a prior-year comparison column is only used when the
                       orchestrator's scope allows it (it rejects it otherwise)
    retrieve_passages  filing text / tables      RerankedRetriever.retrieve()
                                                 (FAISS + BM25 + Neo4j + evidence-aware cross-encoder),
                       kept to the task's company and the in-scope fiscal years
    graph_relations    acquisitions, competitors GraphRetriever.relations()
                       subsidiaries, peers ...   (Neo4j edges with evidence chunks)

Output keys follow the orchestrator contract (see agent_orchestrator.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import filing_year  # noqa: E402

from agent_orchestrator import AgentResult  # noqa: E402

COMPANY_NAMES = {"apple": "Apple", "microsoft": "Microsoft", "amazon": "Amazon"}


def graph_evidence(kind: str, text: str) -> str | None:
    """
    The filing words inside a graph passage (hybrid_graph_retriever text), which
    verification looks up in the cited chunk; the rest is graph metadata.
        graph_risk      "<company> risk factor: <title> | category: ... | topics: ..."
        graph_relation  "<path>. Evidence: <sentence>"
    None for chunk text: the whole passage is filing text.
    """
    if kind == "graph_risk" and " risk factor: " in text:
        return text.split(" risk factor: ", 1)[1].split(" | ", 1)[0].strip() or None
    if kind == "graph_relation" and ". Evidence: " in text:
        return text.split(". Evidence: ", 1)[1].strip() or None
    return None


class RetrievalAgent:

    name = "retrieval"

    def __init__(self, reasoner, retriever=None):
        self.reasoner = reasoner
        self.graph = reasoner.graph
        self._retriever = retriever

    @classmethod
    def load(cls, planner, **_options) -> "RetrievalAgent":
        return cls(planner.reasoner)

    @property
    def retriever(self):
        if self._retriever is None:                     # heavy: loaded on the first passage task only
            from cross_encoder_reranker import RerankedRetriever
            self._retriever = RerankedRetriever.load()
        return self._retriever

    def run(self, task, inputs, context) -> AgentResult:
        handler = {"fetch_fact": self._fetch_fact, "retrieve_passages": self._passages,
                   "graph_relations": self._relations}[task.action]
        return handler(task, context)

    # ---------- facts ----------

    def _entities(self, question: str, wanted: list[str]) -> list[dict]:
        if not wanted:
            return []
        return [e for e in self.graph.analyze(question)["entities"] if f"{e['label']}:{e['name']}" in wanted]

    def _fetch_fact(self, task, context) -> AgentResult:
        company, year, concepts = task.params["company"], task.params["year"], task.params["concepts"]
        entities = self._entities(context.question, task.params.get("entities") or [])

        fact = self.reasoner.fetch_fact(company, concepts, year, entities)
        if fact and filing_year(fact.get("filing_id")) != year and not context.include_comparative:
            fact = self._own_filing_fact(company, concepts, year, entities) or fact

        if fact is None:
            return AgentResult(task.id, self.name, task.action, "failed",
                               error=f"no {task.params.get('metric')} fact for {company} FY{year} in the graph")
        return AgentResult(task.id, self.name, task.action, "ok", {
            "company": fact["company_id"], "period_year": fact["period_year"], "value": fact["raw"],
            "unit": fact.get("unit"), "metric": fact.get("metric"), "label": fact.get("label"),
            "filing": fact.get("filing_id"), "cell": (fact.get("cells") or [None])[0],
            "chunk": (fact.get("chunk_ids") or [None])[0], "fact_id": fact.get("fact_id"),
            "concepts": concepts, "entities": entities, "fact": fact,
        })

    def _own_filing_fact(self, company, concepts, year, entities) -> dict | None:
        """The same figure as printed in that fiscal year's own 10-K (not a later comparison column)."""
        own = f"{company}-{year}-10k"
        for concept in concepts:
            facts = self.graph.metric_facts({"metric_keys": [concept], "companies": [company], "years": [year],
                                             "entities": entities})
            facts = [f for f in facts if f["company_id"] == company and f["period_year"] == year
                     and f.get("filing_id") == own]
            if entities:
                names = {e["name"] for e in entities}
                facts = [f for f in facts if set(f["dimensions"]) & names]
            if facts:
                return facts[0]
        return None

    # ---------- passages ----------

    def _passages(self, task, context) -> AgentResult:
        company = task.params["company"]
        top_k = int(task.params.get("top_k", 6))
        query = task.params["query"]
        if COMPANY_NAMES[company].lower() not in query.lower():
            query = f"{COMPANY_NAMES[company]} {query}"

        retrieval = self.retriever.retrieve(query, top_k=max(top_k * 2, 10))
        scope = context.scope.get(company, set())
        hint = (task.params.get("section_hint") or "").lower()

        items = []
        for candidate in retrieval.get("reranked", []):
            kind = candidate.get("candidate_type", "chunk_text")
            if kind == "graph_fact":
                continue                                   # figures come from fetch_fact, not passages
            if candidate.get("company_id") not in (company, None):
                continue
            year = candidate.get("fiscal_year")
            if year is not None and year not in scope:
                continue
            text = candidate.get("content") or candidate.get("text") or ""
            items.append({
                "kind": kind, "text": text, "evidence": graph_evidence(kind, text),
                "company": candidate.get("company_id"), "fiscal_year": year,
                "section": candidate.get("section") or "", "title": candidate.get("table_title") or "",
                "chunk_id": candidate.get("chunk_id"),
                "chunk_ids": [candidate["chunk_id"]] if candidate.get("chunk_id") else list(candidate.get("citations") or []),
            })
        if hint:   # stable: hinted sections (e.g. MD&A) first
            items.sort(key=lambda i: 0 if hint in (i["section"] + " " + i["title"]).lower()
                       or (hint == "md&a" and "management" in i["section"].lower()) else 1)
        items = [i for i in items if i["text"]][:top_k]
        for n, item in enumerate(items, start=1):
            item["id"] = f"{task.id}.{n}"

        if not items:
            return AgentResult(task.id, self.name, task.action, "failed",
                               error=f"no in-scope passages for {company}")
        return AgentResult(task.id, self.name, task.action, "ok", {"company": company, "query": query, "items": items})

    # ---------- graph relations ----------

    def _relations(self, task, context) -> AgentResult:
        company, relation = task.params["company"], task.params["relation"]
        analysis = self.graph.analyze(context.question)
        analysis["companies"] = [company]
        analysis["intents"] = sorted(set(analysis["intents"]) | {relation})
        analysis["metric_keys"] = []                       # a relation question, not a metric question

        items = []
        for n, row in enumerate(self.graph.relations(analysis), start=1):
            years = row.get("fiscal_years") or []
            items.append({
                "id": f"{task.id}.{n}", "kind": "graph_relation", "relation": row["relation"],
                "text": row["path"] + (f". Filing text: {row['evidence']}" if row.get("evidence") else ""),
                "source": row["source"], "target": row["target"], "evidence": row.get("evidence"),
                "company": None, "fiscal_year": max(years) if years else None,
                "chunk_id": (row.get("chunk_ids") or [None])[0], "chunk_ids": row.get("chunk_ids") or [],
            })
        if not items:
            return AgentResult(task.id, self.name, task.action, "failed",
                               error=f"no {relation} relations for {company} in the graph")
        return AgentResult(task.id, self.name, task.action, "ok", {"company": company, "relation": relation,
                                                                  "items": items})
