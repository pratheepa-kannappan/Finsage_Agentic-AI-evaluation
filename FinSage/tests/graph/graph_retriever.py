"""
FinSage - Graph Retriever (GraphRAG Phase 3)

Purpose
-------
Answer the graph-shaped part of a question from Neo4j and hand the
result to hybrid retrieval in two forms:

1. graph context   structured facts / relations / risks with provenance
                   (company, metric, period, value, unit, table cell,
                   evidence chunk) -> later used by the LLM prompt and
                   the numeric verifier.
2. chunk ranking   chunk ids in the same result format as FAISS / BM25
                   -> fused with Reciprocal Rank Fusion as a third list.

    "Compare Apple and Microsoft net income in 2025"
        companies: apple, microsoft   metric: Net income   years: 2025
        Apple     -[REPORTED]-> Fact(Net income FY2025 = 112,010 USD millions) -[EVIDENCED_BY]-> apple-2025-table-0015
        Microsoft -[REPORTED]-> Fact(Net income FY2025 = 101,832 USD millions) -[EVIDENCED_BY]-> microsoft-2025-table-0024

Query handling (deterministic)
------------------------------
- Companies, years      names/tickers and 4-digit / FYxx years
- Metrics               question phrases matched against Metric names +
                        aliases (curated finance synonyms + filing row
                        labels); longest phrase wins
- Entities              segment / product / geography / subsidiary /
                        organization names (e.g. "iPhone", "AWS", "Google")
- Relation intents      competitors, subsidiaries/acquisitions,
                        investments, peers, segments/products
- Risks                 "risk" questions -> full-text search over risk
                        titles + summaries, boosted by risk topic
- Local search          2-hop neighbourhood of named entities
                        (entity <- MENTIONS - chunk, entity <- FOR_* - fact)

Run from the FinSage root (Neo4j running):

    python src/graph/graph_retriever.py --test
    python src/graph/graph_retriever.py --query "Compare Apple and Microsoft net income in 2025"
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from collections import defaultdict
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR / "graph"))
sys.path.insert(0, str(SRC_DIR))

from entity_extractor import COMPANY_INFO, CURATED_METRICS, RISK_TOPICS, STATEMENT_PRIORITY  # noqa: E402
from graph_builder import connect  # noqa: E402


DEFAULT_TOP_K = 10
MAX_YEARS_PER_SERIES = 3

INTENT_PATTERNS = {
    "competitors": r"\bcompet|\brival",
    # ACQUIRED and SUBSIDIARY_OF are different claims: "acquired" asks
    # for stated acquisitions, "subsidiary/owns" for ownership.
    "acquisitions": r"\bacqui(?:re|red|res|ring|sition|sitions)\b|\bbought\b|\btook over\b|\bpurchased (?:the )?compan",
    "subsidiaries": r"\bsubsidiar|\bowns?\b|\bowned\b",
    "investments": r"\binvest(?:s|ed|ment|ments)? in\b|\bstake\b",
    "peers": r"\bpeers?\b|\bpeer group\b|\bcomparable compan",
    "segments": r"\bsegments?\b|\bbusiness (?:lines?|units?)\b|\bproduct (?:lines?|categories)\b",
    "risks": r"\brisks?\b|\bthreats?\b|\buncertaint",
}

COMPANY_ALIASES = {
    "apple": ["apple", "aapl"],
    "microsoft": ["microsoft", "msft"],
    "amazon": ["amazon", "amzn", "amazon.com", "aws", "amazon web services"],
}


def acronym(name: str) -> str | None:
    """
    "Amazon Web Services" -> "AWS" (multi-word names only).
    """

    words = [w for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in ("and", "of", "the")]
    return "".join(w[0] for w in words).upper() if len(words) >= 3 else None

GENERIC_ENTITY_NAMES = {
    "product", "products", "service", "services", "service and other", "other services",
    "other countries", "other products and services", "other", "non-u.s.", "rest of world",
}

STOP_WORDS = set(
    """a an and are as at be by did do does for from has have how in is it its of on or
    the their to was were what when which who why will with company companies describe
    tell me about fiscal year years compare comparison versus vs between""".split()
)


def normalize_question(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"'s\b", "", text)
    return re.sub(r"\s+", " ", text).strip()


# ============================================================
# RETRIEVER
# ============================================================

class GraphRetriever:

    def __init__(self, driver, database: str):
        self.driver = driver
        self.database = database
        self._load_lookups()

    @classmethod
    def load(cls) -> "GraphRetriever":
        driver, database = connect()
        return cls(driver, database)

    def close(self) -> None:
        self.driver.close()

    def _run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.database) as session:
            return [record.data() for record in session.run(query, **params)]

    # ---------------- lookups ----------------

    def _load_lookups(self) -> None:

        self.metrics = self._run(
            "MATCH (m:Metric) RETURN m.key AS key, m.name AS name, coalesce(m.aliases, []) AS aliases, "
            "m.concept AS concept, m.source AS source"
        )

        # phrase -> metric keys (curated XBRL metrics first)
        self.metric_phrases: dict[str, set[str]] = defaultdict(set)
        self.metric_info = {m["key"]: m for m in self.metrics}

        for metric in self.metrics:
            for phrase in {metric["name"].lower(), *[a.lower() for a in metric["aliases"]]}:
                phrase = normalize_question(phrase)
                if len(phrase) >= 3:
                    self.metric_phrases[phrase].add(metric["key"])

        self.entities = self._run(
            "MATCH (e) WHERE e:Segment OR e:Product OR e:Geography OR e:Subsidiary OR e:Organization "
            "RETURN head(labels(e)) AS label, e.key AS key, e.name AS name, e.company_id AS company_id"
        )

        self.years = {
            r["year"] for r in self._run("MATCH (f:Filing) RETURN DISTINCT f.fiscal_year AS year")
        }

        # Acronyms only when the filing DEFINES them right after the
        # entity name: 'Amazon Web Services ("AWS")'. An unchecked rule
        # turned "Enterprise and Partner Services" into "EPS", which then
        # captured "diluted EPS" questions.
        self.entity_acronyms: dict[str, str] = {}

        for entity in self.entities:
            short = acronym(entity["name"] or "")
            if not short or not entity["company_id"]:
                continue
            defined = self._run(
                """
                MATCH (c:Chunk {company_id: $company})
                WHERE toLower(c.content) CONTAINS toLower($name + ' (“' + $short + '”)')
                   OR toLower(c.content) CONTAINS toLower($name + ' ("' + $short + '")')
                   OR toLower(c.content) CONTAINS toLower($name + ' (' + $short + ')')
                RETURN count(c) > 0 AS defined
                """,
                company=entity["company_id"], name=entity["name"], short=short,
            )
            if defined and defined[0]["defined"]:
                self.entity_acronyms[entity["key"]] = short

    # ---------------- query analysis ----------------

    def analyze(self, question: str) -> dict:

        q = normalize_question(question)

        companies = [
            company for company, aliases in COMPANY_ALIASES.items()
            if any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases)
        ]

        years = []
        for match in re.finditer(r"\b(?:fy\s?)?((?:19|20)\d{2})\b|\bfy\s?'?(\d{2})\b", q):
            year = int(match.group(1)) if match.group(1) else 2000 + int(match.group(2))
            if year not in years:
                years.append(year)

        # ---- entities (name or acronym, e.g. "Amazon Web Services" / "AWS") ----
        entities = []
        entity_spans: list[tuple[int, int]] = []

        for entity in self.entities:
            name = entity["name"] or ""
            if not name or name.lower() in GENERIC_ENTITY_NAMES:
                continue
            for variant in filter(None, {name, self.entity_acronyms.get(entity["key"])}):
                flags = re.I if len(variant) >= 4 and variant != self.entity_acronyms.get(entity["key"]) else 0
                match = re.search(rf"(?<![\w-]){re.escape(variant)}(?![\w-])", question, flags)
                if match and (not companies or entity["company_id"] in companies or entity["label"] == "Organization"):
                    entities.append(entity)
                    span = normalize_question(question[: match.start()])
                    entity_spans.append((len(span) + (1 if span else 0), len(span) + (1 if span else 0) + len(variant)))
                    break

        # ---- metrics: longest matching phrase(s), not inside entity names ----
        matches = []
        for phrase, keys in self.metric_phrases.items():
            for m in re.finditer(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", q):
                if any(m.start() < e and m.end() > s for s, e in entity_spans):
                    continue
                matches.append((m.start(), m.end(), phrase, keys))

        matches.sort(key=lambda x: -(x[1] - x[0]))
        taken: list[tuple[int, int]] = []
        metric_keys: list[str] = []
        metric_phrases = []

        for start, end, phrase, keys in matches:
            if any(start < e and end > s for s, e in taken):
                continue
            taken.append((start, end))
            metric_phrases.append(phrase)
            # Deterministic order (sets are hash-randomized between runs):
            # metrics whose own name contains the phrase first, then by key.
            # "technology and infrastructure" -> TechnologyAndInfrastructureExpense
            # before a stock-compensation line that only shares the row label.
            # Table-label keys carry their table section ("label:gross margin services"
            # = the Services row under the Gross margin heading): such a row is preferred
            # only when the question names its section, otherwise the plain row wins
            # ("services revenue" -> label:services, not the services gross margin).
            def priority(key: str, phrase: str = phrase) -> tuple:
                name = normalize_question(self.metric_info[key]["name"] or "")
                section = ""
                if key.startswith("label:") and key[6:].endswith(name):
                    section = key[6:-len(name)].strip()
                section_rank = 1 if not section else (0 if re.search(rf"\b{re.escape(section)}\b", q) else 2)
                return (0 if phrase in name else 1, section_rank, key)

            xbrl = sorted((k for k in keys if not k.startswith("label:")), key=priority)
            curated = [k for k in xbrl if k in CURATED_METRICS]
            for key in (curated or xbrl or sorted(keys, key=priority)):
                if key not in metric_keys:
                    metric_keys.append(key)

        intents = [name for name, pattern in INTENT_PATTERNS.items() if re.search(pattern, q)]

        return {
            "companies": companies,
            "years": years,
            "metric_keys": metric_keys,
            "metric_phrases": metric_phrases,
            "entities": entities,
            "intents": intents,
        }

    # ---------------- metric facts ----------------

    def metric_facts(self, analysis: dict, max_years: int = MAX_YEARS_PER_SERIES) -> list[dict]:

        if not analysis["metric_keys"]:
            return []

        dimension_entities = [
            e["key"] for e in analysis["entities"] if e["label"] in ("Segment", "Product", "Geography")
        ]

        rows = self._run(
            """
            MATCH (c:Company)-[:REPORTED]->(f:Fact)-[:OF_METRIC]->(m:Metric)
            WHERE m.key IN $metric_keys
              AND (size($companies) = 0 OR c.key IN $companies)
              AND (size($years) = 0 OR f.period_year IN $years)
              AND (
                    (size($entities) = 0 AND NOT f.has_dimensions)
                 OR (size($entities) > 0 AND EXISTS {
                        MATCH (f)-[:FOR_SEGMENT|FOR_PRODUCT|FOR_GEOGRAPHY]->(e) WHERE e.key IN $entities })
                  )
            OPTIONAL MATCH (f)-[:FOR_SEGMENT|FOR_PRODUCT|FOR_GEOGRAPHY]->(dim)
            RETURN c.key AS company_id, c.name AS company, m.key AS metric_key, m.name AS metric,
                   f.key AS fact_id, f.period_year AS period_year, f.period_end AS period_end,
                   f.raw AS raw, f.value AS value, f.value_scaled AS value_scaled,
                   f.display_unit AS unit, f.label AS label, f.statement_type AS statement_type,
                   f.statement_priority AS priority, f.filing_id AS filing_id, f.filing_year AS filing_year,
                   f.cells AS cells, f.chunk_ids AS chunk_ids, f.xbrl_concept AS concept,
                   f.is_per_share AS is_per_share, collect(DISTINCT dim.name) AS dimensions
            """,
            metric_keys=analysis["metric_keys"],
            companies=analysis["companies"],
            years=analysis["years"],
            entities=dimension_entities,
        )

        # One fact per (company, metric, dimension, year): prefer the filing
        # for that same year (original report), then primary statements.
        best: dict[tuple, dict] = {}

        for row in rows:
            key = (row["company_id"], row["metric_key"], tuple(sorted(row["dimensions"])), row["period_year"])
            rank = (
                0 if row["filing_year"] == row["period_year"] else 1,
                -(row["filing_year"] or 0),
                row["priority"] if row["priority"] is not None else 9,
            )
            if key not in best or rank < best[key]["_rank"]:
                best[key] = {**row, "_rank": rank}

        series: dict[tuple, list[dict]] = defaultdict(list)
        for key, row in best.items():
            series[key[:3]].append(row)

        facts = []
        metric_order = {k: i for i, k in enumerate(analysis["metric_keys"])}

        for key in sorted(series, key=lambda k: (metric_order.get(k[1], 99), k[0], k[2])):
            rows_sorted = sorted(series[key], key=lambda r: -r["period_year"])
            if not analysis["years"]:
                rows_sorted = rows_sorted[:max_years]
            for row in rows_sorted:
                row.pop("_rank", None)
                dims = f" [{', '.join(row['dimensions'])}]" if row["dimensions"] else ""
                row["path"] = (
                    f"{row['company']} -[REPORTED]-> Fact({row['metric']}{dims} FY{row['period_year']} = "
                    f"{row['raw']} {row['unit'] or ''}) -[FROM_CELL]-> {row['cells'][0] if row['cells'] else '?'} "
                    f"-[EVIDENCED_BY]-> {row['chunk_ids'][0] if row['chunk_ids'] else '?'}"
                )
                facts.append(row)

        return facts

    @staticmethod
    def align_facts(facts: list[dict]) -> dict:
        """
        {metric: {company: {year: raw}}} for peer comparison.
        """

        aligned: dict = defaultdict(lambda: defaultdict(dict))
        for fact in facts:
            name = fact["metric"] + (f" [{', '.join(fact['dimensions'])}]" if fact["dimensions"] else "")
            aligned[name][fact["company_id"]][fact["period_year"]] = f"{fact['raw']} {fact['unit'] or ''}".strip()
        return {m: dict(c) for m, c in aligned.items()}

    # ---------------- relations ----------------

    def relations(self, analysis: dict) -> list[dict]:

        companies = analysis["companies"] or list(COMPANY_INFO)
        intents = set(analysis["intents"])
        org_keys = [e["key"] for e in analysis["entities"] if e["label"] == "Organization"]
        results: list[dict] = []

        if "competitors" in intents:
            results += self._run(
                """
                MATCH (c:Company)-[r:COMPETES_WITH]->(o)
                WHERE c.key IN $companies OR o.key IN $companies OR o.key IN $orgs
                RETURN 'COMPETES_WITH' AS relation, c.name AS source, coalesce(o.name, o.key) AS target,
                       r.context AS context, r.fiscal_years AS fiscal_years, r.chunk_ids AS chunk_ids,
                       r.evidence AS evidence
                ORDER BY source, target
                """,
                companies=companies, orgs=org_keys,
            )

        # A metric question that merely mentions "acquisition" (e.g.
        # "payments for acquisition of property") is not about M&A.
        relation_question = not analysis["metric_keys"]

        if "acquisitions" in intents and relation_question:
            # Only stated acquisitions. "What subsidiaries has X acquired?"
            # also lands here: the acquired subsidiaries, not all subsidiaries.
            results += self._run(
                """
                MATCH (c:Company)-[r:ACQUIRED]->(s:Subsidiary) WHERE c.key IN $companies
                RETURN 'ACQUIRED' AS relation, c.name AS source, s.name AS target,
                       trim(coalesce(r.date, '') + CASE WHEN r.consideration IS NULL THEN '' ELSE ', ' + r.consideration END)
                           AS context,
                       r.legal_name AS legal_name, r.fiscal_years AS fiscal_years, r.chunk_ids AS chunk_ids,
                       r.evidence AS evidence, r.confidence AS confidence
                ORDER BY source, r.date
                """,
                companies=companies,
            )

        elif "subsidiaries" in intents and relation_question:
            results += self._run(
                """
                MATCH (s:Subsidiary)-[r:SUBSIDIARY_OF]->(c:Company) WHERE c.key IN $companies
                RETURN 'SUBSIDIARY_OF' AS relation, s.name AS source, c.name AS target,
                       r.confidence + ': ' + r.basis AS context, r.fiscal_years AS fiscal_years,
                       r.chunk_ids AS chunk_ids, r.evidence AS evidence, r.confidence AS confidence
                ORDER BY target, CASE r.confidence WHEN 'stated' THEN 0 WHEN 'derived' THEN 1 ELSE 2 END, source
                """,
                companies=companies,
            )

        if "investments" in intents and relation_question:
            results += self._run(
                """
                MATCH (c:Company)-[r:INVESTS_IN]->(o) WHERE c.key IN $companies
                RETURN 'INVESTS_IN' AS relation, c.name AS source, o.name AS target, null AS context,
                       r.fiscal_years AS fiscal_years, r.chunk_ids AS chunk_ids, r.evidence AS evidence
                """,
                companies=companies,
            )

        # Peer edges only when the question asks about peers; a plain
        # comparison ("Apple vs Microsoft net income") needs facts, not PEER_OF.
        if "peers" in intents:
            results += self._run(
                """
                MATCH (c:Company)-[r:PEER_OF]->(p:Company) WHERE c.key IN $companies
                RETURN 'PEER_OF' AS relation, c.name AS source, p.name AS target, r.basis AS context,
                       null AS fiscal_years, [] AS chunk_ids, null AS evidence
                """,
                companies=companies,
            )

        if "segments" in intents and not analysis["metric_keys"]:
            results += self._run(
                """
                MATCH (c:Company)-[r:HAS_SEGMENT|HAS_PRODUCT]->(e) WHERE c.key IN $companies
                RETURN type(r) AS relation, c.name AS source, e.name AS target, e.member AS context,
                       null AS fiscal_years, [] AS chunk_ids, null AS evidence
                ORDER BY source, relation, target
                """,
                companies=companies,
            )

        # One row per (relation, source, target); contexts and evidence merged.
        merged: dict[tuple, dict] = {}

        for row in results:
            key = (row["relation"], row["source"], row["target"])
            entry = merged.setdefault(key, {**row, "contexts": [], "chunk_ids": []})
            if row.get("context") and row["context"] not in entry["contexts"]:
                entry["contexts"].append(row["context"])
            for chunk_id in row.get("chunk_ids") or []:
                if chunk_id not in entry["chunk_ids"]:
                    entry["chunk_ids"].append(chunk_id)

        merged_rows = list(merged.values())

        for row in merged_rows:
            row["context"] = "; ".join(row["contexts"]) or None
            row["path"] = f"{row['source']} -[{row['relation']}]-> {row['target']}" + (
                f"  ({row['context']})" if row["context"] else ""
            )

        return merged_rows

    # ---------------- risks ----------------

    def risks(self, question: str, analysis: dict, limit: int = 8) -> list[dict]:

        if "risks" not in analysis["intents"]:
            return []

        q = normalize_question(question)
        company_words = {a for aliases in COMPANY_ALIASES.values() for a in aliases}
        terms = [
            t for t in re.findall(r"[a-z][a-z\-]+", q)
            if t not in STOP_WORDS and t not in company_words and t not in ("risk", "risks")
        ]

        topics = [
            topic for topic, keys in RISK_TOPICS.items()
            if any(k.strip() in f" {q} " for k in keys)
        ]

        companies = analysis["companies"] or list(COMPANY_INFO)

        # Full-text relevance of each risk to the question terms.
        text_scores: dict[str, float] = {}
        if terms:
            lucene = " OR ".join(re.sub(r"[^a-z\-]", "", t) for t in terms)
            for row in self._run(
                """
                CALL db.index.fulltext.queryNodes('risk_text', $lucene) YIELD node, score
                WHERE node.company_id IN $companies
                RETURN node.key AS risk_key, score
                """,
                lucene=lucene, companies=companies,
            ):
                text_scores[row["risk_key"]] = row["score"]

        if topics:
            # Focused: ONLY risks tagged with the asked topic. Risks whose
            # TITLE names the topic rank above those that only mention it.
            rows = self._run(
                """
                MATCH (r:Risk)-[a:ABOUT_TOPIC]->(t:RiskTopic)
                WHERE t.key IN $topics AND r.company_id IN $companies
                WITH r, max(CASE WHEN a.in_title THEN 1 ELSE 0 END) AS in_title
                OPTIONAL MATCH (r)-[:ABOUT_TOPIC]->(all:RiskTopic)
                OPTIONAL MATCH (r)-[:DESCRIBED_IN]->(ch:Chunk)
                RETURN r.key AS risk_key, r.company_id AS company_id, r.title AS title,
                       r.category AS category, r.fiscal_years AS fiscal_years, in_title,
                       collect(DISTINCT all.name) AS topics, collect(DISTINCT ch.key) AS chunk_ids
                """,
                topics=topics, companies=companies,
            )
            for row in rows:
                row["score"] = 2.0 * row["in_title"] + text_scores.get(row["risk_key"], 0.0)

        elif text_scores:
            # No known topic: rank by full-text relevance alone.
            rows = self._run(
                """
                MATCH (r:Risk) WHERE r.key IN $keys
                OPTIONAL MATCH (r)-[:ABOUT_TOPIC]->(t:RiskTopic)
                OPTIONAL MATCH (r)-[:DESCRIBED_IN]->(ch:Chunk)
                RETURN r.key AS risk_key, r.company_id AS company_id, r.title AS title,
                       r.category AS category, r.fiscal_years AS fiscal_years, 0 AS in_title,
                       collect(DISTINCT t.name) AS topics, collect(DISTINCT ch.key) AS chunk_ids
                """,
                keys=list(text_scores),
            )
            for row in rows:
                row["score"] = text_scores[row["risk_key"]]

        else:
            rows = []

        ranked = sorted(rows, key=lambda r: -r["score"])

        # Keep each company represented when several are asked about.
        per_company: dict[str, list] = defaultdict(list)
        for row in ranked:
            per_company[row["company_id"]].append(row)

        balanced = []
        while len(balanced) < limit and any(per_company.values()):
            for company in list(per_company):
                if per_company[company] and len(balanced) < limit:
                    balanced.append(per_company[company].pop(0))

        for row in balanced:
            # Say how strong the match is so answers do not overstate:
            # a dedicated risk factor vs. a passing mention in its text.
            row["match"] = (
                "topic in risk title" if row.get("in_title")
                else "topic mentioned in risk description" if topics
                else "text match"
            )
            row["path"] = f"{row['company_id']} -[HAS_RISK]-> Risk({row['title'][:90]})  [{row['match']}]"

        return balanced

    # ---------------- local neighbourhood ----------------

    def neighbourhood_chunks(self, analysis: dict, limit: int = 20) -> list[dict]:
        """
        2-hop local search around named entities:
            entity <-[:MENTIONS]- chunk
            entity <-[:FOR_*]- fact -[:EVIDENCED_BY]-> chunk
        """

        keys = [e["key"] for e in analysis["entities"]]

        if not keys:
            return []

        return self._run(
            """
            MATCH (e) WHERE e.key IN $keys
            CALL {
                WITH e MATCH (e)<-[:MENTIONS]-(ch:Chunk) RETURN ch, 'mentions ' + e.name AS reason
                UNION
                WITH e MATCH (e)<-[:FOR_SEGMENT|FOR_PRODUCT|FOR_GEOGRAPHY]-(:Fact)-[:EVIDENCED_BY]->(ch:Chunk)
                RETURN ch, 'reports facts for ' + e.name AS reason
            }
            WITH ch, collect(DISTINCT reason) AS reasons
            WHERE size($companies) = 0 OR ch.company_id IN $companies
            RETURN ch.key AS chunk_id, reasons, size(reasons) AS weight
            ORDER BY weight DESC, ch.fiscal_year DESC
            LIMIT $limit
            """,
            keys=keys, companies=analysis["companies"], limit=limit,
        )

    # ---------------- main entry points ----------------

    def retrieve(self, question: str, analysis: dict | None = None) -> dict:
        """
        Full graph context for a question.

        Cached per question (the graph is read-only while retrieving);
        the cache is bypassed when a custom analysis is passed.
        """

        cache = self.__dict__.setdefault("_context_cache", {})

        if analysis is None and question in cache:
            return copy.deepcopy(cache[question])

        use_cache = analysis is None
        analysis = analysis or self.analyze(question)

        facts = self.metric_facts(analysis)
        relations = self.relations(analysis)
        risks = self.risks(question, analysis)
        neighbourhood = self.neighbourhood_chunks(analysis) if not facts else []

        context = {
            "analysis": {k: v for k, v in analysis.items() if k != "entities"}
                        | {"entities": [f"{e['label']}:{e['name']}" for e in analysis["entities"]]},
            "facts": facts,
            "aligned": self.align_facts(facts),
            "relations": relations,
            "risks": risks,
            "neighbourhood": neighbourhood,
            "paths": [f["path"] for f in facts] + [r["path"] for r in relations] + [r["path"] for r in risks],
        }

        if use_cache:
            if len(cache) >= 1024:
                cache.clear()
            cache[question] = copy.deepcopy(context)

        return context

    def search(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        context: dict | None = None,
        **filters,
    ) -> list[dict]:
        """
        Ranked evidence chunks in the FAISS/BM25 result format, for RRF.
        Accepts the same filters (company, year, chunk_type, item).
        """

        context = context or self.retrieve(question)

        ordered: list[tuple[str, str]] = []

        def add(chunk_id: str | None, reason: str) -> None:
            if chunk_id and chunk_id not in {c for c, _ in ordered}:
                ordered.append((chunk_id, reason))

        # 1. evidence for metric facts: primary statements first
        fact_chunks = [(cid, f["path"]) for f in context["facts"] for cid in (f["chunk_ids"] or [])]
        if fact_chunks:
            info = {
                r["chunk_id"]: r for r in self._run(
                    "MATCH (c:Chunk) WHERE c.key IN $ids RETURN c.key AS chunk_id, c.statement_type AS st",
                    ids=list({cid for cid, _ in fact_chunks}),
                )
            }
            fact_chunks.sort(key=lambda x: STATEMENT_PRIORITY.get((info.get(x[0]) or {}).get("st"), 5))
            # round-robin across facts so every company/year gets its best chunk early
            for chunk_id, reason in fact_chunks:
                add(chunk_id, reason)

        for risk in context["risks"]:
            for chunk_id in risk["chunk_ids"]:
                add(chunk_id, risk["path"])

        for relation in context["relations"]:
            for chunk_id in relation.get("chunk_ids") or []:
                add(chunk_id, relation["path"])

        for row in context["neighbourhood"]:
            add(row["chunk_id"], "; ".join(row["reasons"]))

        if not ordered:
            return []

        rows = self._run(
            """
            MATCH (c:Chunk) WHERE c.key IN $ids
            RETURN c.key AS chunk_id, c.company_id AS company_id, c.fiscal_year AS fiscal_year,
                   c.chunk_type AS chunk_type, c.item AS item, c.section AS section,
                   c.statement_type AS statement_type, c.table_id AS table_id, c.table_title AS table_title,
                   c.pages AS pages, c.content AS content
            """,
            ids=[c for c, _ in ordered],
        )
        by_id = {r["chunk_id"]: r for r in rows}

        # ---- filters (same semantics as FAISS / BM25) ----
        def as_set(value):
            if value is None:
                return None
            return set(value) if isinstance(value, (list, tuple, set)) else {value}

        companies = as_set(filters.get("company") or filters.get("company_id"))
        years = as_set(filters.get("year") or filters.get("fiscal_year"))
        chunk_types = as_set(filters.get("chunk_type"))
        items = as_set(filters.get("item"))

        results = []

        for chunk_id, reason in ordered:

            row = by_id.get(chunk_id)
            if row is None:
                continue
            if companies and row["company_id"] not in {str(c).lower() for c in companies}:
                continue
            if years and row["fiscal_year"] not in {int(y) for y in years}:
                continue
            if chunk_types and row["chunk_type"] not in chunk_types:
                continue
            if items and row["item"] not in items:
                continue

            results.append(
                {
                    "rank": len(results) + 1,
                    "score": round(1.0 / (len(results) + 1), 4),
                    **row,
                    "company": COMPANY_INFO.get(row["company_id"], {}).get("name"),
                    "graph_evidence": reason,
                }
            )

            if len(results) >= top_k:
                break

        return results


# ============================================================
# CLI
# ============================================================

def print_context(question: str, context: dict, chunks: list[dict]) -> None:

    print(f"\nQ: {question}")
    a = context["analysis"]
    print(f"   companies={a['companies']} years={a['years']} metrics={a['metric_phrases']} "
          f"entities={a['entities']} intents={a['intents']}")

    if context["facts"]:
        print("   Graph facts:")
        for fact in context["facts"][:8]:
            print(f"     {fact['path']}")
    if context["relations"]:
        print("   Relations:")
        for rel in context["relations"][:8]:
            print(f"     {rel['path']}")
    if context["risks"]:
        print("   Risks:")
        for risk in context["risks"][:6]:
            print(f"     {risk['path']}  topics={risk['topics'][:3]}")
    if chunks:
        print("   Evidence chunks:")
        for c in chunks[:5]:
            print(f"     {c['rank']}. {c['chunk_id']:<28} {(c.get('table_title') or c.get('section') or '')[:50]}")


TEST_QUESTIONS = [
    "Compare Apple and Microsoft net income in 2025",
    "What was Apple's iPhone revenue in 2025?",
    "How much did Amazon spend on property and equipment in 2024?",
    "Who are Microsoft's competitors?",
    "What subsidiaries has Microsoft acquired?",
    "What are Microsoft's subsidiaries?",
    "Which companies did Amazon acquire?",
    "What cybersecurity risks does Microsoft describe?",
    "What AI risks do Apple and Amazon disclose?",
    "What was AWS operating income in 2025?",
]


def main():

    parser = argparse.ArgumentParser(description="FinSage graph retriever")
    parser.add_argument("--query")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if not args.query:
        args.test = True

    retriever = GraphRetriever.load()

    try:
        questions = [args.query] if args.query else []
        if args.test:
            questions += TEST_QUESTIONS

        for question in questions:
            context = retriever.retrieve(question)
            chunks = retriever.search(question, args.top_k, context=context)
            print_context(question, context, chunks)

            if context["aligned"] and len(context["analysis"]["companies"]) > 1:
                print("   Aligned for comparison:", context["aligned"])
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
