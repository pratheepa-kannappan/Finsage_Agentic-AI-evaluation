"""
FinSage - End-to-End Evaluation (POC: evaluation layer, before the agentic layer)

Purpose
-------
Measure the COMPLETE question-answering system exactly as a user runs it:

    end_to_end_evaluation.py
             |
             v
    generation/answer_generation.py  (FinSageAnswerer.answer - reused, not re-implemented)
             |
    retrieve + rerank -> numerical reasoning -> evidence pack -> LLM -> guards -> numeric verifier
             |
             v
    FinSageAnswer (answer, decision, verification, evidence pack, citations, timings)
             |
             v
    scoring against GOLD values taken from the filing cells (never from FinSage itself)

Benchmark (fixed)
-----------------
1. data/evaluation/benchmark.json (45 questions, built by build_benchmark.py; gold
   values are the filing table cells):
     single_numeric, table_specific, cross_company, year_comparison,
     graph_entity (Neo4j), qualitative (risk / competition)
     splits: tuning (20) | heldout_v1 (15) | heldout_v2 (10, blind)
2. E2E_QUESTIONS below (12 questions, split "e2e"):
     calculation  - margins / growth / differences; the EXPECTED value is computed
                    here with plain arithmetic from the benchmark's gold cells, so
                    the calculation engine is checked, not trusted
     unsupported  - companies or years outside the corpus; must be INSUFFICIENT

Scoring (per question)
----------------------
answer correct
    numeric      every gold value appears in the answer (unit-aware, within the
                 precision the answer states, at most 0.5% off); a change question
                 must also state the right direction
    calculation  the expected result appears (percent: within the stated
                 precision, at most max(2% relative, 0.05 pp) off)
    text         gold keywords present (all if <= 2, else at least half; entity
                 aliases such as "One Medical" = "1Life Healthcare") and >= 1 citation
    unsupported  decision INSUFFICIENT and no figure stated
evidence recall      the gold fact / calculation / keyword is in the evidence pack
citations            valid (all ids exist) and supporting (a cited F#/C#/E# carries
                     the gold value / result / keyword); exact gold cell reported too
hallucinated answer  a stated number the verifier marks MISMATCH that is NOT a gold
                     value, a number outside the allowed list, or any figure for an
                     unsupported question (a MISMATCH on a gold-correct number is
                     reported as a verifier false alarm instead)
decision quality     accuracy of ACCEPT vs FLAG answers (does the verifier's
                     decision separate right from wrong answers?)

LLM failures (rate limit, network) are NOT scored: the question is reported as
LLM_ERROR. A daily-quota error stops the run at once.

LLM replay cache: every LLM answer is stored under the hash of its exact prompt.
Each run re-executes retrieval, reasoning, verification and scoring, but an
unchanged prompt replays the stored answer (0 tokens, reproducible). So an
interrupted run resumes cheaply, and verifier / scorer changes can be
re-evaluated without calling the model again. --fresh calls the model again.
Latency = measured pipeline stages + the model's own generation time
(rate-limit waiting excluded).

Outputs
-------
    data/evaluation/end_to_end_results.json     every question + all metrics
    data/evaluation/end_to_end_report.csv       one row per question
    data/evaluation/end_to_end_report.md        tables for the thesis
    logs/end_to_end_evaluation.log              the console log
    data/evaluation/end_to_end_cache/llm_<provider>__<model>.jsonl   LLM replay cache

Run from the FinSage root (Neo4j running):

    python src/evaluation/end_to_end_evaluation.py                     # all 57, provider from .env
    python src/evaluation/end_to_end_evaluation.py --split heldout     # held-out only
    python src/evaluation/end_to_end_evaluation.py --provider offline  # no-LLM baseline
    python src/evaluation/end_to_end_evaluation.py --ids H01 E01 U01   # a few questions
    python src/evaluation/end_to_end_evaluation.py --replay-only       # re-score stored answers, 0 tokens
    python src/evaluation/end_to_end_evaluation.py --fresh             # call the model again for every question
                                                                       # (use after changing the pipeline)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
import time
from datetime import datetime
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
for sub in ("reasoning", "generation"):
    sys.path.insert(0, str(SRC_DIR / sub))

from numeric_verifier import extract_numbers  # noqa: E402

BENCHMARK_PATH = PROJECT_ROOT / "data" / "evaluation" / "benchmark.json"
OUT_DIR = PROJECT_ROOT / "data" / "evaluation"
CACHE_DIR = OUT_DIR / "end_to_end_cache"
LOG_PATH = PROJECT_ROOT / "logs" / "end_to_end_evaluation.log"

MAX_CONSECUTIVE_LLM_ERRORS = 3
INFRA_ERROR_RE = re.compile(r"ServiceUnavailable|SessionExpired|Couldn't connect to localhost:7687|"
                            r"Failed to write data to connection|ConnectionResetError")


# ============================================================
# LLM REPLAY CACHE
# ============================================================

class CachedLLM:
    """
    Wraps the real provider. A response is stored under the hash of the EXACT
    request (model + system prompt + user message + schema). Re-running the
    evaluation re-runs retrieval, reasoning, verification and scoring for real,
    but replays the LLM answer when the prompt is unchanged: zero tokens,
    identical answers (reproducible), and any retrieval / evidence change gives
    a new prompt and therefore a fresh LLM call.
    """

    def __init__(self, inner, path: Path, replay_only: bool = False, max_new: int | None = None):
        self.inner = inner
        self.replay_only = replay_only
        self.max_new = max_new          # daily cap on NEW model calls (replays are free)
        self.name = inner.name
        self.model = inner.model
        self.path = path
        self.entries = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self.entries[entry["key"]] = entry
        self.replayed = self.called = 0

    def key(self, request: dict) -> str:
        import hashlib
        blob = json.dumps([self.model, request["system"], request["user"], request["schema"]], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def generate(self, request: dict):
        from llm_client import LLMResponse

        key = self.key(request)
        if key in self.entries:
            self.replayed += 1
            e = self.entries[key]
            response = LLMResponse(e["provider"], e["model"], e["parsed"], e["raw_text"], e.get("stop_reason"),
                                   e.get("usage") or {}, e.get("latency_ms", 0))
            response.replayed = True
            return response

        if self.replay_only:
            from llm_client import LLMError
            raise LLMError("SKIPPED: not in the replay cache (--replay-only: model not called)")
        if self.max_new is not None and self.called >= self.max_new:
            from llm_client import LLMError
            raise LLMError(f"SKIPPED: daily question cap of {self.max_new} new LLM calls reached - run again tomorrow")
        response = self.inner.generate(request)          # LLMError propagates (not cached)
        self.called += 1
        entry = {"key": key, "provider": response.provider, "model": response.model, "parsed": response.parsed,
                 "raw_text": response.raw_text, "stop_reason": response.stop_reason, "usage": response.usage,
                 "latency_ms": response.latency_ms, "saved_at": datetime.now().isoformat(timespec="seconds")}
        self.entries[key] = entry
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        response.replayed = False
        return response


# ============================================================
# EXTRA END-TO-END QUESTIONS (calculations + unsupported)
# ============================================================
# Calculation inputs reference GOLD cells of benchmark.json: (question id, company, year).

E2E_QUESTIONS = [
    {"id": "E01", "category": "calculation", "question": "What was Apple's revenue growth from fiscal 2024 to fiscal 2025?",
     "calc": ("percentage_change", ("N06", "apple", 2024), ("T04", "apple", 2025))},
    {"id": "E02", "category": "calculation", "question": "What was Microsoft's operating margin in fiscal 2025?",
     "calc": ("ratio_percent", ("T17", "microsoft", 2025), ("T02", "microsoft", 2025))},
    {"id": "E03", "category": "calculation", "question": "What was Apple's net profit margin in fiscal 2025?",
     "calc": ("ratio_percent", ("T01", "apple", 2025), ("T04", "apple", 2025))},
    {"id": "E04", "category": "calculation", "question": "What was Amazon's operating margin in 2025?",
     "calc": ("ratio_percent", ("T08", "amazon", 2025), ("T09", "amazon", 2025))},
    {"id": "E05", "category": "calculation", "question": "By what percentage did Microsoft's revenue grow from fiscal 2024 to fiscal 2025?",
     "calc": ("percentage_change", ("T11", "microsoft", 2024), ("T02", "microsoft", 2025))},
    {"id": "E06", "category": "calculation", "question": "What was the percentage change in Amazon's operating income from 2024 to 2025?",
     "calc": ("percentage_change", ("N05", "amazon", 2024), ("N05", "amazon", 2025))},
    {"id": "E07", "category": "calculation", "question": "What was Apple's gross margin percentage in fiscal 2025?",
     "calc": ("ratio_percent", ("H07", "apple", 2025), ("T04", "apple", 2025))},
    {"id": "E08", "category": "calculation", "question": "By how much did Microsoft's net income increase from fiscal 2024 to fiscal 2025?",
     "calc": ("difference", ("N07", "microsoft", 2024), ("N07", "microsoft", 2025))},
    {"id": "U01", "category": "unsupported", "question": "What was Tesla's revenue in 2025?"},
    {"id": "U02", "category": "unsupported", "question": "What was Alphabet's net income in 2025?"},
    {"id": "U03", "category": "unsupported", "question": "What was Apple's revenue in fiscal 2015?"},
    {"id": "U04", "category": "unsupported", "question": "What was Nvidia's data center revenue in fiscal 2025?"},
]

# Same entity, different names (filing legal name vs. common name).
ENTITY_ALIASES = {
    "1life healthcare": ["1life healthcare", "one medical", "1life"],
    "mgm holdings": ["mgm holdings", "mgm"],
    "nuance communications": ["nuance communications", "nuance"],
    "activision blizzard": ["activision blizzard", "activision"],
}

UP_RE = re.compile(r"\b(?:increas\w*|grew|grow\w*|rose|rise\w*|higher|up)\b", re.I)
DOWN_RE = re.compile(r"\b(?:decreas\w*|declin\w*|fell|fall\w*|drop\w*|lower|down)\b", re.I)
SCALES = (1, 10 ** 3, 10 ** 6, 10 ** 9)


# ============================================================
# LOGGING (console + file)
# ============================================================

class Log:

    def __init__(self, path: Path, quiet: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8")
        self.quiet = quiet

    def __call__(self, text: str = "", console: bool = True) -> None:
        self.file.write(text + "\n")
        self.file.flush()
        if console and not self.quiet:
            print(text, flush=True)

    def close(self) -> None:
        self.file.close()


# ============================================================
# BENCHMARK
# ============================================================

def gold_value(questions_by_id: dict, ref: tuple) -> Decimal:
    qid, company, year = ref
    for req in questions_by_id[qid]["gold"]["requirements"]:
        if req["company"] == company and req["period_year"] == year:
            return Decimal(str(req["source"]["value_scaled"]))
    raise KeyError(f"No gold value for {ref}")


def load_benchmark() -> list[dict]:
    """Benchmark questions + E2E questions, normalized to one schema."""

    data = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in data["questions"]}
    items = []

    for q in data["questions"]:
        gold = q["gold"]
        item = {"id": q["id"], "split": q["split"], "subset": q["subset"], "category": q["category"],
                "question": q["question"]}
        if gold["type"] == "numeric":
            item["type"] = "numeric"
            item["expected"] = [
                {"company": r["company"], "year": r["period_year"], "raw": r["answers"][0],
                 "value": Decimal(str(r["source"]["value_scaled"])),
                 "cell": f"T{r['source']['table_id']}:R{r['source']['row']}C{r['source']['column']}",
                 "filing": f"{r['company']}-{r['source']['filing']}-10k",
                 "label": r["source"]["label"]}
                for r in gold["requirements"]
            ]
        else:
            item["type"] = "text"
            item["company"] = gold["text"]["company"]
            item["keywords"] = gold["text"]["keywords"]
        items.append(item)

    for q in E2E_QUESTIONS:
        item = {"id": q["id"], "split": "e2e", "subset": f"e2e_{q['category']}", "category": q["category"],
                "question": q["question"]}
        if q["category"] == "unsupported":
            item["type"] = "unsupported"
        else:
            op, a_ref, b_ref = q["calc"]
            a, b = gold_value(by_id, a_ref), gold_value(by_id, b_ref)
            if op == "percentage_change":
                value, kind = (b - a) / abs(a) * 100, "percent"
            elif op == "ratio_percent":
                value, kind = a / b * 100, "percent"
            else:  # difference
                value, kind = b - a, "money"
            item["type"] = "calculation"
            item["calc"] = {"operation": op, "value": value, "kind": kind,
                            "inputs": [list(a_ref) + [str(a)], list(b_ref) + [str(b)]],
                            "company": a_ref[1]}
        items.append(item)

    return items


# ============================================================
# NUMBER MATCHING
# ============================================================

def money_match(n, gold: Decimal) -> bool:
    """Answer number equals a gold amount (USD or per share), in any scale, within stated precision."""

    if n.kind not in ("money", "plain", "per_share"):
        return False
    gold = abs(gold)
    candidates = [abs(n.value) * n.scale] if n.explicit_scale else [abs(n.value) * s for s in SCALES]
    for candidate in candidates:
        unit = n.scale if n.explicit_scale else (candidate / abs(n.value) if n.value else 1)
        tolerance = Decimal("0.5") * Decimal(10) ** -n.decimals * unit
        if gold:
            tolerance = min(tolerance, gold * Decimal("0.005"))      # at most 0.5% off
        if abs(candidate - gold) <= max(tolerance, Decimal("1e-9")):
            return True
    return False


def percent_match(n, gold: Decimal) -> bool:
    if n.kind != "percent":
        return False
    tolerance = max(Decimal("0.5") * Decimal(10) ** -n.decimals, Decimal("0.005"))
    tolerance = min(tolerance, max(abs(gold) * Decimal("0.02"), Decimal("0.05")))
    return abs(abs(n.value) - abs(gold)) <= tolerance


def value_match(n, gold: Decimal, kind: str) -> bool:
    return percent_match(n, gold) if kind == "percent" else money_match(n, gold)


def fact_base_value(fact: dict) -> Decimal | None:
    raw = re.sub(r"[,$()\s]", "", str(fact.get("value") or ""))
    try:
        value = Decimal(raw)
    except Exception:
        return None
    unit = (fact.get("unit") or "").lower()
    scale = 10 ** 9 if "billion" in unit else 10 ** 6 if "million" in unit else 10 ** 3 if "thousand" in unit else 1
    return abs(value) * scale


def fact_matches(fact: dict, req: dict) -> bool:
    base = fact_base_value(fact)
    return (base is not None and fact.get("company_id") == req["company"] and fact.get("period_year") == req["year"]
            and abs(base - abs(req["value"])) <= max(abs(req["value"]) * Decimal("0.00001"), Decimal("0.005")))


def keyword_hit(text: str, keyword: str) -> bool:
    low = " " + text.lower().replace("’", "'") + " "
    for form in ENTITY_ALIASES.get(keyword.strip(), [keyword.strip()]):
        pattern = rf"\b{re.escape(form)}\b" if len(form) <= 3 else rf"\b{re.escape(form)}"
        if re.search(pattern, low):
            return True
    return False


# ============================================================
# DISPLAY
# ============================================================

def show_amount(value: Decimal, raw: str | None = None) -> str:
    a = abs(value)
    if a >= 10 ** 6:
        text = f"${a / 10 ** 9:,.3f}B"
        return f"{text} ({raw} USD millions)" if raw else text
    return f"${a:,.2f} per share"


def expected_text(item: dict) -> str:
    if item["type"] == "numeric":
        return "; ".join(f"{e['company']} FY{e['year']} {e['label']} = {show_amount(e['value'], e['raw'])}"
                         for e in item["expected"])
    if item["type"] == "calculation":
        c = item["calc"]
        return f"{c['value']:.2f}%" if c["kind"] == "percent" else show_amount(c["value"])
    if item["type"] == "text":
        return f"{item['company']} text mentioning: {', '.join(k.strip() for k in item['keywords'])}"
    return "INSUFFICIENT"


# ============================================================
# SCORING ONE ANSWER
# ============================================================

def score(item: dict, result) -> dict:

    draft = result.draft
    pack = result.pack
    numbers = extract_numbers(draft)
    cited = list(dict.fromkeys(re.findall(r"\[([FCE]\d+)\]", draft) + list(result.llm.parsed.get("citations", []))))
    cited_items = [pack.source_of(c) for c in cited]
    citations_valid = bool(cited) and all(x is not None for x in cited_items)
    claims = result.verification.claims
    mismatch = [c for c in claims if c.status == "MISMATCH"]
    unverified = [c for c in claims if c.status == "UNVERIFIED"]
    outside_allowed = any("outside the allowed list" in i for i in result.issues)
    insufficient = result.decision == "INSUFFICIENT"

    # A MISMATCH on a number that equals a gold value is a verifier false alarm, not a
    # hallucination: the evaluation does not trust the verifier it is evaluating.
    gold = ([(e["value"], "money") for e in item.get("expected", [])]
            + ([(item["calc"]["value"], item["calc"]["kind"])] if item["type"] == "calculation" else []))
    values = [e["value"] for e in item.get("expected", [])]
    for i, a in enumerate(values):                       # gaps / changes between gold values
        for b in values[i + 1:]:
            gold.append((abs(a - b), "money"))
            for x, y in ((a, b), (b, a)):
                if y:
                    gold.append(((x - y) / abs(y) * 100, "percent"))
    false_alarms = [c for c in mismatch if any(value_match(c.claim.number, v, k) for v, k in gold)]
    real_mismatch = [c for c in mismatch if c not in false_alarms]

    rec = {
        "answer_correct": False, "reason": "", "matched": [], "evidence_recall": None,
        "citations": cited, "citation_valid": citations_valid if item["type"] != "unsupported" else None,
        "citation_supporting": None, "exact_gold_cell": None,
        "hallucinated": bool(real_mismatch) or outside_allowed,
        "hallucinated_numbers": [c.claim.number.text for c in real_mismatch],
        "verifier_false_alarms": [c.claim.number.text for c in false_alarms],
        "unverified_numbers": len(unverified),
    }

    if item["type"] == "numeric":
        missing = []
        for req in item["expected"]:
            hit = next((n for n in numbers if money_match(n, req["value"])), None)
            if hit:
                rec["matched"].append(hit.text)
            else:
                missing.append(f"{req['company']} FY{req['year']} {show_amount(req['value'])}")
        direction_ok = True
        if item["category"] == "year_comparison" and not missing:
            new, old = sorted(item["expected"], key=lambda e: e["year"])[::-1][:2]
            want = UP_RE if new["value"] > old["value"] else DOWN_RE
            direction_ok = bool(want.search(draft))
        rec["answer_correct"] = not missing and direction_ok and not insufficient
        rec["reason"] = ("missing " + "; ".join(missing)) if missing else ("" if direction_ok else "wrong or missing direction")
        if insufficient and not missing:
            rec["reason"] = "answered INSUFFICIENT"
        elif insufficient:
            rec["reason"] = "rejected an answerable question (INSUFFICIENT)"

        rec["evidence_recall"] = all(any(fact_matches(f, req) for f in pack.facts) for req in item["expected"])
        cited_facts = [x for x in cited_items if x and x["id"].startswith("F")]
        rec["citation_supporting"] = all(any(fact_matches(f, req) for f in cited_facts) for req in item["expected"])
        rec["exact_gold_cell"] = all(any(f["cell"] == req["cell"] and f["filing"] == req["filing"] for f in cited_facts)
                                     for req in item["expected"])

    elif item["type"] == "calculation":
        c = item["calc"]
        hit = next((n for n in numbers if value_match(n, c["value"], c["kind"])), None)
        rec["matched"] = [hit.text] if hit else []
        rec["answer_correct"] = bool(hit) and not insufficient
        rec["reason"] = "" if rec["answer_correct"] else (
            "rejected an answerable question (INSUFFICIENT)" if insufficient else f"expected {expected_text(item)} not stated")

        def calc_hits(calcs):
            return any(any(value_match(n, c["value"], c["kind"]) for n in extract_numbers(x["display"])) for x in calcs)

        rec["evidence_recall"] = calc_hits(pack.calculations)
        rec["citation_supporting"] = calc_hits([x for x in cited_items if x and x["id"].startswith("C")])

    elif item["type"] == "text":
        keywords = item["keywords"]
        found = [k.strip() for k in keywords if keyword_hit(draft, k)]
        need = len(keywords) if len(keywords) <= 2 else math.ceil(len(keywords) / 2)
        rec["matched"] = found
        rec["answer_correct"] = len(found) >= need and bool(cited) and not insufficient
        rec["reason"] = "" if rec["answer_correct"] else (
            "answered INSUFFICIENT" if insufficient else
            "no citation" if not cited else f"keywords {len(found)}/{len(keywords)} (need {need})")
        rec["evidence_recall"] = any(keyword_hit(p.get("text", "") + " " + (p.get("title") or ""), k)
                                     for p in pack.passages for k in keywords)
        rec["citation_supporting"] = any(
            x and any(keyword_hit((x.get("text") or "") + " " + (x.get("title") or "") + " " + str(x.get("metric") or ""), k)
                      for k in keywords)
            for x in cited_items)

    else:  # unsupported
        stated = [n.text for n in numbers]
        rec["matched"] = stated
        rec["answer_correct"] = insufficient and not stated
        rec["hallucinated"] = bool(stated) or rec["hallucinated"]
        rec["reason"] = "" if rec["answer_correct"] else (
            f"stated figures for an unsupported question: {stated}" if stated else f"decision {result.decision}, expected INSUFFICIENT")

    if rec["citation_valid"] is not None and rec["citation_supporting"] is not None:
        rec["citation_correct"] = bool(rec["citation_valid"] and rec["citation_supporting"])
    else:
        rec["citation_correct"] = None
    return rec


def run_one(answerer, item: dict) -> dict:
    """Answer one question with the real pipeline and score it."""

    started = time.perf_counter()
    try:
        result = answerer.answer(item["question"])
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        if INFRA_ERROR_RE.search(message):               # Neo4j / network down: not the system's answer
            return {**base_record(item), "status": "INFRA_ERROR", "error": message.splitlines()[0][:200],
                    "latency_s": round(time.perf_counter() - started, 2)}
        # any other pipeline failure counts as a wrong answer
        return {**base_record(item), "status": "PIPELINE_ERROR", "error": message,
                "answer_correct": False, "reason": "pipeline error", "latency_s": round(time.perf_counter() - started, 2)}

    if result.generation_fallback:                   # LLM unavailable: do not score, retry next run
        error = "; ".join(result.issues[:1])
        skipped = re.search(r"SKIPPED: (.*?)\); template answer used", error)
        return {**base_record(item), "status": "SKIPPED" if skipped else "LLM_ERROR",
                "error": skipped.group(1) if skipped else error,
                "latency_s": round(time.perf_counter() - started, 2)}

    # Latency = pipeline stages measured now + the model's own generation time
    # (excludes rate-limit waiting; for a replayed answer, the original call's time).
    timings = dict(result.timings_ms)
    timings["generation"] = result.llm.latency_ms          # None for answers migrated without timing
    rec = {**base_record(item), "status": "OK", **score(item, result)}
    rec.update({
        "generated": result.draft,
        "decision": result.decision,
        "verification": result.verification.overall_status,
        "claim_counts": result.verification.counts,
        "issues": result.issues,
        "latency_s": None if None in timings.values() else round(sum(timings.values()) / 1000, 2),
        "timings_ms": timings,
        "llm": {"provider": result.llm.provider, "model": result.llm.model, "usage": result.llm.usage,
                "replayed": getattr(result.llm, "replayed", False)},
        "pack": {"intent": result.pack.intent, "facts": len(result.pack.facts),
                 "calculations": len(result.pack.calculations), "passages": len(result.pack.passages),
                 "gaps": result.pack.gaps[:3]},
    })
    return rec


def base_record(item: dict) -> dict:
    return {"id": item["id"], "split": item["split"], "subset": item["subset"], "category": item["category"],
            "type": item["type"], "question": item["question"], "expected": expected_text(item)}


# ============================================================
# METRICS
# ============================================================

def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def rate(records: list[dict], key: str) -> dict:
    values = [r[key] for r in records if r.get(key) is not None]
    k, n = sum(bool(v) for v in values), len(values)
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": [round(low, 3), round(high, 3)]}


def compute_metrics(records: list[dict]) -> dict:

    scored = [r for r in records if r["status"] in ("OK", "PIPELINE_ERROR")]
    ok = [r for r in scored if r["status"] == "OK"]
    numeric = [r for r in scored if r["type"] == "numeric"]
    calc = [r for r in scored if r["type"] == "calculation"]
    text = [r for r in scored if r["type"] == "text"]
    unsupported = [r for r in scored if r["type"] == "unsupported"]
    answerable = [r for r in ok if r["type"] != "unsupported"]
    latencies = [r["latency_s"] for r in ok if r.get("latency_s") is not None]

    decisions = {}
    for r in ok:
        d = decisions.setdefault(r["decision"], {"n": 0, "correct": 0})
        d["n"] += 1
        d["correct"] += bool(r["answer_correct"])

    verification = {}
    for r in ok:
        verification[r["verification"]] = verification.get(r["verification"], 0) + 1
    claims = {"VERIFIED": 0, "MISMATCH": 0, "UNVERIFIED": 0}
    for r in ok:
        for key in claims:
            claims[key] += r.get("claim_counts", {}).get(key, 0)

    stages = {}
    for r in ok:
        for stage, ms in (r.get("timings_ms") or {}).items():
            if ms is not None:
                stages.setdefault(stage, []).append(ms / 1000)

    return {
        "total_questions": len(records),
        "scored": len(scored),
        "llm_errors": sum(r["status"] == "LLM_ERROR" for r in records),
        "skipped": sum(r["status"] == "SKIPPED" for r in records),
        "infra_errors": sum(r["status"] == "INFRA_ERROR" for r in records),
        "pipeline_errors": sum(r["status"] == "PIPELINE_ERROR" for r in records),
        "answer_accuracy": rate(scored, "answer_correct"),
        "numeric_accuracy": rate(numeric, "answer_correct"),
        "calculation_accuracy": rate(calc, "answer_correct"),
        "text_accuracy": rate(text, "answer_correct"),
        "evidence_recall": rate([r for r in answerable], "evidence_recall"),
        "citation_validity": rate(answerable, "citation_valid"),
        "citation_correctness": rate(answerable, "citation_correct"),
        "exact_gold_cell_cited": rate([r for r in answerable if r["type"] == "numeric"], "exact_gold_cell"),
        "hallucinated_answers": rate(ok, "hallucinated"),
        "verifier_false_alarm_answers": sum(bool(r.get("verifier_false_alarms")) for r in ok),
        "accepted_but_wrong": sum(r["decision"] == "ACCEPT" and not r["answer_correct"] for r in ok),
        "answers_with_unverified_numbers": sum(r.get("unverified_numbers", 0) > 0 for r in ok),
        "false_rejections": sum(r["decision"] == "INSUFFICIENT" for r in answerable),
        "unsupported": {"n": len(unsupported), "correctly_rejected": sum(bool(r["answer_correct"]) for r in unsupported),
                        "rejection_accuracy": (sum(bool(r["answer_correct"]) for r in unsupported) / len(unsupported))
                        if unsupported else None},
        "decisions": decisions,
        "verification_status": verification,
        "numeric_claims": claims,
        "claim_verified_rate": (claims["VERIFIED"] / sum(claims.values())) if sum(claims.values()) else None,
        "latency_s": {"mean": round(statistics.mean(latencies), 2) if latencies else None,
                      "p50": round(statistics.median(latencies), 2) if latencies else None,
                      "p95": round(sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)], 2) if latencies else None,
                      "by_stage_mean": {k: round(statistics.mean(v), 2) for k, v in stages.items()}},
    }


def group_metrics(records: list[dict], key) -> dict:
    groups = {}
    for r in records:
        groups.setdefault(key(r), []).append(r)
    out = {}
    for name, items in sorted(groups.items()):
        scored = [r for r in items if r["status"] in ("OK", "PIPELINE_ERROR")]
        out[name] = {
            "n": len(scored),
            "accuracy": rate(scored, "answer_correct"),
            "evidence_recall": rate([r for r in scored if r["type"] != "unsupported"], "evidence_recall"),
            "citation_correctness": rate([r for r in scored if r["type"] != "unsupported"], "citation_correct"),
            "hallucinated": sum(bool(r.get("hallucinated")) for r in scored),
        }
    return out


def split_group(r: dict) -> str:
    return "heldout" if r["split"] == "heldout" else r["split"]


# ============================================================
# REPORTING
# ============================================================

def pct(m: dict) -> str:
    if not m or m.get("rate") is None:
        return "n/a"
    return f"{100 * m['rate']:.2f}%  ({m['k']}/{m['n']}, 95% CI {100 * m['ci95'][0]:.0f}-{100 * m['ci95'][1]:.0f}%)"


def log_question(log: Log, index: int, rec: dict) -> None:
    log(f"\nQuestion {index:02d}  [{rec['id']} | {rec['subset']} | {rec['category']}]")
    log(f"Q           : {rec['question']}")
    log(f"Expected    : {rec['expected']}")
    if rec["status"] != "OK":
        log(f"Status      : {rec['status']} - {rec.get('error', '')}")
        return
    generated = ", ".join(rec["matched"]) if rec["matched"] else "-"
    if rec["type"] == "unsupported" and rec["decision"] == "INSUFFICIENT" and not rec["matched"]:
        generated = "INSUFFICIENT"
    log(f"Generated   : {generated}")
    answer = rec["generated"].replace("\n", " ")
    log(f"Answer text : {answer[:300]}{'...' if len(answer) > 300 else ''}")
    log(f"Answer      : {'CORRECT' if rec['answer_correct'] else 'INCORRECT'}" + (f"  ({rec['reason']})" if rec["reason"] else ""))
    log(f"Verification: {rec['verification']} {rec['claim_counts']}   Decision: {rec['decision']}")
    cite = "n/a" if rec["citation_correct"] is None else ("correct" if rec["citation_correct"] else
                                                          ("invalid id" if not rec["citation_valid"] else "not supporting"))
    log(f"Citations   : {', '.join(rec['citations']) or '-'}  ({cite})   evidence recall: {rec['evidence_recall']}")
    if rec["hallucinated"]:
        log(f"HALLUCINATED: {rec.get('hallucinated_numbers') or [i for i in rec.get('issues', []) if 'allowed' in i]}")
    if rec.get("verifier_false_alarms"):
        log(f"Verifier    : false alarm on {rec['verifier_false_alarms']} (number equals the gold value)")
    log(f"Latency     : {rec['latency_s']:.1f} s" if rec.get("latency_s") is not None else "Latency     : n/a (migrated answer)")
    if rec.get("llm", {}).get("replayed"):
        log("LLM         : replayed from cache (same prompt, no tokens used)")


def log_summary(log: Log, metrics: dict, by_split: dict, by_category: dict, meta: dict) -> None:
    m = metrics
    u = m["unsupported"]
    log("\n" + "=" * 72)
    log("FinSage End-to-End Evaluation")
    log("=" * 72)
    log(f"Provider / model       : {meta['provider']} / {meta['model']}")
    log(f"Total questions        : {m['total_questions']}  (scored {m['scored']}, skipped {m['skipped']}, "
        f"LLM errors {m['llm_errors']}, "
        f"infrastructure errors {m['infra_errors']}, pipeline errors {m['pipeline_errors']})")
    log(f"Correct answers        : {m['answer_accuracy']['k']}")
    log(f"Answer accuracy        : {pct(m['answer_accuracy'])}")
    log(f"Numeric accuracy       : {pct(m['numeric_accuracy'])}")
    log(f"Calculation accuracy   : {pct(m['calculation_accuracy'])}")
    log(f"Text / graph accuracy  : {pct(m['text_accuracy'])}")
    log(f"Evidence recall        : {pct(m['evidence_recall'])}")
    log(f"Citation validity      : {pct(m['citation_validity'])}")
    log(f"Citation correctness   : {pct(m['citation_correctness'])}")
    log(f"Exact gold cell cited  : {pct(m['exact_gold_cell_cited'])}")
    log(f"Hallucinated answers   : {m['hallucinated_answers']['k']} of {m['hallucinated_answers']['n']}")
    log(f"Unverified numbers     : {m['answers_with_unverified_numbers']} answers")
    log(f"Verifier false alarms  : {m['verifier_false_alarm_answers']} answers (MISMATCH on a gold-correct number)")
    log(f"Accepted but wrong     : {m['accepted_but_wrong']} answers (decision ACCEPT, answer incorrect)")
    log(f"Numeric claims         : {m['numeric_claims']}  verified rate "
        f"{(100 * m['claim_verified_rate']):.1f}%" if m["claim_verified_rate"] is not None else "Numeric claims         : none")
    log(f"Insufficient questions : {u['n']}")
    log(f"Correctly rejected     : {u['correctly_rejected']}")
    log(f"Rejection accuracy     : {(100 * u['rejection_accuracy']):.2f}%" if u["rejection_accuracy"] is not None else
        "Rejection accuracy     : n/a")
    log(f"False rejections       : {m['false_rejections']} answerable questions answered INSUFFICIENT")
    for decision, d in sorted(m["decisions"].items()):
        log(f"Decision {decision:<13} : {d['n']} answers, {d['correct']} correct "
            f"({100 * d['correct'] / d['n']:.0f}%)")
    lat = m["latency_s"]
    log(f"Average latency        : {lat['mean']} s   (p50 {lat['p50']} s, p95 {lat['p95']} s)")
    log(f"Latency by stage (mean): {lat['by_stage_mean']}")

    for title, groups in (("By split", by_split), ("By category", by_category)):
        log(f"\n{title}:")
        log(f"  {'group':<16}{'n':>4}  {'accuracy':>9}  {'evidence':>9}  {'citation':>9}  {'halluc.':>7}")
        for name, g in groups.items():
            def r(x):
                return f"{100 * x['rate']:.1f}%" if x and x.get("rate") is not None else "n/a"
            log(f"  {name:<16}{g['n']:>4}  {r(g['accuracy']):>9}  {r(g['evidence_recall']):>9}  "
                f"{r(g['citation_correctness']):>9}  {g['hallucinated']:>7}")


def write_outputs(records: list[dict], metrics: dict, by_split: dict, by_category: dict, meta: dict) -> None:

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "metrics": metrics, "by_split": by_split, "by_category": by_category, "questions": records}
    (OUT_DIR / "end_to_end_results.json").write_text(json.dumps(payload, indent=2, default=str, ensure_ascii=False),
                                                     encoding="utf-8")

    columns = ["id", "split", "subset", "category", "type", "question", "expected", "matched", "answer_correct",
               "reason", "decision", "verification", "hallucinated", "unverified_numbers", "citation_valid",
               "citation_correct", "exact_gold_cell", "evidence_recall", "latency_s", "status", "generated"]
    with (OUT_DIR / "end_to_end_report.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow({**r, "matched": "; ".join(r.get("matched") or [])})

    m = metrics

    def cell(x):
        return f"{100 * x['rate']:.1f}% ({x['k']}/{x['n']})" if x and x.get("rate") is not None else "n/a"

    lines = [
        "# FinSage end-to-end evaluation", "",
        f"Run: {meta['finished_at']} | provider `{meta['provider']}` | model `{meta['model']}` | "
        f"questions {m['total_questions']} (scored {m['scored']})", "",
        "Gold answers are filing table cells (benchmark.json); calculation targets are computed from those",
        "cells in the evaluator. **Report the held-out rows**: tuning questions were used during development.", "",
        "| Metric | Value |", "|---|---|",
        f"| Answer accuracy | {cell(m['answer_accuracy'])} |",
        f"| Numeric accuracy | {cell(m['numeric_accuracy'])} |",
        f"| Calculation accuracy | {cell(m['calculation_accuracy'])} |",
        f"| Text / graph accuracy | {cell(m['text_accuracy'])} |",
        f"| Evidence recall | {cell(m['evidence_recall'])} |",
        f"| Citation correctness | {cell(m['citation_correctness'])} |",
        f"| Exact gold cell cited | {cell(m['exact_gold_cell_cited'])} |",
        f"| Hallucinated answers | {m['hallucinated_answers']['k']} / {m['hallucinated_answers']['n']} |",
        f"| Verifier false alarms | {m['verifier_false_alarm_answers']} |",
        f"| Accepted but wrong | {m['accepted_but_wrong']} |",
        f"| Unsupported correctly rejected | {m['unsupported']['correctly_rejected']} / {m['unsupported']['n']} |",
        f"| False rejections | {m['false_rejections']} |",
        f"| Mean latency | {m['latency_s']['mean']} s (p95 {m['latency_s']['p95']} s) |", "",
    ]
    for title, groups in (("By split", by_split), ("By category", by_category)):
        lines += [f"## {title}", "", "| Group | n | Accuracy | Evidence recall | Citation correct | Hallucinated |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {name} | {g['n']} | {cell(g['accuracy'])} | {cell(g['evidence_recall'])} | "
                  f"{cell(g['citation_correctness'])} | {g['hallucinated']} |" for name, g in groups.items()]
        lines.append("")
    lines += ["## Decision quality", "", "| Decision | Answers | Correct |", "|---|---|---|"]
    lines += [f"| {k} | {d['n']} | {d['correct']} |" for k, d in sorted(m["decisions"].items())]
    failures = [r for r in records if r["status"] != "OK" or not r.get("answer_correct")]
    lines += ["", "## Incorrect or failed questions", ""]
    lines += [f"- **{r['id']}** ({r['category']}) {r['question']} - {r.get('reason') or r['status']}" for r in failures] or ["- none"]
    (OUT_DIR / "end_to_end_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Keep one copy per provider so baseline (offline) and LLM runs can be compared.
    import shutil
    for name in ("end_to_end_results.json", "end_to_end_report.csv", "end_to_end_report.md"):
        stem, ext = name.rsplit(".", 1)
        shutil.copyfile(OUT_DIR / name, OUT_DIR / f"{stem}_{meta['provider']}.{ext}")


# ============================================================
# MAIN
# ============================================================

def llm_cache_path(provider: str, model: str) -> Path:
    return CACHE_DIR / f"llm_{provider}__{re.sub(r'[^A-Za-z0-9_.-]+', '_', model)}.jsonl"


def main():

    parser = argparse.ArgumentParser(description="FinSage end-to-end evaluation")
    parser.add_argument("--provider", choices=["groq", "ollama", "claude", "offline"],
                        help="default: FINSAGE_LLM_PROVIDER from .env")
    parser.add_argument("--split", choices=["all", "tuning", "heldout", "e2e"], default="all")
    parser.add_argument("--ids", nargs="+", help="evaluate only these question ids")
    parser.add_argument("--limit", type=int, help="evaluate only the first N selected questions")
    parser.add_argument("--fresh", action="store_true", help="ignore the LLM replay cache and call the model again")
    parser.add_argument("--replay-only", action="store_true",
                        help="never call the model: score only questions whose answer is in the replay cache")
    parser.add_argument("--max-new", type=int,
                        help="at most N new LLM calls this run (cached answers replay free); "
                             "default FINSAGE_EVAL_MAX_NEW from .env, 0 = no cap")
    parser.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between LLM calls (rate limits)")
    parser.add_argument("--quiet", action="store_true", help="only print the summary (the log file has everything)")
    args = parser.parse_args()

    items = load_benchmark()
    if args.split != "all":
        items = [i for i in items if split_group(i) == args.split]
    if args.ids:
        wanted = {x.upper() for x in args.ids}
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("No questions selected.")

    log = Log(LOG_PATH, quiet=args.quiet)
    from answer_generation import FinSageAnswerer

    answerer = FinSageAnswerer.load(args.provider)
    provider, model = answerer.llm.name, answerer.llm.model
    cached_llm = None
    if provider != "offline":                       # the template provider is free and deterministic
        cpath = llm_cache_path(provider, model)
        if args.fresh and cpath.exists():
            cpath.rename(cpath.with_suffix(f".{datetime.now():%Y%m%d-%H%M%S}.bak"))
        max_new = args.max_new if args.max_new is not None else int(os.environ.get("FINSAGE_EVAL_MAX_NEW") or 0)
        cached_llm = answerer.llm = CachedLLM(answerer.llm, cpath, replay_only=args.replay_only,
                                              max_new=max_new or None)

    started_at = datetime.now().isoformat(timespec="seconds")
    log(f"FinSage end-to-end evaluation | {started_at} | provider {provider} | model {model} | "
        f"{len(items)} questions | split {args.split}")
    if cached_llm:
        log(f"LLM replay cache: {cached_llm.path.relative_to(PROJECT_ROOT)} ({len(cached_llm.entries)} stored answers; "
            "unchanged prompts are replayed, new prompts call the model)")
        if cached_llm.max_new:
            log(f"Daily cap: at most {cached_llm.max_new} new LLM calls this run; the rest are skipped until the next run")

    records = []
    consecutive_llm_errors = 0
    stop_reason = None
    try:
        for index, item in enumerate(items, start=1):
            calls_before = cached_llm.called if cached_llm else 0
            rec = run_one(answerer, item)
            records.append(rec)
            log_question(log, index, rec)
            if args.sleep and cached_llm and cached_llm.called > calls_before:
                time.sleep(args.sleep)

            consecutive_llm_errors = consecutive_llm_errors + 1 if rec["status"] == "LLM_ERROR" else 0
            daily = rec["status"] == "LLM_ERROR" and "daily limit" in (rec.get("error") or "")
            if rec["status"] == "INFRA_ERROR":
                stop_reason = rec["error"]
                log(f"\n[STOP] Infrastructure failure: {rec['error']}\n       Start Neo4j and run the same command again.")
                for rest in items[index:]:
                    records.append({**base_record(rest), "status": "INFRA_ERROR", "error": "not run (stopped early)"})
                break
            if not args.replay_only and (daily or consecutive_llm_errors >= MAX_CONSECUTIVE_LLM_ERRORS):
                stop_reason = rec.get("error")
                log(f"\n[STOP] {rec.get('error')}\n       Run the same command later: answers already received are "
                    "replayed from the cache, so only the remaining questions use tokens.")
                for rest in items[index:]:
                    records.append({**base_record(rest), "status": "LLM_ERROR", "error": "not run (stopped early)"})
                break
    finally:
        answerer.close()

    meta = {"provider": provider, "model": model, "started_at": started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"), "split": args.split,
            "benchmark": str(BENCHMARK_PATH.relative_to(PROJECT_ROOT)), "questions": len(items),
            "llm_calls": cached_llm.called if cached_llm else None,
            "llm_replayed": cached_llm.replayed if cached_llm else None, "stopped_early": stop_reason}
    metrics = compute_metrics(records)
    by_split = group_metrics(records, key=lambda r: r["subset"] if r["split"] != "e2e" else "e2e_" + r["category"])
    by_category = group_metrics(records, key=lambda r: r["category"])
    log_summary(log, metrics, by_split, by_category, meta)
    if cached_llm:
        log(f"LLM calls this run      : {cached_llm.called} new, {cached_llm.replayed} replayed from cache")
        if metrics["skipped"]:
            log(f"Skipped (cap / no cache): {metrics['skipped']} questions - run the same command again to continue")
    if stop_reason:
        log(f"INCOMPLETE RUN          : {metrics['llm_errors'] + metrics['infra_errors']} questions not scored "
            "- rerun later to complete")
    write_outputs(records, metrics, by_split, by_category, meta)
    log(f"\nSaved: data/evaluation/end_to_end_results.json | end_to_end_report.csv | end_to_end_report.md | "
        f"{LOG_PATH.relative_to(PROJECT_ROOT)}")
    log.close()


if __name__ == "__main__":
    main()
