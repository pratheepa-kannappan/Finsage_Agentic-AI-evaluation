"""
FinSage - Post-Generation Numeric Verifier (POC Phase 10: "Deterministic
Post-Generation Numeric Verification Layer")

Purpose
-------
Check every number an LLM writes against the authoritative evidence, with
cell-level provenance, and label it VERIFIED / MISMATCH / UNVERIFIED.

    LLM answer
        |
    1. extract     numbers with their surface form ("$416.2 billion", "6.43%", "(82,999)")
    2. normalize   currency/scale/percent -> canonical value, unit, stated precision
    3. associate   each number with a claim context: company, metric, fiscal year,
                   claim type (raw fact | change | comparison | ratio/margin)
    4. evidence    RAW     -> the authoritative fact (company + metric + period + unit)
                   DERIVED -> source facts recomputed by calculation_engine
                              (via numerical_reasoning), never looked up as text
    5. compare     precision-aware tolerance, scale-error and direction checks
        |
    VERIFIED   value agrees (exactly or within the precision the answer stated)
    MISMATCH   evidence exists and disagrees (value, scale x1000, or direction)
    UNVERIFIED no authoritative fact/calculation could be associated

The verifier never searches "the number anywhere": a value is only
accepted for the claim context it appears in (company + metric + year),
or as an exact value of a fact already in the answer's evidence set for
that company and year.

Inputs
------
    answer    the generated text
    context   numerical_reasoning.ReasoningResult (facts + calculations used to
              generate the answer); optional: if missing, `question` is reasoned
              about to build it
    graph     the Neo4j graph (through NumericalReasoner) for claims the context
              does not cover

Output: VerificationReport
    claims          one standard record per number: status, verification_type
                    (raw | derived | context_value | none), operation, company,
                    metric, period, normalized value + unit, authoritative value,
                    difference, reason, source (filing, table cell, chunk, fact id;
                    for derived claims the formula and every input with its cell)
    overall_status  VERIFIED (all verified) | UNVERIFIED (no mismatch, some numbers
                    without evidence) | MISMATCH (any number disagrees)
    verdict         pipeline gate: PASS | WARN | FAIL (same three cases)
    annotated       the answer with [✓] / [✗ truth] / [?] after each number
    policy          the precision / sign policy applied (PrecisionPolicy)
    to_dict(), print_report()

Mismatch reasons are specific: value differs, scale error (million vs
billion), sign error, wrong direction, and - by locating where the stated
value really comes from in the graph - metric mismatch, period mismatch or
company mismatch ("281,724 is Microsoft's revenue, not its net income").

Regeneration on MISMATCH is intentionally NOT done here (added later), so
"answer without verification" and "answer with verification" can be compared.

Run from the FinSage root (Neo4j running):

    python src/reasoning/numeric_verifier.py --test
    python src/reasoning/numeric_verifier.py --question "What was Apple's revenue growth from 2024 to 2025?" \
        --answer "Apple's revenue rose from $391.0 billion in FY2024 to $416.2 billion in FY2025, up 6.43%."
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field, replace
from decimal import Decimal
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "graph"))
sys.path.insert(0, str(SRC_DIR / "reasoning"))

from calculation_engine import format_number, parse_amount  # noqa: E402
from numerical_reasoning import NumericalReasoner, ReasoningResult  # noqa: E402


# ============================================================
# SETTINGS
# ============================================================

SCALE_WORDS = {
    "trillion": 10 ** 12, "tn": 10 ** 12, "t": 10 ** 12,
    "billion": 10 ** 9, "bn": 10 ** 9, "b": 10 ** 9,
    "million": 10 ** 6, "mn": 10 ** 6, "mm": 10 ** 6, "m": 10 ** 6,
    "thousand": 10 ** 3, "k": 10 ** 3,
}

COMPANY_ALIASES = {
    "apple": ["apple", "aapl"],
    "microsoft": ["microsoft", "msft"],
    "amazon": ["amazon", "amzn", "aws", "amazon web services"],
}

MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"

UP_WORDS = r"\b(?:increase[ds]?|increasing|grew|grow(?:s|n|th)?|rose|rise[sn]?|up|higher|gain(?:ed)?|improv\w*|expand\w*)\b"
DOWN_WORDS = r"\b(?:decrease[ds]?|decreasing|declin\w*|fell|fall(?:s|en)?|drop(?:ped|s)?|down|lower|shr[ai]nk\w*|contract\w*)\b"
CHANGE_WORDS = UP_WORDS + "|" + DOWN_WORDS + r"|\bchange[ds]?\b|\byoy\b|\byear[- ]over[- ]year\b"
# Generic words that do not identify a metric (for related-row matching).
METRIC_STOPWORDS = {"total", "other", "from", "with", "fiscal", "year", "years", "amount", "value", "reported"}

# A figure in brackets right after a fiscal year: "fiscal 2024 ($391.035 billion)".
YEAR_THEN_BRACKET = r"\b(?:fy\s?|fiscal (?:year )?)?((?:19|20)\d{2})\s*\(\s*\$?\s*$"
STANDALONE_GAP = r"\s*(?:higher|lower|more|less|greater|larger|smaller)\b"
GAP_WORDS = r"\b(?:more than|less than|higher than|lower than|above|below|ahead of|behind|exceed\w*|gap|difference)\b"
RATIO_WORDS = r"\b(?:margin|as a (?:percent|percentage|share) of|share of|of (?:total |net )?(?:revenue|net sales|sales)|tax rate|return on|ratio)\b"
APPROX_WORDS = r"\b(?:about|approximately|approx\.?|around|roughly|nearly|almost|close to|~)\s*$"

@dataclass(frozen=True)
class PrecisionPolicy:
    """
    Explicit tolerance policy (reported with every verification).

    A stated number is accepted when

        |claim - truth| <= max( half a unit of the LAST STATED DIGIT x (2 if hedged),
                                floor )

        "$281.7 billion"   -> +/- 0.05 billion (50 USD millions)
        "$281.724 billion" -> +/- 0.0005 billion (0.5 USD millions)
        "6.4%"             -> +/- 0.05 percentage points
        "about $281.7 billion" (hedged: about / approximately / around ...) -> +/- 0.1 billion

    floor: money  = 0.001% of the authoritative value (absorbs unit
                    conversions; far below any reporting rounding)
           percent = 0.01 percentage points (a recomputed 6.4255% may be
                    written 6.43%, 6.430% or 6.429%)

    Sign policy: when the authoritative value is NEGATIVE (outflows shown in
    parentheses, e.g. capex "(82,999)"), the claim may state it with or
    without a sign ("$82.999 billion", "($82.999 billion)"). A positive
    authoritative value must be stated positive.
    """

    hedge_multiplier: Decimal = Decimal(2)
    money_relative_floor: Decimal = Decimal("0.00001")
    percent_floor: Decimal = Decimal("0.01")

    def describe(self) -> dict:
        return {
            "rule": "accept if |claim - truth| <= max(0.5 x last stated digit (x2 if hedged), floor)",
            "money_floor_relative": str(self.money_relative_floor),
            "percent_floor_points": str(self.percent_floor),
            "hedge_multiplier": str(self.hedge_multiplier),
            "sign": "negative authoritative values (parentheses) may be stated with or without sign",
        }


POLICY = PrecisionPolicy()
MIN_RELATIVE_TOLERANCE = POLICY.money_relative_floor
MIN_PERCENT_TOLERANCE = POLICY.percent_floor


# ============================================================
# 1-2. EXTRACTION + NORMALIZATION
# ============================================================

NUMBER_RE = re.compile(r"(?<![\w.:/])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\w:]|\.\d)")


@dataclass
class Number:
    """One number found in the answer, normalized."""

    text: str                 # surface form, e.g. "$416.2 billion"
    start: int
    end: int
    value: Decimal            # number as written (416.2)
    kind: str                 # money | percent | points | per_share | ratio | plain
    scale: int = 1            # from the scale word (10**9 for "billion")
    decimals: int = 0         # stated precision
    negative: bool = False
    approximate: bool = False
    explicit_scale: bool = False

    @property
    def base_value(self) -> Decimal:
        """Value in base units (USD) for money; the number itself otherwise."""
        v = self.value * self.scale if self.kind in ("money", "plain") else self.value
        return -v if self.negative else v

    def precision(self, assumed_scale: int = 1) -> Decimal:
        """Half a unit of the last stated digit, in base units."""
        scale = self.scale if self.explicit_scale else assumed_scale
        unit = scale if self.kind in ("money", "plain") else 1
        return Decimal("0.5") * Decimal(10) ** -self.decimals * unit


def _skip(text: str, start: int, end: int, raw: str) -> bool:
    """Years, dates, IDs, citations and section numbers are not financial claims."""

    before, after = text[max(0, start - 14):start].lower(), text[end:end + 6].lower()

    if re.search(r"\[[^\]]*$", text[:start]) and "]" in text[end:end + 200]:
        return True                                         # inside [source: ...]
    if re.search(r"(?:item|note|part|exhibit|form|section|page|cell|t)\s*$", before):
        return True
    if re.search(MONTHS + r"\s*(?:\d{1,2},?\s*)?$", before):
        return True                                         # March 4, 2022 / March 2022
    if "," not in raw and "." not in raw and re.fullmatch(r"(?:19|20)\d{2}", raw):
        if not re.match(r"\s*(?:%|percent|billion|million|thousand|bn|mn)", after) and not before.rstrip().endswith("$"):
            return True                                     # a year
    if re.match(r"-k\b|-q\b", after):
        return True                                         # 10-K
    return False


def extract_numbers(text: str) -> list[Number]:
    """Stage 1+2: find financial numbers and normalize their form."""

    numbers: list[Number] = []

    for m in NUMBER_RE.finditer(text):

        raw = m.group(1)
        start, end = m.start(1), m.end(1)

        if _skip(text, start, end, raw):
            continue

        before = text[max(0, start - 30):start]
        after = text[end:end + 40]

        currency = re.search(r"(?:\$|usd|us\$)\s*\(?\s*$", before, re.I) is not None
        negative = bool(re.search(r"(?:\(|-|−)\s*\$?\s*$", before)) and not re.search(r"\w-\s*$", before) \
            and not re.search(YEAR_THEN_BRACKET, before, re.I) \
            and not re.search(r"(?:millions?|billions?|thousands?|%|\d)\s*\(\s*\$?\s*$", before, re.I)
        # ^ "fiscal 2024 ($391.0 billion)" and "10,178 USD millions ($10.178 billion)" are asides, not negatives

        scale_match = re.match(r"\s*(trillion|billion|million|thousand|bn|mn|mm|tn|[btmk])\b", after, re.I)
        # "25,126 USD millions": the currency and scale follow the figure (evidence-pack style)
        usd_after = re.match(r"\s*(?:usd|us\$|dollars)\s+(trillion|billion|million|thousand)s?\b", after, re.I)
        pct_match = re.match(r"\s*(%|percent\b)", after, re.I)
        points_match = re.match(r"\s*(?:percentage[- ]points?|pp\b|ppts?\b|points?\b)", after, re.I)
        bps_match = re.match(r"\s*(?:basis points|bps)\b", after, re.I)
        per_share = re.match(r"\s*(?:(?:usd|dollars)\s*)?per (?:diluted |basic )?share", after, re.I)
        ratio_x = re.match(r"\s*x\b|x\b", text[end:end + 2])

        value = parse_amount(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        surface_end = end

        if bps_match:
            kind, value, decimals = "points", value / 100, decimals + 2
            surface_end += bps_match.end()
        elif points_match:
            kind = "points"
            surface_end += points_match.end()
        elif pct_match:
            kind = "percent"
            surface_end += pct_match.end()
        elif per_share:
            kind = "per_share"
            surface_end += per_share.end()
        elif ratio_x:
            kind = "ratio"
            surface_end += ratio_x.end()
        elif currency or scale_match or usd_after:
            kind = "money"
        else:
            kind = "plain"

        scale = 1
        explicit = False
        if (scale_match or usd_after) and kind in ("money", "plain"):
            unit_match = scale_match or usd_after
            scale = SCALE_WORDS[unit_match.group(1).lower()]
            explicit = True
            surface_end += unit_match.end()
            kind = "money"

        surface_start = start - (len(before) - len(re.sub(r"(?:\$|usd|us\$)\s*\(?\s*$", "", before, flags=re.I))) if currency else start

        numbers.append(Number(
            text=text[surface_start:surface_end].strip(),
            start=surface_start, end=surface_end, value=value, kind=kind, scale=scale,
            decimals=decimals, negative=negative, explicit_scale=explicit,
            approximate=bool(re.search(APPROX_WORDS, text[max(0, surface_start - 20):surface_start], re.I)),
        ))

    return numbers


# ============================================================
# 3. CLAIM CONTEXT
# ============================================================

def split_sentences(text: str) -> list[tuple[int, str]]:
    """(offset, sentence) pairs; decimals and abbreviations are not split."""
    parts, offset = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z(\"])|\n+", text):
        parts.append((offset, text[offset:m.start()]))
        offset = m.end()
    parts.append((offset, text[offset:]))
    return [(o, s) for o, s in parts if s.strip()]


def _positions(pattern: str, text: str) -> list[tuple[int, str]]:
    return [(m.start(), m.group(0)) for m in re.finditer(pattern, text, re.I)]


@dataclass
class Claim:
    number: Number
    sentence: str
    company: str | None
    year: int | None
    metric_keys: list[str]
    metric_phrase: str | None
    claim_type: str           # raw | change | gap | ratio | per_share
    direction: str | None     # increase | decrease | None


# ============================================================
# RESULT TYPES
# ============================================================

VERIFICATION_TYPES = {"raw_fact": "raw", "recomputed": "derived", "context_value": "context_value", "none": "none"}


@dataclass
class ClaimVerification:
    claim: Claim
    status: str                    # VERIFIED | MISMATCH | UNVERIFIED
    method: str                    # raw_fact | context_value | recomputed | none
    llm_value: str
    authoritative_value: str | None = None
    difference: str | None = None
    reason: str = ""
    provenance: dict = field(default_factory=dict)     # filing, cell, chunk, fact (raw) / formula, inputs (derived)
    normalized_value: str | None = None                # LLM value in the authoritative unit
    unit: str | None = None
    operation: str | None = None                       # derived claims: percentage_change, compare, margin ...
    truth: dict = field(default_factory=dict)          # authoritative company / metric / period

    @property
    def verification_type(self) -> str:
        return VERIFICATION_TYPES.get(self.method, self.method)

    def to_dict(self) -> dict:
        """
        Standard, auditable record for every number in the answer.
        """

        c = self.claim
        return {
            "text": c.number.text,
            "sentence": c.sentence.strip(),
            "status": self.status,
            "verification_type": self.verification_type,
            "claim_type": c.claim_type,
            "operation": self.operation,
            "company": c.company,
            "metric": c.metric_phrase,
            "period": f"FY{c.year}" if c.year else None,
            "normalized_value": self.normalized_value,
            "unit": self.unit,
            "llm_value": self.llm_value,
            "authoritative_value": self.authoritative_value,
            "authoritative": self.truth or None,
            "difference": self.difference,
            "reason": self.reason,
            "source": self.provenance or None,
        }


@dataclass
class VerificationReport:
    answer: str
    claims: list[ClaimVerification]
    numbers_expected: bool = False      # the question needed a lookup / calculation

    @property
    def counts(self) -> dict:
        return {s: sum(1 for c in self.claims if c.status == s) for s in ("VERIFIED", "MISMATCH", "UNVERIFIED")}

    @property
    def overall_status(self) -> str:
        """
        MISMATCH           at least one number disagrees with authoritative evidence
        UNVERIFIED         no mismatch, but some numbers could not be verified
        VERIFIED           every financial number was verified (at least one)
        NO_NUMERIC_CLAIMS  the answer contains no financial number to verify
                           (never reported as VERIFIED: nothing was checked)
        """

        if not self.claims:
            return "NO_NUMERIC_CLAIMS"

        counts = self.counts
        if counts["MISMATCH"]:
            return "MISMATCH"
        if counts["UNVERIFIED"]:
            return "UNVERIFIED"
        return "VERIFIED"

    @property
    def verdict(self) -> str:
        """
        Pipeline gate: PASS (verified) | WARN (unverified, or no numbers where
        the question expected them) | FAIL (mismatch). A qualitative answer
        without numbers passes.
        """
        status = self.overall_status
        if status == "NO_NUMERIC_CLAIMS":
            return "WARN" if self.numbers_expected else "PASS"
        return {"VERIFIED": "PASS", "UNVERIFIED": "WARN", "MISMATCH": "FAIL"}[status]

    @property
    def annotated(self) -> str:
        marks = {"VERIFIED": "✓", "MISMATCH": "✗", "UNVERIFIED": "?"}
        out, last = [], 0
        for cv in sorted(self.claims, key=lambda c: c.claim.number.start):
            n = cv.claim.number
            out.append(self.answer[last:n.end])
            note = f" {cv.authoritative_value}" if cv.status == "MISMATCH" and cv.authoritative_value else ""
            out.append(f" [{marks[cv.status]}{note}]")
            last = n.end
        out.append(self.answer[last:])
        return "".join(out)

    def to_dict(self) -> dict:
        return {
            "overall_status": self.overall_status,
            "verdict": self.verdict,
            "counts": self.counts,
            "policy": POLICY.describe(),
            "claims": [c.to_dict() for c in self.claims],
            "annotated": self.annotated,
        }

    def print_report(self) -> None:
        print("\nNUMERIC VERIFICATION")
        print("-" * 78)
        for cv in self.claims:
            c = cv.claim
            symbol = {"VERIFIED": "✓", "MISMATCH": "✗", "UNVERIFIED": "⚠"}[cv.status]
            print(f"Claim  : {c.number.text}   [{cv.verification_type}"
                  + (f": {cv.operation}" if cv.operation else "") + f"]  "
                  f"{c.company or '?'} | {c.metric_phrase or '?'} | {'FY' + str(c.year) if c.year else '?'}")
            print(f"LLM    : {cv.normalized_value or cv.llm_value}" + (f" {cv.unit}" if cv.normalized_value and cv.unit else ""))
            if cv.authoritative_value:
                print(f"Truth  : {cv.authoritative_value}" + (f"   (difference {cv.difference})" if cv.difference else ""))
            if cv.provenance:
                print("Source : " + ", ".join(f"{k}: {v}" for k, v in cv.provenance.items() if v and k != "inputs"))
                for item in cv.provenance.get("inputs") or []:
                    print(f"         input: {item}")
            print(f"Result : {symbol} {cv.status}" + (f" - {cv.reason}" if cv.reason else ""))
            print("-" * 78)
        if not self.claims:
            print("No financial number was found in the answer, so nothing was verified."
                  + ("  The question expected a figure." if self.numbers_expected else ""))
            print("-" * 78)
        print(f"Overall: {self.overall_status}   verdict: {self.verdict}   {self.counts}")
        print(f"\nAnnotated answer:\n{self.annotated}")


# ============================================================
# VERIFIER
# ============================================================

# Engine results expressed in money that a sentence may state directly.
DERIVED_MONEY_OPERATIONS = {"gross_profit", "free_cash_flow", "total", "average", "difference", "compare"}

class NumericVerifier:

    def __init__(self, reasoner: NumericalReasoner):
        self.reasoner = reasoner
        self.graph = reasoner.graph

    @classmethod
    def load(cls) -> "NumericVerifier":
        return cls(NumericalReasoner.load())

    # ---------------- stage 3: associate ----------------

    def build_claims(self, answer: str, context: ReasoningResult | None) -> list[Claim]:

        default_company = context.plan.companies[0] if context and len(context.plan.companies) == 1 else None
        default_years = context.plan.years if context else []
        claims: list[Claim] = []
        last_company = default_company

        numbers = extract_numbers(answer)

        for offset, sentence in split_sentences(answer):

            in_sentence = [n for n in numbers if offset <= n.start < offset + len(sentence)]
            if not in_sentence:
                continue

            low = sentence.lower().replace("’", "'")
            companies = sorted(
                (pos, company) for company, aliases in COMPANY_ALIASES.items()
                for alias in aliases for pos, _ in _positions(rf"\b{re.escape(alias)}\b", low)
            )
            years = [(pos, int(y[-4:]) if len(y) >= 4 else 2000 + int(y[-2:]))
                     for pos, y in _positions(r"\b(?:fy\s?|fiscal (?:year )?)?(?:19|20)\d{2}\b|\bfy\s?'?\d{2}\b", low)]
            analysis = self.graph.analyze(sentence)
            metrics = sorted(
                (pos, phrase) for phrase in analysis["metric_phrases"]
                for pos, _ in _positions(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", low)
            )

            money = [n for n in in_sentence if n.kind in ("money", "plain", "per_share")]
            pair_by_order = (
                len(money) > 1 and len(money) == len(years)
                and all(abs((n.start - offset) - p) > 15 for n in money for p, _ in years[:1])
                and years[0][0] > money[-1].start - offset
            )

            for n in in_sentence:
                pos = n.start - offset
                window_before = low[max(0, pos - 60):pos]
                window_after = low[pos:pos + 70]

                company = next((c for p, c in reversed(companies) if p < pos), None) or \
                    (companies[0][1] if companies else last_company)

                number_end = n.end - offset
                # "… $416.2 billion in FY2025": a year right after the figure wins;
                # otherwise the closest year before it, then the closest after.
                following = [y for p, y in years if 0 <= p - number_end <= 25]
                preceding = [(pos - p, y) for p, y in years if p < pos]
                # "… fiscal 2024 ($391.0 billion) to fiscal 2025 …": the figure in
                # brackets right after a year belongs to that year.
                bracketed = re.search(YEAR_THEN_BRACKET, low[:pos])

                if pair_by_order and n in money:
                    year = years[money.index(n)][1]
                elif bracketed:
                    year = int(bracketed.group(1))
                elif following:
                    year = following[0]
                elif preceding:
                    year = min(preceding)[1]
                elif years:
                    year = years[0][1]
                else:
                    year = default_years[-1] if default_years else None

                metric = next((m for p, m in reversed(metrics) if p < pos), None) or (metrics[0][1] if metrics else None)
                metric_keys = [k for k in analysis["metric_keys"]
                               if metric and metric in (self.graph.metric_info.get(k, {}).get("aliases", []) + [
                                   (self.graph.metric_info.get(k, {}).get("name") or "").lower()])] or analysis["metric_keys"]

                # "X% / X percentage points higher than <other company>": a gap between companies,
                # even right after a ratio word ("operating margin was 13.65 points higher").
                gap_after = (re.search(GAP_WORDS, window_after[:40])
                             or re.match(r"\s*(?:%|percent(?:age)?(?: points?)?|pp|points?)?" + STANDALONE_GAP,
                                         low[number_end:number_end + 30]))
                multi_company = len({c for _, c in companies}) > 1
                # "by +$X", "a difference of $X", "$X higher", "(3,352 USD million) higher",
                # "change: 13,696 USD millions (increase)": an amount of change or gap, not a level
                change_before = re.search(
                    r"\bby\s*\+?\s*$|\b(?:increase|decrease|change|gain|decline|rise|drop|difference)(?: of|:)"
                    r"\s*(?:about |approximately )?\+?\$?\s*$", window_before[-35:])
                gap_right_after = re.match(
                    r"\)?\s*(?:(?:usd|dollars)\s*)?(?:millions?|billions?|thousands?)?\)?"
                    r"(?:\s*\([^)]{0,40}\))?"                                # "($10.178 billion)" restatement
                    r"(?:" + STANDALONE_GAP + r"|\s*\((?:increase|decrease)\))",
                    low[number_end:number_end + 70])
                amount_of_change = bool(change_before or re.search(GAP_WORDS, window_after[:40]) or gap_right_after)
                if n.kind == "per_share":
                    # "a difference of 6.18 USD per share" is a gap between two EPS figures; only the
                    # words next to the figure count, so "$7.46 per share, a difference of ..." stays EPS
                    near_gap = change_before or gap_right_after or re.match(r"\s*" + GAP_WORDS, low[number_end:number_end + 25])
                    claim_type = ("gap" if multi_company else "change") if near_gap else "per_share"
                elif n.kind == "points":
                    claim_type = "gap" if gap_after and multi_company else "change"
                elif n.kind == "percent":
                    if gap_after and multi_company:
                        claim_type = "gap"
                    elif re.search(RATIO_WORDS, window_before[-40:] + window_after[:40]) and not re.search(CHANGE_WORDS, window_before[-25:]):
                        claim_type = "ratio"
                    elif (re.search(GAP_WORDS, window_after[:30] + window_before[-25:])
                          or re.match(r"\s*(?:%|percent)?" + STANDALONE_GAP, low[number_end:number_end + 25])) \
                            and len(companies) > 1:
                        claim_type = "gap"
                    else:
                        claim_type = "change"
                elif n.kind == "ratio":
                    claim_type = "ratio"
                elif amount_of_change:
                    # "$10.2 billion higher", "10,178 USD millions higher", "change: 13,696 USD millions (increase)"
                    claim_type = "gap" if multi_company else "change"
                else:
                    claim_type = "raw"

                direction = None
                if re.search(DOWN_WORDS, window_before[-50:] + window_after[:30]):
                    direction = "decrease"
                elif re.search(UP_WORDS, window_before[-50:] + window_after[:30]):
                    direction = "increase"

                claims.append(Claim(n, sentence, company, year, metric_keys, metric, claim_type, direction))

            if companies:
                last_company = companies[-1][1]

        return claims

    # ---------------- stage 4-5: evidence + compare ----------------

    def _facts_for(self, claim: Claim, context: ReasoningResult | None) -> list[dict]:
        """Authoritative facts for the claim's company + metric + year."""

        found = []
        if context:
            for f in context.facts:
                if claim.company and f["company_id"] != claim.company:
                    continue
                if claim.year and f["period_year"] != claim.year:
                    continue
                if claim.metric_keys and f["metric_key"] not in claim.metric_keys:
                    continue
                found.append(f)
        if not found and claim.company and claim.year and claim.metric_keys:
            fact = self.reasoner.fetch_fact(claim.company, claim.metric_keys, claim.year)
            if fact:
                found.append({**fact, "fact_id": fact["fact_id"], "metric_key": fact["metric_key"]})
        return found

    @staticmethod
    def _fact_value(fact: dict) -> tuple[Decimal, int, str]:
        """(base value, display scale, display unit) of a fact."""
        unit_text = fact.get("unit") or "USD"
        words = unit_text.split()
        scale = {"thousands": 10 ** 3, "millions": 10 ** 6, "billions": 10 ** 9}.get(words[-1].lower(), 1) if len(words) > 1 else 1
        return parse_amount(fact["raw"]) * scale, scale, unit_text

    @staticmethod
    def _provenance(fact: dict) -> dict:
        return {"filing": fact.get("filing_id"), "cell": (fact.get("cells") or [None])[0],
                "chunk": (fact.get("chunk_ids") or [None])[0], "fact": fact.get("fact_id")}

    @staticmethod
    def _truth(fact: dict) -> dict:
        return {"company": fact.get("company_id"), "metric": fact.get("metric"),
                "period": f"FY{fact.get('period_year')}", "value": fact.get("raw"), "unit": fact.get("unit")}

    @staticmethod
    def _difference(llm: Decimal, truth: Decimal) -> Decimal:
        """
        Sign policy: a negative authoritative value (outflow in parentheses)
        may be stated with or without its sign; a positive one must be positive.
        """
        if truth < 0:
            return abs(abs(llm) - abs(truth))
        return abs(llm - truth)

    def _llm_base(self, n: Number, scale: int) -> Decimal:
        """LLM value in base units; numbers without a scale word take the fact's display scale."""
        return n.base_value if n.explicit_scale else (-n.value if n.negative else n.value) * scale

    @staticmethod
    def _tolerance(n: Number, scale: int, truth: Decimal) -> Decimal:
        hedge = POLICY.hedge_multiplier if n.approximate else Decimal(1)
        return max(n.precision(scale) * hedge, abs(truth) * POLICY.money_relative_floor)

    def diagnose(self, claim: Claim, llm_base: Decimal, tolerance: Decimal) -> str | None:
        """
        Where does the stated value actually come from? Finds facts with this
        value and explains the mismatch:
            metric mismatch   same company + year, another metric (281,724 is revenue, not net income)
            period mismatch   same company + metric, another year  (391,035 is FY2024, not FY2025)
            company mismatch  same metric + year, another company  (281,724 is Microsoft's, not Apple's)
        """

        rows = self.graph._run(
            """
            MATCH (c:Company)-[:REPORTED]->(f:Fact)-[:OF_METRIC]->(m:Metric)
            WHERE NOT f.has_dimensions AND abs(abs(f.value_scaled) - abs($value)) <= $tolerance
            RETURN c.key AS company, m.key AS metric_key, m.name AS metric, f.period_year AS year,
                   f.raw AS raw, f.unit AS unit, f.filing_id AS filing, f.cells AS cells
            LIMIT 50
            """,
            value=float(llm_base), tolerance=float(tolerance),
        )
        if not rows:
            return None

        keys = set(claim.metric_keys)

        def describe(r):
            return f"{r['raw']} is {r['company']}'s {r['metric']} for FY{r['year']} ({r['filing']}, {(r['cells'] or ['?'])[0]})"

        for r in rows:
            if r["company"] == claim.company and r["year"] == claim.year and r["metric_key"] not in keys:
                return f"metric mismatch: {describe(r)}"
        for r in rows:
            if r["company"] == claim.company and r["metric_key"] in keys and r["year"] != claim.year:
                return f"period mismatch: {describe(r)}"
        for r in rows:
            if r["company"] != claim.company and r["metric_key"] in keys and r["year"] == claim.year:
                return f"company mismatch: {describe(r)}"
        return None

    def _compare_money(self, claim: Claim, facts: list[dict]) -> ClaimVerification:

        n = claim.number
        best = None

        for fact in facts:
            truth, scale, unit = self._fact_value(fact)
            llm = self._llm_base(n, scale)
            tol = self._tolerance(n, scale, truth)
            diff = self._difference(llm, truth)
            candidate = (diff <= tol, diff, fact, truth, scale, unit, llm, tol)
            if best is None or (candidate[0], -candidate[1]) > (best[0], -best[1]):
                best = candidate

        ok, diff, fact, truth, scale, unit, llm, tol = best
        normalized = format_number(llm / scale)
        common = dict(normalized_value=normalized, unit=unit, provenance=self._provenance(fact), truth=self._truth(fact))

        if ok:
            reason = "exact" if diff == 0 else f"within stated precision ({n.text})"
            if truth < 0:
                # Statement presentation "(82,999)" = cash outflow. Natural language
                # usually states the economic amount positively ("spent $83.0 billion").
                reason += ("; matches the statement's outflow presentation" if llm < 0
                           else "; outflow stated as a positive amount spent")
            return ClaimVerification(claim, "VERIFIED", "raw_fact", f"{normalized} {unit}", f"{fact['raw']} {unit}",
                                     reason=reason, **common)

        if truth > 0 and llm < 0 and abs(abs(llm) - truth) <= tol:
            return ClaimVerification(claim, "MISMATCH", "raw_fact", f"{normalized} {unit}", f"{fact['raw']} {unit}",
                                     difference=f"{format_number(abs(llm - truth) / scale)} {unit}",
                                     reason="sign error: the authoritative value is positive", **common)

        ratio = abs(llm) / abs(truth) if truth else None
        reason = "value differs"
        for factor, label in ((Decimal(1000), "x1000"), (Decimal("0.001"), "/1000"),
                              (Decimal(10 ** 6), "x1,000,000"), (Decimal("0.000001"), "/1,000,000")):
            if ratio and abs(ratio - factor) / factor < Decimal("0.01"):
                reason = f"scale error ({label}: e.g. million vs billion)"
                break
        else:
            diagnosis = self.diagnose(claim, llm, max(tol, abs(llm) * POLICY.money_relative_floor))
            if diagnosis:
                reason = diagnosis

        return ClaimVerification(claim, "MISMATCH", "raw_fact", f"{normalized} {unit}", f"{fact['raw']} {unit}",
                                 difference=f"{format_number(abs(abs(llm) - abs(truth)) / scale)} {unit}",
                                 reason=reason, **common)

    def _context_value_match(self, claim: Claim, context: ReasoningResult | None,
                             related_to: str | None = None) -> ClaimVerification | None:
        """
        No metric in the sentence: accept only an exact value of an evidence
        fact for the same company (and year if stated). Never a global search.

        related_to: the claim's metric phrase - then every content word of it must
        appear in the fact's metric name or row label ("property and equipment"
        = "Purchases of property and equipment"; "cost of sales" != "Total net sales").
        """

        if not context:
            return None
        phrase_words = set(re.findall(r"[a-z]{4,}", (related_to or "").lower())) - METRIC_STOPWORDS
        for fact in context.facts:
            if claim.company and fact["company_id"] != claim.company:
                continue
            if claim.year and fact["period_year"] != claim.year:
                continue
            if related_to is not None:
                fact_words = set(re.findall(r"[a-z]{4,}", f"{fact.get('metric', '')} {fact.get('label', '')}".lower()))
                if not phrase_words or not phrase_words <= fact_words:   # every metric word, not just one
                    continue
            truth, scale, unit = self._fact_value(fact)
            llm = self._llm_base(claim.number, scale)
            if self._difference(llm, truth) <= self._tolerance(claim.number, scale, truth):
                return ClaimVerification(claim, "VERIFIED", "context_value", f"{format_number(llm / scale)} {unit}",
                                         f"{fact['raw']} {unit}", reason=f"matches evidence fact '{fact['metric']}'",
                                         provenance=self._provenance(fact), normalized_value=format_number(llm / scale),
                                         unit=unit, truth=self._truth(fact))
        return None

    @staticmethod
    def _calc_provenance(r) -> dict:
        """Calculation chain: formula + every authoritative input with its cell."""
        inputs = [
            f"{o.company} {o.label} FY{o.period} = {format_number(o.value)}"
            + (f" [{o.source.get('filing_id')}, {(o.source.get('cells') or ['?'])[0]}, "
               f"{(o.source.get('chunk_ids') or ['?'])[0]}]" if o.source else "")
            for o in r.inputs
        ]
        return {"formula": r.formula, "inputs": inputs}

    def _context_calc_match(self, claim: Claim, context: ReasoningResult | None) -> ClaimVerification | None:
        """
        Derived money value with no reported fact (e.g. Amazon gross profit =
        revenue - cost of sales): accept only an exact match to a VERIFIED
        calculation of the evidence for the same company (and year if stated).
        Called after the reported-fact checks, so it never overrides a fact.
        """

        if not context or claim.number.kind not in ("money", "plain"):
            return None
        n = claim.number
        for calc in context.calculations:
            r = calc.result
            if not (calc.verified and r and r.value is not None and r.operation in DERIVED_MONEY_OPERATIONS):
                continue
            companies = {o.company for o in r.inputs if o.company}
            if claim.company and companies and claim.company not in companies:
                continue
            if claim.year and r.inputs and all(str(o.period) != str(claim.year) for o in r.inputs):
                continue
            scale = r.details.get("scale") or 1
            truth = r.value * scale
            llm = n.base_value if n.explicit_scale else n.value * scale
            tol = max(n.precision(scale), abs(truth) * POLICY.money_relative_floor)
            if abs(abs(llm) - abs(truth)) <= tol:
                unit = f"{r.unit or ''} {'millions' if scale == 10 ** 6 else ''}".strip()
                return ClaimVerification(claim, "VERIFIED", "context_calculation", n.text, r.display,
                                         reason=f"matches verified calculation '{calc.label}'",
                                         provenance=self._calc_provenance(r),
                                         normalized_value=format_number(llm / scale), unit=unit,
                                         operation=r.operation)
        return None

    def _calculations_for(self, claim: Claim, context: ReasoningResult | None) -> list:
        """Recomputed results for a derived claim: context first, then reason over the sentence."""

        results = [c.result for c in (context.calculations if context else []) if c.result and c.verified]
        if not results:
            question = claim.sentence if (claim.company and re.search(claim.company, claim.sentence, re.I)) \
                else f"{claim.company or ''} {claim.sentence}"
            recomputed = self.reasoner.reason(question)
            results = [c.result for c in recomputed.calculations if c.result and c.verified]
        return results

    def _compare_derived(self, claim: Claim, context: ReasoningResult | None) -> ClaimVerification:

        n = claim.number
        results = self._calculations_for(claim, context)

        families = {
            "change": {"percentage_change", "growth_series", "percentage_point_change", "difference", "cagr"},
            "gap": {"compare", "difference"},
            "ratio": {"margin", "share_of_total", "effective_tax_rate", "return_on_equity", "return_on_assets",
                      "current_ratio", "debt_to_equity", "ratio"},
            "per_share": {"per_share"},
        }[claim.claim_type]

        candidates = []
        for r in results:
            if r.operation not in families:
                continue
            companies = {o.company for o in r.inputs if o.company}
            if claim.company and companies and claim.company not in companies:
                continue
            if n.kind in ("percent",):
                if r.operation == "compare" and r.details.get("gap_percent") is not None:
                    candidates.append((r, Decimal(str(r.details["gap_percent"])), "percent"))
                    if r.unit == "percent":
                        # comparing percentages (margins): the gap itself is in percentage points
                        candidates.append((r, r.value, "percent"))
                elif r.unit == "percent":
                    candidates.append((r, r.value, "percent"))
            elif n.kind == "points" and (r.operation == "percentage_point_change"
                                         or (r.operation == "compare" and r.unit == "percent")):
                candidates.append((r, r.value, "percentage points"))
            elif n.kind == "ratio" and r.unit == "ratio":
                candidates.append((r, r.value, "x"))
            elif n.kind in ("money", "plain", "per_share") and r.operation in ("difference", "compare"):
                scale = r.details.get("scale") or 1
                llm = n.base_value if n.explicit_scale else n.value * scale
                candidates.append((r, r.value * scale, "base", llm))

        if not candidates:
            return ClaimVerification(claim, "UNVERIFIED", "none", n.text,
                                     reason="no matching calculation could be recomputed from authoritative facts")

        best = None
        for item in candidates:
            r, truth, unit = item[0], item[1], item[2]
            if unit == "base":
                llm = item[3]
                scale = r.details.get("scale") or 1
                hedge = POLICY.hedge_multiplier if n.approximate else Decimal(1)
                tol = max(n.precision(scale) * hedge, abs(truth) * POLICY.money_relative_floor)
                diff = abs(abs(llm) - abs(truth))
            else:
                llm = n.value if not n.negative else -n.value
                hedge = POLICY.hedge_multiplier if n.approximate else Decimal(1)
                tol = max(n.precision() * hedge, POLICY.percent_floor)
                diff = min(abs(llm - truth), abs(abs(llm) - abs(truth)))
            if best is None or diff < best[1]:
                best = (r, diff, tol, truth, unit, llm)

        r, diff, tol, truth, unit, llm = best
        scale = r.details.get("scale") or 1

        provenance = self._calc_provenance(r)

        if unit == "base":
            truth_display = f"{format_number(truth / scale)} {r.unit or ''} {'millions' if scale == 10 ** 6 else ''}".strip()
            normalized, norm_unit = format_number(llm / scale), f"{r.unit or ''} {'millions' if scale == 10 ** 6 else ''}".strip()
        else:
            truth_display = r.display
            normalized, norm_unit = format_number(llm, max(2, n.decimals)), unit

        common = dict(provenance=provenance, normalized_value=normalized, unit=norm_unit, operation=r.operation)

        # Direction: "increased" when the recomputed change is a decrease.
        if claim.claim_type == "change" and claim.direction and r.direction in ("increase", "decrease") \
                and claim.direction != r.direction and diff <= tol:
            return ClaimVerification(claim, "MISMATCH", "recomputed", n.text, truth_display,
                                     reason=f"direction: answer says {claim.direction}, filings show {r.direction}",
                                     **common)

        if diff <= tol:
            return ClaimVerification(claim, "VERIFIED", "recomputed", n.text, truth_display,
                                     reason="recomputed from source facts" + ("" if diff == 0 else ", within stated precision"),
                                     **common)

        return ClaimVerification(claim, "MISMATCH", "recomputed", n.text, truth_display,
                                 difference=format_number(diff / (scale if unit == "base" else 1), 4),
                                 reason="recomputed value differs", **common)

    def _section_named(self, key: str, sentence: str) -> bool:
        """
        A table-label metric with a section ("label:gross margin services" = Services under
        Gross margin) belongs to a sentence only if the sentence names that section.
        """
        name = re.sub(r"[^a-z0-9 ]+", " ", (self.graph.metric_info.get(key, {}).get("name") or "").lower()).strip()
        if not key.startswith("label:") or not name or not key[6:].endswith(name):
            return True
        section = key[6:-len(name)].strip()
        return not section or re.search(rf"\b{re.escape(section)}\b", sentence.lower()) is not None

    def verify_claim(self, claim: Claim, context: ReasoningResult | None) -> ClaimVerification:

        if claim.claim_type in ("change", "gap", "ratio", "per_share") and claim.number.kind != "plain" \
                or claim.claim_type in ("change", "gap"):
            derived = self._compare_derived(claim, context)
            # A per-share figure may also be a reported fact (diluted EPS).
            if derived.status != "UNVERIFIED" or claim.claim_type != "per_share":
                return derived

        facts = self._facts_for(claim, context)
        if facts and claim.metric_keys:
            result = self._compare_money(claim, facts)
            if result.status == "MISMATCH" and result.reason.startswith("metric mismatch"):
                # The phrase may name a different row of the same item ("spent on property
                # and equipment" = purchases of P&E): accept an exact evidence fact whose
                # label shares the metric word. Everything else stays a mismatch.
                related = self._context_value_match(claim, context, related_to=claim.metric_phrase)
                if related:
                    return related
                # A compound phrase ("services revenue") names two metrics; the nearest word
                # ("revenue") is not always the row. Accept an exact fact of another metric the
                # same sentence names; a metric the sentence does not name stays a mismatch.
                others = [k for k in self.graph.analyze(claim.sentence)["metric_keys"]
                          if k not in claim.metric_keys and self._section_named(k, claim.sentence)]
                if others:
                    alternative = replace(claim, metric_keys=others)
                    other_facts = self._facts_for(alternative, context)
                    if other_facts:
                        matched = self._compare_money(alternative, other_facts)
                        if matched.status == "VERIFIED":
                            matched.claim = claim
                            matched.reason += f" (sentence also names '{matched.truth.get('metric')}')"
                            return matched
            return result

        matched = self._context_value_match(claim, context) or self._context_calc_match(claim, context)
        if matched:
            return matched

        missing = [label for label, value in (("company", claim.company), ("metric", claim.metric_phrase),
                                              ("year", claim.year)) if not value]
        return ClaimVerification(claim, "UNVERIFIED", "none", claim.number.text,
                                 reason="no authoritative fact for this claim context"
                                        + (f" (missing {', '.join(missing)})" if missing else ""))

    # ---------------- entry point ----------------

    def verify(self, answer: str, context: ReasoningResult | None = None, question: str | None = None) -> VerificationReport:
        """
        Verify every financial number in `answer`. If no context is given
        but a question is, the question is reasoned about to build it.
        """

        if context is None and question:
            context = self.reasoner.reason(question)

        claims = self.build_claims(answer, context)
        return VerificationReport(
            answer,
            [self.verify_claim(c, context) for c in claims],
            numbers_expected=bool(context and context.plan.mode in ("lookup", "calculation")),
        )


# ============================================================
# SELF-TEST
# ============================================================

# (question, answer, expected statuses in order of the numbers)
TEST_CASES = [
    # (group, question giving the evidence context, answer, expected status per number, expected reason fragments)

    # ---- raw facts ----
    ("exact", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's revenue was $281.724 billion in FY2025.", ["VERIFIED"], [None]),
    ("wrong number", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's revenue was $281.382 billion in FY2025.", ["MISMATCH"], ["value differs"]),
    ("approximate", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft reported revenue of about $281.7 billion in fiscal 2025.", ["VERIFIED"], [None]),
    ("per share", "What was Apple's diluted earnings per share for fiscal 2025?",
     "Apple reported diluted earnings per share of $7.46 in fiscal 2025 [source: apple-2025-10k, cell T23:R19C0].",
     ["VERIFIED"], [None]),

    # ---- scale normalization: million / billion / trillion ----
    ("scale", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $112.01 billion in fiscal 2025.", ["VERIFIED"], [None]),
    ("scale", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $0.11201 trillion in fiscal 2025.", ["VERIFIED"], [None]),
    ("scale", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $112,010 million in fiscal 2025.", ["VERIFIED"], [None]),
    ("scale error", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $112.01 million in fiscal 2025.", ["MISMATCH"], ["scale error"]),
    ("scale error", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $0.11201 billion in fiscal 2025.", ["MISMATCH"], ["scale error"]),
    ("scale error", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was $112.010 trillion in fiscal 2025.", ["MISMATCH"], ["scale error"]),

    # ---- precision policy ----
    ("precision", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's revenue was $281.72 billion in FY2025.", ["VERIFIED"], [None]),
    ("precision", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's revenue was $281.7240 billion in FY2025.", ["VERIFIED"], [None]),
    ("precision", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's revenue was $281.6 billion in FY2025.", ["MISMATCH"], ["value differs"]),
    ("precision %", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew by 6.4% from fiscal 2024 to fiscal 2025.", ["VERIFIED"], [None]),
    ("precision %", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew by 6.430% from fiscal 2024 to fiscal 2025.", ["VERIFIED"], [None]),
    ("precision %", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew by 6.429% from fiscal 2024 to fiscal 2025.", ["VERIFIED"], [None]),
    ("precision %", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew by 6.5% from fiscal 2024 to fiscal 2025.", ["MISMATCH"], ["recomputed value differs"]),

    # ---- negatives and parentheses ----
    ("negative", "How much did Amazon spend on property and equipment in 2024?",
     "Amazon's purchases of property and equipment were ($82.999 billion) in FY2024.", ["VERIFIED"], [None]),
    ("negative", "How much did Amazon spend on property and equipment in 2024?",
     "Amazon's purchases of property and equipment were $82.999 billion in FY2024.", ["VERIFIED"], [None]),
    ("sign error", "What was Apple's net income in fiscal 2025?",
     "Apple's net income was ($112.010 billion) in FY2025.", ["MISMATCH"], ["sign error"]),
    # brackets after a fiscal year are an aside (LLM phrasing), not a negative
    ("year aside", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew from fiscal 2024 ($391.035 billion) to fiscal 2025 ($416.161 billion).",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("year aside", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew from fiscal 2024 ($416.161 billion) to fiscal 2025 ($391.035 billion).",
     ["MISMATCH", "MISMATCH"], ["period mismatch", "period mismatch"]),
    # "$X billion higher" / "Y% higher" are gaps between companies
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was $10.178 billion higher than Microsoft's in FY2025, which is 9.99% higher.",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was $12.5 billion higher than Microsoft's in FY2025, which is 15% higher.",
     ["MISMATCH", "MISMATCH"], [None, None]),
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was 10,178 USD millions higher than Microsoft's in FY2025.", ["VERIFIED"], [None]),
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was 12,500 USD millions higher than Microsoft's in FY2025.", ["MISMATCH"], [None]),
    ("change phrasing", "How did Microsoft's net income change from fiscal 2024 to 2025?",
     "Microsoft net income FY2024 -> FY2025: change: 13,696 USD millions (increase).", ["VERIFIED"], [None]),
    ("change phrasing", "How did Microsoft's net income change from fiscal 2024 to 2025?",
     "Microsoft net income FY2024 -> FY2025: change: 15,000 USD millions (increase).", ["MISMATCH"], [None]),
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was 10,178 USD millions ($10.178 billion) higher than Microsoft's in FY2025.",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("gap phrasing", "Compare Apple and Microsoft net income in 2025",
     "Apple's net income was 12,000 USD millions ($12.000 billion) higher than Microsoft's in FY2025.",
     ["MISMATCH", "MISMATCH"], [None, None]),
    # currency + scale after the figure, "+" sign, closing bracket before "higher"
    ("unit after", "How did Apple's total net sales change between fiscal 2024 and 2025?",
     "Apple's total net sales increased by +25,126 USD millions, or 6.43%, from fiscal 2024 to fiscal 2025.",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("unit after", "How did Apple's total net sales change between fiscal 2024 and 2025?",
     "Apple's total net sales increased by +30,000 USD millions from fiscal 2024 to fiscal 2025.",
     ["MISMATCH"], ["recomputed value differs"]),
    ("unit after", "How did Amazon's and Microsoft's operating cash flow compare in 2025?",
     "Amazon's operating cash flow was $3.352 billion (3,352 USD million) higher than Microsoft's in fiscal 2025.",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("unit after", "How did Amazon's and Microsoft's operating cash flow compare in 2025?",
     "Amazon's operating cash flow was $4.000 billion (4,000 USD million) higher than Microsoft's in fiscal 2025.",
     ["MISMATCH", "MISMATCH"], [None, None]),
    # a per-share amount can be a gap between two EPS figures
    ("per-share gap", "Which company reported higher diluted EPS in fiscal 2025, Apple or Microsoft?",
     "Microsoft's diluted EPS was $13.64 per share versus Apple's $7.46 per share in fiscal 2025, "
     "a difference of 6.18 USD per share.",
     ["VERIFIED", "VERIFIED", "VERIFIED"], [None, None, None]),
    ("per-share gap", "Which company reported higher diluted EPS in fiscal 2025, Apple or Microsoft?",
     "Microsoft's diluted EPS was $13.64 per share versus Apple's $7.46 per share in fiscal 2025, "
     "a difference of 5.00 USD per share.",
     ["VERIFIED", "VERIFIED", "MISMATCH"], [None, None, "recomputed value differs"]),
    # a compound phrase names the row ("services revenue" = the Services net sales line)
    ("compound metric", "How much revenue did Apple's services business generate in 2025?",
     "Apple reported services revenue of $109.158 billion in fiscal 2025.", ["VERIFIED"], [None]),
    ("compound metric", "How much revenue did Apple's services business generate in 2025?",
     "Apple reported services revenue of $82.314 billion in fiscal 2025.", ["MISMATCH"], [None]),
    # a phrase naming a related row of the same item ("spent on property and equipment" = capex)
    ("related row", "How much did Amazon spend on property and equipment in 2024?",
     "Amazon spent $82.999 billion on property and equipment in fiscal 2024.", ["VERIFIED"], [None]),
    ("related row", "How much did Amazon spend on property and equipment in 2024?",
     "Amazon spent $90.000 billion on property and equipment in fiscal 2024.", ["MISMATCH"], [None]),
    ("related row", "What was Amazon's gross margin percentage in 2025?",
     "Amazon's cost of sales was $716.924 billion in fiscal 2025.", ["MISMATCH"], [None]),
    # comparing two percentages: the gap is in percentage points
    ("percent gap", "Compare the operating margin of Apple and Microsoft in fiscal 2025.",
     "Microsoft's operating margin was 13.65 percentage points higher than Apple's in fiscal 2025.", ["VERIFIED"], [None]),
    ("percent gap", "Compare the operating margin of Apple and Microsoft in fiscal 2025.",
     "Microsoft's operating margin was 13.65% above Apple's in fiscal 2025.", ["VERIFIED"], [None]),
    ("percent gap", "Compare the operating margin of Apple and Microsoft in fiscal 2025.",
     "Microsoft's operating margin was 20.00 percentage points higher than Apple's in fiscal 2025.", ["MISMATCH"], [None]),

    # ---- right number, wrong meaning ----
    ("wrong metric", "What was Microsoft's net income for fiscal year 2025?",
     "Microsoft's net income was $281.724 billion in FY2025.", ["MISMATCH"], ["metric mismatch"]),
    ("wrong year", "What was Apple's revenue in fiscal 2025?",
     "Apple's revenue was $391.035 billion in FY2025.", ["MISMATCH"], ["period mismatch"]),
    ("wrong company", "What was Apple's revenue in fiscal 2025?",
     "Apple's revenue was $281.724 billion in FY2025.", ["MISMATCH"], ["company mismatch"]),

    # ---- derived claims (recomputed) ----
    ("derived chain", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue increased from $391.035 billion in FY2024 to $416.161 billion in FY2025, an increase of 6.43%.",
     ["VERIFIED", "VERIFIED", "VERIFIED"], [None, None, None]),
    ("wrong %", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue grew by 8.1% from fiscal 2024 to fiscal 2025.", ["MISMATCH"], ["recomputed value differs"]),
    ("wrong direction", "What was Apple's revenue growth from 2024 to 2025?",
     "Apple's revenue decreased by 6.43% from fiscal 2024 to fiscal 2025.", ["MISMATCH"], ["direction"]),
    ("absolute change", "How did Microsoft's net income change from fiscal 2024 to 2025?",
     "Microsoft's net income rose by $13,696 million, or 15.5%, from FY2024 to FY2025.",
     ["VERIFIED", "VERIFIED"], [None, None]),
    ("cross-company", "How much higher was Apple's net income than Microsoft's in 2025?",
     "In fiscal 2025 Apple's net income of $112,010 million was $10,178 million higher than Microsoft's $101,832 million.",
     ["VERIFIED", "VERIFIED", "VERIFIED"], [None, None, None]),
    ("ratio", "What was Apple's gross margin percentage in fiscal 2025?",
     "Apple's gross margin was 46.91% of net sales in fiscal 2025 (Item 8, Note 3).", ["VERIFIED"], [None]),

    # ---- no authoritative evidence ----
    ("unsupported", "What was Microsoft's total revenue in fiscal year 2025?",
     "Microsoft's market capitalization exceeded $3 trillion.", ["UNVERIFIED"], ["no authoritative fact"]),
]


def run_tests(verifier: NumericVerifier) -> bool:
    """
    Test PASS/FAIL = did the verifier classify every number as expected?
    (Separate from the ANSWER status, which is VERIFIED / UNVERIFIED / MISMATCH.)
    """

    passed = 0
    by_group: dict[str, list[bool]] = {}

    for group, question, answer, expected, reasons in TEST_CASES:

        report = verifier.verify(answer, question=question)
        statuses = [c.status for c in report.claims]
        ok = statuses == expected and all(
            fragment is None or fragment in c.reason for c, fragment in zip(report.claims, reasons)
        )
        passed += ok
        by_group.setdefault(group, []).append(ok)

        print(f"\n[test {'PASS' if ok else 'FAIL'}] ({group}) {answer}")
        print(f"      expected {expected}  got {statuses}   answer status: {report.overall_status}")
        for cv in report.claims:
            source = cv.provenance.get("cell") or (cv.provenance.get("formula") and "recomputed") or "-"
            print(f"      {cv.claim.number.text:<20} {cv.status:<10} {cv.verification_type:<8} "
                  f"truth={cv.authoritative_value}  src={source}  {cv.reason}")

    print("\nBy test group:")
    for group, results in by_group.items():
        print(f"  {group:<16} {sum(results)}/{len(results)}")
    print(f"\n{passed}/{len(TEST_CASES)} verifier tests passed")
    return passed == len(TEST_CASES)


SHELL_DAMAGE_RE = re.compile(r"(?:^|[\s(])(?<![\d$])\.\d+\s*(?:trillion|billion|million|thousand|bn|mn)\b", re.I)

SHELL_HELP = """\
[WARNING] The answer contains a number like ".035 billion" whose leading digits are missing.
          A shell expanded "$391" as a variable before Python received the text:
            PowerShell : use single quotes   --answer 'Apple''s revenue was $391.035 billion in FY2025.'
                         or escape the dollar  --answer "Apple's revenue was `$391.035 billion in FY2025."
            bash       : use single quotes   --answer 'Apple'"'"'s revenue was $391.035 billion.'
            any shell  : put the answer in a file and pass --answer-file answer.txt"""


def main():

    parser = argparse.ArgumentParser(description="FinSage post-generation numeric verifier")
    parser.add_argument("--answer", help="answer text (quote $ amounts safely: see --help)")
    parser.add_argument("--answer-file", help="read the answer from a UTF-8 text file (avoids shell quoting)")
    parser.add_argument("--question", help="question the answer responds to (builds the evidence context)")
    parser.add_argument("--json", action="store_true", help="print the structured report as JSON")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    answer = args.answer
    if args.answer_file:
        answer = Path(args.answer_file).read_text(encoding="utf-8-sig").strip()   # -sig: drop a BOM (PowerShell)

    verifier = NumericVerifier.load()

    try:
        if answer:
            print(f"Question: {args.question or '(none: claims are checked against the graph only)'}")
            print(f"Answer received: {answer}")
            if SHELL_DAMAGE_RE.search(answer):
                print(SHELL_HELP)

            report = verifier.verify(answer, question=args.question)
            if args.json:
                import json
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                report.print_report()

        if args.test or not answer:
            raise SystemExit(0 if run_tests(verifier) else 1)
    finally:
        verifier.graph.close()


if __name__ == "__main__":
    main()
