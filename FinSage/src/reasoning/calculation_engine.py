"""
FinSage - Deterministic Calculation Engine (POC Phase 6: Numerical Reasoning)

Purpose
-------
The LLM never does arithmetic. Every financial number in an answer that
is derived (growth, margin, difference, ratio ...) is computed here,
deterministically, from figures that came from the filings, and returned
with a full audit trail.

    Retrieval (FAISS + BM25 + Neo4j) -> evidence-aware cross-encoder
        |
        v
    numerical_reasoning.py   picks the facts + the operation      (next)
        |
        v
    calculation_engine.py    computes, checks units, keeps provenance   <- this module
        |
        v
    llm_generator.py         explains the verified result          (later)
        |
        v
    numeric verification     re-checks every number the LLM wrote  (later; uses verify_claim)

Design rules
------------
1. Pure and deterministic: no retrieval, Neo4j, model or network calls.
   Same inputs -> same outputs. Safe to call from any later stage.
2. Exact decimal arithmetic (decimal.Decimal), rounding only for display.
3. Operands carry their unit, scale and provenance (company, metric,
   period, fact id, table cell, evidence chunk). Results keep all inputs,
   so every derived number can be traced to filing cells.
4. Units are enforced: USD with USD, shares with shares. Operands in
   different scales (thousands vs millions) are converted to base units
   before any arithmetic.
5. Mathematically undefined requests raise CalculationError (division by
   zero, CAGR over non-positive values). Defined-but-tricky cases
   (percentage change from a negative base, e.g. a loss) are computed
   and flagged in `warnings`.

Operations
----------
    difference              new - old                         (absolute change)
    percentage_change       (new - old) / |old| * 100          (growth rate, YoY)
    percentage_point_change new% - old%                        (for margins/rates)
    cagr                    (end / start) ** (1 / years) - 1
    ratio                   a / b
    margin                  part / revenue * 100               (gross / operating / net margin)
    share_of_total          part / total * 100
    total                   sum of operands
    average                 mean of operands
    compare                 rank several companies / periods; leader, gap, % gap
    growth_series           year-over-year growth for consecutive periods
    per_share               amount / share count (scales applied)
    gross_profit            revenue - cost of sales (filers without a gross-profit line)
    free_cash_flow          operating cash flow - |capital expenditures|
    effective_tax_rate      income tax / pre-tax income * 100
    return_on_equity        net income / (average) equity * 100
    return_on_assets        net income / (average) assets * 100
    current_ratio           current assets / current liabilities
    debt_to_equity          debt / equity

Every operation returns a CalculationResult:
    operation, value (Decimal), unit, display (formatted text), formula
    (with the actual numbers), direction (increase / decrease / no change),
    inputs (operands with provenance), warnings, to_dict() for the LLM
    prompt and the verifier.

Run the self-test from the FinSage root:

    python src/reasoning/calculation_engine.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, getcontext

getcontext().prec = 34   # plenty for financial magnitudes (10^12) and ratios


# ============================================================
# ERRORS
# ============================================================

class CalculationError(ValueError):
    """The calculation is undefined for these inputs (e.g. division by zero)."""


class UnitMismatchError(CalculationError):
    """Operands have incompatible units (e.g. USD vs shares)."""


# ============================================================
# UNITS AND SCALES
# ============================================================

SCALE_NAMES = {1: "", 1_000: "thousands", 1_000_000: "millions", 1_000_000_000: "billions"}
SCALE_FROM_NAME = {"": 1, "units": 1, "thousands": 1_000, "millions": 1_000_000, "billions": 1_000_000_000}


def normalize_unit(unit: str | None) -> str | None:
    """
    Map the unit spellings found in FinSage data to one vocabulary:
        "usd", "U_USD", "USD"                       -> "USD"
        "usdPerShare", "U_UnitedStatesOfAmericaDollarsShare", "USD/share" -> "USD/share"
        "shares", "U_shares"                        -> "shares"
        "pure", "percent", "%"                      -> "percent"
    """

    if unit is None:
        return None

    u = unit.lower().replace(" ", "")

    if u in ("percent", "%", "pure", "u_pure"):
        return "percent"
    if "share" in u and ("usd" in u or "dollar" in u or "/" in u):
        return "USD/share"
    if "share" in u:
        return "shares"
    if "usd" in u or u == "$":
        return "USD"
    if "eur" in u:
        return "EUR"
    return unit


def parse_amount(raw: str | int | float | Decimal) -> Decimal:
    """
    Parse a number as displayed in a filing:
        "416,161" -> 416161   "(82,999)" -> -82999   "$ 7.46" -> 7.46
        "12.5%"   -> 12.5     "—"        -> 0
    """

    if isinstance(raw, Decimal):
        return raw
    if isinstance(raw, (int, float)):
        return Decimal(str(raw))

    text = str(raw).strip()

    if text in ("—", "–", "-", "--"):
        return Decimal(0)

    negative = text.startswith("(") and text.rstrip("%").endswith(")") or text.startswith(("-", "−"))
    digits = re.sub(r"[^\d.]", "", text)

    if not digits or digits == ".":
        raise CalculationError(f"Not a number: {raw!r}")

    try:
        value = Decimal(digits)
    except InvalidOperation as error:
        raise CalculationError(f"Not a number: {raw!r}") from error

    return -value if negative else value


# ============================================================
# OPERAND
# ============================================================

@dataclass(frozen=True)
class Operand:
    """
    One input figure with its provenance.

    value  is in DISPLAY units (as the filing shows it, e.g. 112010)
    scale  multiplies display units into base units (1_000_000 for "in millions")
    unit   USD | USD/share | shares | percent | ...
    """

    value: Decimal
    unit: str | None = "USD"
    scale: int = 1
    label: str = ""
    company: str | None = None
    period: int | str | None = None
    source: dict = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self):
        object.__setattr__(self, "value", parse_amount(self.value))
        object.__setattr__(self, "unit", normalize_unit(self.unit))
        object.__setattr__(self, "scale", int(self.scale or 1))

    @property
    def base_value(self) -> Decimal:
        """Value in base units (e.g. USD, not USD millions)."""
        return self.value * self.scale

    def describe(self) -> str:
        who = " ".join(str(x) for x in (self.company, self.label, self.period) if x)
        return f"{who} = {format_number(self.value)} {display_unit(self.unit, self.scale)}".strip()

    def to_dict(self) -> dict:
        return {
            "label": self.label, "company": self.company, "period": self.period,
            "value": str(self.value), "unit": self.unit, "scale": self.scale,
            "display": f"{format_number(self.value)} {display_unit(self.unit, self.scale)}".strip(),
            "source": self.source,
        }

    # ---------- constructors ----------

    @classmethod
    def from_fact(cls, fact: dict) -> "Operand":
        """
        Build from a graph fact (graph_retriever.metric_facts) or a
        facts.jsonl record. Keeps fact id, cells and evidence chunks.
        """

        unit = fact.get("unit")

        scale = fact.get("scale")
        if not scale:
            # Graph facts carry the scale in the unit text: "USD millions",
            # "shares thousands" (display_unit or unit field).
            scale = 1
            for text in (fact.get("display_unit"), unit):
                words = (text or "").split()
                if len(words) > 1 and words[-1].lower() in SCALE_FROM_NAME:
                    scale = SCALE_FROM_NAME[words[-1].lower()]
                    unit = " ".join(words[:-1]) if text == unit else unit
                    break
        if fact.get("is_per_share"):
            unit = "USD/share"
        elif fact.get("is_percent"):
            unit = "percent"

        return cls(
            value=fact.get("raw") if fact.get("raw") is not None else fact["value"],
            unit=unit or "USD",
            scale=scale,
            label=fact.get("metric") or fact.get("metric_name") or fact.get("label") or "",
            company=fact.get("company_id") or fact.get("company"),
            period=fact.get("period_year"),
            source={
                k: fact.get(k) for k in ("fact_id", "cells", "chunk_ids", "filing_id", "label", "raw", "xbrl_concept")
                if fact.get(k) not in (None, [], "")
            },
        )


# ============================================================
# RESULT
# ============================================================

@dataclass
class CalculationResult:
    operation: str
    value: Decimal | None
    unit: str | None
    display: str
    formula: str
    inputs: list[Operand]
    direction: str | None = None
    warnings: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def rounded(self, places: int = 2) -> Decimal | None:
        if self.value is None:
            return None
        return self.value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)

    def to_dict(self) -> dict:
        """
        JSON-safe form for the LLM prompt, the verifier and logs.
        """

        return {
            "operation": self.operation,
            "value": str(self.value) if self.value is not None else None,
            "rounded": str(self.rounded()) if self.value is not None else None,
            "unit": self.unit,
            "display": self.display,
            "formula": self.formula,
            "direction": self.direction,
            "inputs": [operand.to_dict() for operand in self.inputs],
            "warnings": self.warnings,
            "details": {k: (str(v) if isinstance(v, Decimal) else v) for k, v in self.details.items()},
        }

    def __str__(self) -> str:
        return f"{self.display}   [{self.formula}]"


# ============================================================
# FORMATTING
# ============================================================

def format_number(value: Decimal, places: int | None = None) -> str:
    """
    112010 -> "112,010"   7.46 -> "7.46"   -82999 -> "-82,999"
    """

    if places is None:
        places = 0 if value == value.to_integral_value() else min(2, max(0, -value.as_tuple().exponent))
    quantized = value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return f"{quantized:,.{places}f}"


def display_unit(unit: str | None, scale: int = 1) -> str:
    if unit in (None, "percent"):
        return "%" if unit == "percent" else ""
    name = SCALE_NAMES.get(scale, f"x{scale}")
    return f"{unit} {name}".strip()


def format_money(base_value: Decimal, unit: str | None, scale: int) -> str:
    """Base units back to the display scale of the inputs."""
    return f"{format_number(base_value / scale)} {display_unit(unit, scale)}".strip()


def format_percent(value: Decimal, places: int = 2) -> str:
    return f"{format_number(value, places)}%"


def direction_of(change: Decimal) -> str:
    return "increase" if change > 0 else "decrease" if change < 0 else "no change"


# ============================================================
# CHECKS
# ============================================================

def _as_operand(x) -> Operand:
    return x if isinstance(x, Operand) else Operand(value=x, unit=None)


def _same_unit(*operands: Operand) -> str | None:
    """
    All operands must share one unit (None = unitless literal, allowed
    to combine with anything).
    """

    units = {o.unit for o in operands if o.unit is not None}
    if len(units) > 1:
        raise UnitMismatchError(f"Incompatible units: {sorted(units)}")
    return units.pop() if units else None


def _common_scale(*operands: Operand) -> int:
    """
    Display scale for a result: the inputs' scale when they agree,
    otherwise the smallest one.
    """

    scales = {o.scale for o in operands if o.unit not in (None, "percent")}
    return min(scales) if scales else 1


# ============================================================
# OPERATIONS
# ============================================================

def difference(old, new) -> CalculationResult:
    """Absolute change: new - old (in the inputs' unit)."""

    old, new = _as_operand(old), _as_operand(new)
    unit = _same_unit(old, new)
    scale = _common_scale(old, new)

    change = new.base_value - old.base_value

    return CalculationResult(
        operation="difference",
        value=change / scale,
        unit=unit,
        display=f"{'+' if change > 0 else ''}{format_money(change, unit, scale)}",
        formula=f"{format_number(new.value)} - {format_number(old.value)} = {format_number(change / scale)}",
        inputs=[old, new],
        direction=direction_of(change),
        details={"scale": scale},
    )


def percentage_change(old, new) -> CalculationResult:
    """
    Growth rate / YoY change: (new - old) / |old| * 100.

    Uses |old| so the sign always means "up" or "down" even when the base
    is negative (e.g. a loss shrinking), and warns in that case.
    """

    old, new = _as_operand(old), _as_operand(new)
    unit = _same_unit(old, new)

    if old.base_value == 0:
        raise CalculationError("Percentage change is undefined when the starting value is zero.")

    change = new.base_value - old.base_value
    pct = change / abs(old.base_value) * 100

    warnings = []
    if old.base_value < 0:
        warnings.append("Starting value is negative; the percentage is relative to its magnitude.")
    if (old.base_value < 0) != (new.base_value < 0) and new.base_value != 0:
        warnings.append("The value changes sign; a percentage change may be misleading, report the absolute change too.")

    return CalculationResult(
        operation="percentage_change",
        value=pct,
        unit="percent",
        display=f"{'+' if pct > 0 else ''}{format_percent(pct)}",
        formula=(f"({format_number(new.value)} - {format_number(old.value)}) / "
                 f"{format_number(abs(old.value))} x 100 = {format_percent(pct)}"),
        inputs=[old, new],
        direction=direction_of(change),
        warnings=warnings,
        details={"absolute_change": change / _common_scale(old, new), "unit_of_inputs": unit},
    )


def percentage_point_change(old_percent, new_percent) -> CalculationResult:
    """For rates and margins: 46.2% -> 46.9% is +0.7 percentage points."""

    old, new = _as_operand(old_percent), _as_operand(new_percent)
    if {old.unit, new.unit} - {None, "percent"}:
        raise UnitMismatchError("percentage_point_change expects percentages")

    change = new.value - old.value

    return CalculationResult(
        operation="percentage_point_change",
        value=change,
        unit="percentage points",
        display=f"{'+' if change > 0 else ''}{format_number(change, 2)} pp",
        formula=f"{format_number(new.value, 2)}% - {format_number(old.value, 2)}% = {format_number(change, 2)} pp",
        inputs=[old, new],
        direction=direction_of(change),
    )


def cagr(start, end, years: int | float | Decimal) -> CalculationResult:
    """Compound annual growth rate: (end / start) ** (1 / years) - 1."""

    start, end = _as_operand(start), _as_operand(end)
    _same_unit(start, end)
    years = Decimal(str(years))

    if years <= 0:
        raise CalculationError("CAGR needs a positive number of years.")
    if start.base_value <= 0 or end.base_value <= 0:
        raise CalculationError("CAGR is undefined for zero or negative values.")

    growth = (end.base_value / start.base_value) ** (Decimal(1) / years) - 1
    pct = growth * 100

    return CalculationResult(
        operation="cagr",
        value=pct,
        unit="percent",
        display=f"{'+' if pct > 0 else ''}{format_percent(pct)} per year",
        formula=(f"({format_number(end.value)} / {format_number(start.value)}) ^ (1 / {format_number(years)}) - 1 "
                 f"= {format_percent(pct)}"),
        inputs=[start, end],
        direction=direction_of(pct),
        details={"years": years},
    )


def ratio(numerator, denominator) -> CalculationResult:
    """a / b, e.g. current ratio or debt / equity (same unit -> unitless)."""

    a, b = _as_operand(numerator), _as_operand(denominator)
    _same_unit(a, b)

    if b.base_value == 0:
        raise CalculationError("Ratio is undefined: the denominator is zero.")

    value = a.base_value / b.base_value

    return CalculationResult(
        operation="ratio",
        value=value,
        unit="ratio",
        display=f"{format_number(value, 2)}x",
        formula=f"{format_number(a.value)} / {format_number(b.value)} = {format_number(value, 4)}",
        inputs=[a, b],
    )


def margin(part, revenue) -> CalculationResult:
    """Gross / operating / net margin: part / revenue * 100."""

    a, b = _as_operand(part), _as_operand(revenue)
    _same_unit(a, b)

    if b.base_value == 0:
        raise CalculationError("Margin is undefined: revenue is zero.")

    pct = a.base_value / b.base_value * 100
    warnings = ["Revenue is negative; margin is not meaningful."] if b.base_value < 0 else []

    return CalculationResult(
        operation="margin",
        value=pct,
        unit="percent",
        display=format_percent(pct),
        formula=f"{format_number(a.value)} / {format_number(b.value)} x 100 = {format_percent(pct)}",
        inputs=[a, b],
        warnings=warnings,
    )


def share_of_total(part, total) -> CalculationResult:
    """part / total * 100 (e.g. iPhone share of net sales)."""

    result = margin(part, total)
    result.operation = "share_of_total"
    return result


def total(*operands) -> CalculationResult:
    """Sum of operands (same unit)."""

    items = [_as_operand(o) for o in operands]
    if not items:
        raise CalculationError("Nothing to add.")

    unit = _same_unit(*items)
    scale = _common_scale(*items)
    value = sum((o.base_value for o in items), Decimal(0))

    return CalculationResult(
        operation="total",
        value=value / scale,
        unit=unit,
        display=format_money(value, unit, scale),
        formula=" + ".join(format_number(o.value) for o in items) + f" = {format_number(value / scale)}",
        inputs=items,
        details={"scale": scale},
    )


def average(*operands) -> CalculationResult:
    """Arithmetic mean of operands (same unit)."""

    result = total(*operands)
    n = len(result.inputs)
    mean = result.value / n

    return CalculationResult(
        operation="average",
        value=mean,
        unit=result.unit,
        display=f"{format_number(mean, 2)} {display_unit(result.unit, result.details['scale'])}".strip(),
        formula=f"({result.formula.split(' = ')[0]}) / {n} = {format_number(mean, 2)}",
        inputs=result.inputs,
        details={"scale": result.details["scale"]},
    )


def compare(*operands) -> CalculationResult:
    """
    Rank several figures (companies or periods) of the same metric.
    Value = gap between the highest and the second highest.

        compare(Operand(112010, company="apple"), Operand(101832, company="microsoft"))
        -> apple leads by 10,178 USD millions (+9.99%)
    """

    items = [_as_operand(o) for o in operands]
    if len(items) < 2:
        raise CalculationError("Comparison needs at least two figures.")

    unit = _same_unit(*items)
    scale = _common_scale(*items)
    ranked = sorted(items, key=lambda o: o.base_value, reverse=True)
    leader, runner_up = ranked[0], ranked[1]

    gap = leader.base_value - runner_up.base_value
    gap_pct = gap / abs(runner_up.base_value) * 100 if runner_up.base_value != 0 else None

    def name(o: Operand) -> str:
        return " ".join(str(x) for x in (o.company, o.period) if x) or o.label or "value"

    ties = [o for o in ranked[1:] if o.base_value == leader.base_value]
    warnings = ["Two or more figures are equal."] if ties else []

    return CalculationResult(
        operation="compare",
        value=gap / scale,
        unit=unit,
        display=(f"{name(leader)} is highest, {format_money(gap, unit, scale)} above {name(runner_up)}"
                 + (f" ({format_percent(gap_pct)} higher)" if gap_pct is not None else "")),
        formula=(" > ".join(f"{name(o)} {format_number(o.base_value / scale)}" for o in ranked)
                 + f"; gap = {format_number(leader.base_value / scale)} - {format_number(runner_up.base_value / scale)}"
                 + f" = {format_number(gap / scale)}"),
        inputs=items,
        direction=None,
        warnings=warnings,
        details={
            "ranking": [name(o) for o in ranked],
            "leader": name(leader),
            "gap_percent": gap_pct,
            "scale": scale,
        },
    )


def growth_series(*operands) -> CalculationResult:
    """
    Year-over-year growth for consecutive periods (operands in any order,
    sorted by period). Value = growth of the latest period.
    """

    items = sorted((_as_operand(o) for o in operands), key=lambda o: (o.period is None, o.period))
    if len(items) < 2:
        raise CalculationError("A growth series needs at least two periods.")

    steps = [percentage_change(a, b) for a, b in zip(items, items[1:])]
    series = [
        {"from": a.period, "to": b.period, "change_percent": s.value, "display": s.display}
        for (a, b), s in zip(zip(items, items[1:]), steps)
    ]

    return CalculationResult(
        operation="growth_series",
        value=steps[-1].value,
        unit="percent",
        display="; ".join(f"{x['from']}->{x['to']}: {x['display']}" for x in series),
        formula="; ".join(s.formula for s in steps),
        inputs=items,
        direction=steps[-1].direction,
        warnings=[w for s in steps for w in s.warnings],
        details={"series": series},
    )


def per_share(amount, shares) -> CalculationResult:
    """
    Amount per share, e.g. net income / diluted shares. Scales are applied
    (net income in USD millions, shares in thousands).
    """

    a, s = _as_operand(amount), _as_operand(shares)
    if s.unit not in (None, "shares"):
        raise UnitMismatchError("per_share expects a share count as the denominator")
    if a.unit in ("shares", "percent", "USD/share"):
        raise UnitMismatchError("per_share expects an amount (e.g. USD) as the numerator")
    if s.base_value == 0:
        raise CalculationError("Per-share amount is undefined: share count is zero.")

    value = a.base_value / s.base_value

    return CalculationResult(
        operation="per_share",
        value=value,
        unit=f"{a.unit or 'USD'}/share",
        display=f"{format_number(value, 2)} {a.unit or 'USD'} per share",
        formula=(f"{format_number(a.value)} {display_unit(a.unit, a.scale)} / "
                 f"{format_number(s.value)} {display_unit('shares', s.scale)} = {format_number(value, 4)}"),
        inputs=[a, s],
    )


def gross_profit(revenue, cost_of_sales) -> CalculationResult:
    """Revenue - cost of sales (for filers that do not report gross profit, e.g. Amazon)."""

    result = difference(cost_of_sales, revenue)   # revenue - cost
    result.operation = "gross_profit"
    result.direction = None
    result.formula = (f"{format_number(_as_operand(revenue).value)} - {format_number(abs(_as_operand(cost_of_sales).value))}"
                      f" = {format_number(result.value)}")
    result.display = result.display.lstrip("+")
    return result


def free_cash_flow(operating_cash_flow, capital_expenditures) -> CalculationResult:
    """
    Operating cash flow - capital expenditures. Capex is shown as an
    outflow, e.g. "(82,999)"; its magnitude is subtracted either way.
    """

    ocf, capex = _as_operand(operating_cash_flow), _as_operand(capital_expenditures)
    unit = _same_unit(ocf, capex)
    scale = _common_scale(ocf, capex)

    value = ocf.base_value - abs(capex.base_value)

    return CalculationResult(
        operation="free_cash_flow",
        value=value / scale,
        unit=unit,
        display=format_money(value, unit, scale),
        formula=f"{format_number(ocf.value)} - {format_number(abs(capex.value))} = {format_number(value / scale)}",
        inputs=[ocf, capex],
        warnings=["Generic definition (operating cash flow - purchases of property and equipment); "
                  "a company's own free-cash-flow measure may differ (e.g. net of proceeds or finance leases)."],
        details={"scale": scale},
    )


def _percent_of(numerator, denominator, operation: str, warning: str | None = None) -> CalculationResult:
    result = margin(numerator, denominator)
    result.operation = operation
    if warning:
        result.warnings.append(warning)
    return result


def effective_tax_rate(income_tax, pretax_income) -> CalculationResult:
    """Provision for income taxes / income before income taxes * 100."""
    return _percent_of(income_tax, pretax_income, "effective_tax_rate")


def return_on_equity(net_income, equity, opening_equity=None) -> CalculationResult:
    """
    Net income / shareholders' equity * 100. With `opening_equity` the
    average of opening and closing equity is used (standard ROE).
    """

    if opening_equity is None:
        return _percent_of(net_income, equity, "return_on_equity",
                           "Uses end-of-period equity; pass the prior-year balance for average-equity ROE.")
    avg = average(opening_equity, equity)
    denominator = Operand(avg.value, unit=avg.unit, scale=avg.details["scale"], label="average equity")
    result = _percent_of(net_income, denominator, "return_on_equity")
    result.inputs = [_as_operand(net_income), _as_operand(opening_equity), _as_operand(equity)]
    result.formula = f"{result.formula}   (average equity: {avg.formula})"
    return result


def return_on_assets(net_income, assets, opening_assets=None) -> CalculationResult:
    """Net income / total assets * 100 (average assets with `opening_assets`)."""

    if opening_assets is None:
        return _percent_of(net_income, assets, "return_on_assets",
                           "Uses end-of-period assets; pass the prior-year balance for average-assets ROA.")
    avg = average(opening_assets, assets)
    denominator = Operand(avg.value, unit=avg.unit, scale=avg.details["scale"], label="average assets")
    result = _percent_of(net_income, denominator, "return_on_assets")
    result.inputs = [_as_operand(net_income), _as_operand(opening_assets), _as_operand(assets)]
    result.formula = f"{result.formula}   (average assets: {avg.formula})"
    return result


def current_ratio(current_assets, current_liabilities) -> CalculationResult:
    """Total current assets / total current liabilities."""
    result = ratio(current_assets, current_liabilities)
    result.operation = "current_ratio"
    return result


def debt_to_equity(debt, equity) -> CalculationResult:
    """Total (long-term) debt / shareholders' equity."""
    result = ratio(debt, equity)
    result.operation = "debt_to_equity"
    if _as_operand(equity).base_value < 0:
        result.warnings.append("Equity is negative; debt-to-equity is not meaningful.")
    return result


absolute_difference = difference


# Names numerical_reasoning.py can dispatch on (with common synonyms).
OPERATIONS = {
    "difference": difference,
    "absolute_change": difference,
    "increase_decrease": difference,
    "percentage_change": percentage_change,
    "growth": percentage_change,
    "growth_rate": percentage_change,
    "yoy": percentage_change,
    "percentage_point_change": percentage_point_change,
    "cagr": cagr,
    "ratio": ratio,
    "margin": margin,
    "share_of_total": share_of_total,
    "percentage_of_total": share_of_total,
    "total": total,
    "sum": total,
    "average": average,
    "compare": compare,
    "growth_series": growth_series,
    "yoy_series": growth_series,
    "per_share": per_share,
    "gross_profit": gross_profit,
    "free_cash_flow": free_cash_flow,
    "effective_tax_rate": effective_tax_rate,
    "return_on_equity": return_on_equity,
    "roe": return_on_equity,
    "return_on_assets": return_on_assets,
    "roa": return_on_assets,
    "current_ratio": current_ratio,
    "debt_to_equity": debt_to_equity,
}


def calculate(operation: str, *operands, **kwargs) -> CalculationResult:
    """Dispatch by operation name: calculate("growth", old, new)."""

    try:
        function = OPERATIONS[operation.lower()]
    except KeyError as error:
        raise CalculationError(f"Unknown operation '{operation}'. Use one of: {sorted(set(OPERATIONS))}") from error
    return function(*operands, **kwargs)


# ============================================================
# VERIFICATION (used later by the post-generation numeric verifier)
# ============================================================

def verify_claim(claimed: str | float | Decimal, result: CalculationResult,
                 relative_tolerance: Decimal = Decimal("0.005"), absolute_tolerance: Decimal = Decimal("0.01")) -> dict:
    """
    Does a number written by the LLM agree with the computed result?
    Accepts small rounding differences ("19.5%" vs 19.4952...).

    Returns {"ok", "claimed", "computed", "difference"}.
    """

    if result.value is None:
        return {"ok": False, "claimed": str(claimed), "computed": None, "difference": None}

    value = parse_amount(claimed)
    diff = abs(value - result.value)
    limit = max(absolute_tolerance, abs(result.value) * relative_tolerance)

    return {"ok": diff <= limit, "claimed": str(value), "computed": str(result.rounded(4)), "difference": str(diff)}


# ============================================================
# SELF-TEST (real FinSage figures, USD millions)
# ============================================================

def _self_test() -> bool:

    def fact(company, label, period, raw, unit="USD", scale=1_000_000):
        return Operand(raw, unit=unit, scale=scale, label=label, company=company, period=period)

    apple_rev_23 = fact("apple", "Total net sales", 2023, "383,285")
    apple_rev_24 = fact("apple", "Total net sales", 2024, "391,035")
    apple_rev_25 = fact("apple", "Total net sales", 2025, "416,161")
    apple_ni_24 = fact("apple", "Net income", 2024, "93,736")
    apple_ni_25 = fact("apple", "Net income", 2025, "112,010")
    apple_gm_25 = fact("apple", "Gross margin", 2025, "195,201")
    msft_ni_25 = fact("microsoft", "Net income", 2025, "101,832")
    amzn_oi_23 = fact("amazon", "Operating income", 2023, "36,852")
    amzn_oi_25 = fact("amazon", "Operating income", 2025, "79,975")
    capex_24 = fact("amazon", "Purchases of property and equipment", 2024, "(82,999)")

    checks = []

    def check(name: str, result: CalculationResult, expected: float, places: int = 2):
        ok = abs(float(result.value) - expected) < 10 ** -places
        checks.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} {result.display:<52} {result.formula}")

    print("Calculation engine self-test (real FinSage figures)\n")
    check("Apple revenue growth FY2023 -> FY2024", percentage_change(apple_rev_23, apple_rev_24), 7750 / 383285 * 100)
    check("Apple revenue growth FY2024 -> FY2025", percentage_change(apple_rev_24, apple_rev_25), 25126 / 391035 * 100)
    check("Apple net income change FY2024 -> FY2025", difference(apple_ni_24, apple_ni_25), 18274)
    check("Apple net income growth FY2024 -> FY2025", percentage_change(apple_ni_24, apple_ni_25), 18274 / 93736 * 100)
    check("Apple gross margin % FY2025", margin(apple_gm_25, apple_rev_25), 195201 / 416161 * 100)
    check("Amazon operating income CAGR 2023 -> 2025", cagr(amzn_oi_23, amzn_oi_25, 2), ((79975 / 36852) ** 0.5 - 1) * 100)
    check("Apple vs Microsoft net income FY2025 (gap)", compare(apple_ni_25, msft_ni_25), 10178)
    check("Ratio Apple / Microsoft net income FY2025", ratio(apple_ni_25, msft_ni_25), 112010 / 101832, 4)
    check("Amazon capex parsed from '(82,999)'", total(capex_24), -82999)
    check("Apple revenue growth series 2023-2025 (latest)", growth_series(apple_rev_25, apple_rev_23, apple_rev_24),
          25126 / 391035 * 100)
    amzn_ocf_24 = fact("amazon", "Operating cash flow", 2024, "115,877")
    check("Amazon free cash flow 2024 (gross capex)", free_cash_flow(amzn_ocf_24, capex_24), 115877 - 82999)
    apple_shares_25 = Operand("15,004,697", unit="shares", scale=1_000, label="Diluted shares", company="apple", period=2025)
    check("Apple diluted EPS 2025 = NI / diluted shares", per_share(apple_ni_25, apple_shares_25),
          112010e6 / 15004697e3)
    check("Return on equity (end-of-period equity)",
          return_on_equity(apple_ni_25, fact("apple", "Equity", 2025, "73,733")), 112010 / 73733 * 100)

    # Undefined / invalid inputs must raise, not return a number.
    for name, call, error in [
        ("percentage change from zero", lambda: percentage_change(fact("x", "v", 1, "0"), apple_rev_24), CalculationError),
        ("CAGR with a negative value", lambda: cagr(capex_24, apple_rev_24, 1), CalculationError),
        ("USD vs shares", lambda: difference(apple_rev_24, Operand("15,004,697", unit="shares", scale=1000)), UnitMismatchError),
    ]:
        try:
            call()
            ok = False
        except error:
            ok = True
        checks.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  rejects {name}")

    # Verifier tolerance: LLM writes 19.5% for 19.495...%
    verdict = verify_claim("19.5%", percentage_change(apple_ni_24, apple_ni_25))
    checks.append(verdict["ok"])
    print(f"  {'PASS' if verdict['ok'] else 'FAIL'}  verify_claim('19.5%') against {verdict['computed']}%")
    wrong = verify_claim("2.88%", percentage_change(apple_rev_23, apple_rev_24))
    checks.append(not wrong["ok"])
    print(f"  {'PASS' if not wrong['ok'] else 'FAIL'}  verify_claim('2.88%') rejected; computed {wrong['computed']}%")

    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    return all(checks)


if __name__ == "__main__":
    raise SystemExit(0 if _self_test() else 1)
