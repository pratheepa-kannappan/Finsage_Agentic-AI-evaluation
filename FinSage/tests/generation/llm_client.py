"""
FinSage - LLM Client (POC: generation stage)

Purpose
-------
The only module that talks to a language model. It takes the provider-neutral
request from prompt_builder (system text, user text, JSON schema) and returns
an LLMResponse with the parsed JSON answer.

Providers
---------
    groq      FREE hosted open-weight models (default: gpt-oss-120b) through Groq's
              OpenAI-compatible API - free API key at https://console.groq.com/keys,
              no card; rate-limited (429s are retried using Retry-After)
    ollama    local open-weight model through Ollama (http://localhost:11434);
              free and offline, but slow on a CPU-only laptop - use a small model
    claude    Claude Opus 5.5 (claude-opus-5-5) through the official Anthropic SDK (paid)
              - structured outputs (output_config.format, JSON schema)
              - adaptive thinking (always on for Opus 5.5) = internal chain of thought
              - effort from FINSAGE_LLM_EFFORT (default "medium")
              - system prompt prompt-cached (cache_control) - it is byte-stable
              - server-side refusal fallback (fallbacks="default"): if a safety
                classifier declines, the API re-runs the request on Anthropic's
                recommended fallback model; a final refusal is reported, not hidden
    offline   deterministic template writer (no network, no LLM). Builds the
              answer directly from the evidence pack. Used for tests, for running
              without an API key, and as the "no-LLM" baseline in evaluation.

Configuration (environment or the project .env file)
----------------------------------------------------
    FINSAGE_LLM_PROVIDER   groq | ollama | claude | offline
                           (default: the first provider with a key: groq, claude; else offline)
    GROQ_API_KEY           Groq API key (free)
    FINSAGE_GROQ_MODEL     default openai/gpt-oss-120b
    FINSAGE_OLLAMA_MODEL   default qwen2.5:3b       OLLAMA_BASE_URL default http://localhost:11434/v1
    ANTHROPIC_API_KEY      Anthropic API key (paid)
    FINSAGE_LLM_MODEL      Claude model, default claude-opus-5-5
    FINSAGE_LLM_EFFORT     low | medium | high | xhigh | max   (default medium)

Open-weight models have no hidden thinking step, so their provider asks for
a "reasoning" key written BEFORE "answer" (explicit chain of thought). It is
kept in raw_text for auditing and never shown or verified as the answer.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT = "medium"
MAX_TOKENS = 16000


# ============================================================
# CONFIG
# ============================================================

def load_env() -> None:
    """Load KEY=VALUE pairs from FinSage/.env and D1-VIT/.env without overriding the environment."""

    for env_path in (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / ".env"):
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    value = value.strip().strip('"').strip("'")
                    if value and not os.environ.get(key.strip()):
                        os.environ[key.strip()] = value


# ============================================================
# RESPONSE
# ============================================================

class LLMError(RuntimeError):
    """The model call failed or returned no usable answer."""


@dataclass
class LLMResponse:
    provider: str
    model: str
    parsed: dict
    raw_text: str
    stop_reason: str | None = None
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0
    served_by_fallback: bool = False
    request_id: str | None = None


# ============================================================
# CLAUDE
# ============================================================

class ClaudeProvider:

    name = "claude"

    def __init__(self, model: str | None = None, effort: str | None = None, use_fallbacks: bool = True):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()        # ANTHROPIC_API_KEY / auth profile from the environment
        self.model = model or os.environ.get("FINSAGE_LLM_MODEL") or DEFAULT_MODEL
        self.effort = effort or os.environ.get("FINSAGE_LLM_EFFORT") or DEFAULT_EFFORT
        self.use_fallbacks = use_fallbacks

    def generate(self, request: dict) -> LLMResponse:

        anthropic = self.anthropic
        started = time.perf_counter()

        params = dict(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=[{"type": "text", "text": request["system"], "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": request["user"]}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": request["schema"]},
            },
        )

        try:
            if self.use_fallbacks:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params,
                )
            else:
                response = self.client.messages.create(**params)
        except anthropic.AuthenticationError as error:
            raise LLMError("Anthropic authentication failed: set ANTHROPIC_API_KEY in .env") from error
        except anthropic.BadRequestError as error:
            raise LLMError(f"Bad request to Claude: {error.message}") from error
        except anthropic.RateLimitError as error:
            raise LLMError("Claude rate limit reached; retry later") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Claude API error {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach the Claude API (network)") from error

        # Check stop_reason before reading content.
        if response.stop_reason == "refusal":
            category = getattr(response.stop_details, "category", None) if response.stop_details else None
            raise LLMError(f"Claude declined the request (refusal, category={category})")
        if response.stop_reason == "max_tokens":
            raise LLMError("Claude hit max_tokens before finishing the answer")

        text = next((b.text for b in response.content if b.type == "text"), "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise LLMError(f"Claude returned invalid JSON: {text[:200]}") from error

        usage = response.usage
        fallback = any(getattr(entry, "type", "") == "fallback_message" for entry in (getattr(usage, "iterations", None) or []))

        return LLMResponse(
            provider=self.name,
            model=response.model,
            parsed=parsed,
            raw_text=text,
            stop_reason=response.stop_reason,
            usage={
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", None),
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", None),
            },
            latency_ms=round((time.perf_counter() - started) * 1000),
            served_by_fallback=fallback,
            request_id=getattr(response, "_request_id", None),
        )


# ============================================================
# OPEN-WEIGHT MODELS (OpenAI-compatible chat API: Groq, Ollama)
# ============================================================

COT_INSTRUCTION = (
    "\n\nWrite the JSON object with these keys in this order: "
    '"reasoning" (your Steps 1-5 from the reasoning procedure, brief), then "answer", "citations", '
    '"used_numbers", "insufficient_evidence", "reasoning_summary". Return only the JSON object.'
)


def _parse_json(text: str) -> dict:
    """JSON object from the model text (tolerates ```json fences and leading prose)."""

    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def _conform(parsed: dict, schema: dict) -> dict:
    """Keep the schema keys with the right types (models without strict schemas drift)."""

    out = {}
    for key, spec in schema["properties"].items():
        value = parsed.get(key)
        if spec["type"] == "array":
            value = [str(v) for v in value] if isinstance(value, list) else ([str(value)] if value else [])
        elif spec["type"] == "boolean":
            value = value if isinstance(value, bool) else str(value).lower() == "true"
        else:
            value = "" if value is None else str(value)
        out[key] = value
    if not out["answer"].strip():
        raise LLMError("The model returned no answer text")
    return out


class OpenAICompatibleProvider:
    """Chat-completions API in JSON mode; used for Groq (hosted, free) and Ollama (local)."""

    def __init__(self, name: str, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 120.0, max_retries: int = 3):
        import httpx

        self.httpx = httpx
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.client = httpx.Client(base_url=self.base_url, headers=headers, timeout=timeout)

    def _available_models(self) -> str:
        try:
            ids = [m["id"] for m in self.client.get("/models").json().get("data", [])]
            return ", ".join(sorted(ids)[:25])
        except Exception:
            return "(could not list models)"

    def generate(self, request: dict) -> LLMResponse:

        httpx = self.httpx
        started = time.perf_counter()
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": request["system"]},
                {"role": "user", "content": request["user"] + COT_INSTRUCTION},
            ],
            "temperature": 0,
            "max_tokens": 4000,
            "response_format": {"type": "json_object"},
        }

        response = None
        waited = 0.0                       # rate-limit waiting is not model latency
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.post("/chat/completions", json=body)
            except httpx.ConnectError as error:
                hint = " - is Ollama running? (ollama serve)" if self.name == "ollama" else ""
                raise LLMError(f"Could not reach {self.name} at {self.base_url}{hint}") from error
            except httpx.TimeoutException as error:
                raise LLMError(f"{self.name} timed out") from error
            except httpx.TransportError as error:
                # Dropped connection / protocol error: transient, retry with backoff.
                if attempt < self.max_retries:
                    print(f"[INFO] {self.name} connection dropped ({type(error).__name__}); retrying")
                    time.sleep(2 ** attempt)
                    continue
                raise LLMError(f"{self.name} connection failed: {error}") from error

            if response.status_code == 429 and re.search(r"per day|\(TPD\)|\(RPD\)", response.text):
                # Daily quota: retrying within this run cannot succeed.
                retry = re.search(r"try again in ([\dhms.]+)", response.text)
                raise LLMError(f"{self.name} daily limit reached for {self.model}"
                               + (f"; retry in {retry.group(1)}" if retry else ""))
            if response.status_code in (429, 500, 502, 503) and attempt < self.max_retries:
                wait = min(float(response.headers.get("retry-after") or 2 ** (attempt + 1)), 60)
                print(f"[INFO] {self.name} HTTP {response.status_code}; retrying in {wait:.0f}s")
                time.sleep(wait)
                waited += wait
                continue
            break

        if response.status_code == 401:
            raise LLMError(f"{self.name} authentication failed: check the API key in .env")
        if response.status_code == 404 or "model_not_found" in response.text:
            raise LLMError(f"{self.name} model '{self.model}' not found. Available: {self._available_models()}")
        if response.status_code >= 400:
            raise LLMError(f"{self.name} API error {response.status_code}: {response.text[:300]}")

        data = response.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMError(f"{self.name} hit max_tokens before finishing the answer")

        text = choice["message"].get("content") or ""
        try:
            parsed = _conform(_parse_json(text), request["schema"])
        except (json.JSONDecodeError, AttributeError) as error:
            raise LLMError(f"{self.name} returned invalid JSON: {text[:200]}") from error

        usage = data.get("usage") or {}
        return LLMResponse(
            provider=self.name,
            model=data.get("model", self.model),
            parsed=parsed,
            raw_text=text,
            stop_reason=choice.get("finish_reason"),
            usage={"input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens"),
                   "rate_limit_wait_ms": round(waited * 1000)},
            latency_ms=round((time.perf_counter() - started - waited) * 1000),
            request_id=response.headers.get("x-request-id"),
        )


def groq_provider(model: str | None = None) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        "groq", "https://api.groq.com/openai/v1",
        model or os.environ.get("FINSAGE_GROQ_MODEL") or "openai/gpt-oss-120b",
        api_key=os.environ["GROQ_API_KEY"],
    )


def ollama_provider(model: str | None = None) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        "ollama", os.environ.get("OLLAMA_BASE_URL") or "http://localhost:11434/v1",
        model or os.environ.get("FINSAGE_OLLAMA_MODEL") or "qwen2.5:3b",
        timeout=600.0,               # CPU inference is slow
    )


# ============================================================
# OFFLINE (deterministic, no LLM)
# ============================================================

CHANGE_OPERATIONS = {"difference", "percentage_change", "percentage_point_change", "cagr", "growth_series", "compare"}


class OfflineProvider:
    """
    Writes the answer straight from the evidence pack with fixed templates.
    It follows the same rules as the prompt (only allowed numbers, citations,
    insufficient-evidence wording), so the whole pipeline - including the
    numeric verifier - can run without an API key.
    """

    name = "offline"
    model = "finsage-template-v1"

    def generate(self, request: dict) -> LLMResponse:

        started = time.perf_counter()
        pack = request["pack"]
        sentences, citations, numbers = [], [], []

        def cite(ref: str) -> str:
            if ref not in citations:
                citations.append(ref)
            return f"[{ref}]"

        def short(value_text: str) -> str:
            # "$416.161 billion (416,161 USD millions)" -> "$416.161 billion"
            return value_text.split(" (")[0]

        for fact in pack.facts:
            value = short(fact["value_text"])
            numbers.append(value)
            sentences.append(
                f"{fact['company']} reported {fact['metric'].lower()} of {value} in fiscal {fact['period_year']} {cite(fact['id'])}."
            )

        for calc in pack.calculations:
            display = calc["display"].lstrip("+")
            numbers.append(display)
            label = calc["readable_label"]
            if calc["operation"] in CHANGE_OPERATIONS:
                direction = f" ({calc['direction']})" if calc["direction"] else ""
                sentences.append(f"{label}: {display}{direction} {cite(calc['id'])}.")
            else:
                sentences.append(f"{label} was {display} {cite(calc['id'])}.")

        if pack.intent == "qualitative":
            seen = set()
            for passage in pack.passages:
                if len(seen) >= 3:
                    break
                first = re.split(r"(?<=[.!?])\s+", passage["text"])[0]
                first = re.sub(r"-\[([A-Z_]+)\]->", lambda m: m.group(1).lower().replace("_", " "), first)
                first = re.sub(r"\$?\d[\d,.]*\s*(?:%|billion|million)?", "", first)   # no unverified figures
                first = re.sub(r"\s*\(\s*(?:[A-Z][a-z]+)?\s*\)", "", first).strip().rstrip(".")
                if first.lower() in seen:
                    continue                      # the same text in both fiscal years
                seen.add(first.lower())
                sentences.append(f"{first} {cite(passage['id'])}.")

        insufficient = bool(pack.gaps) and pack.intent != "qualitative" and not (pack.facts or pack.calculations)
        if pack.gaps and pack.intent != "qualitative":
            sentences.append("Not available in the verified evidence: " + "; ".join(g.rstrip(".") for g in pack.gaps[:3]) + ".")

        if not sentences:
            sentences = ["The retrieved evidence does not answer this question."]
            insufficient = True

        parsed = {
            "answer": " ".join(sentences),
            "citations": citations,
            "used_numbers": numbers,
            "insufficient_evidence": insufficient,
            "reasoning_summary": "Template answer assembled directly from the verified facts, calculations and top passages.",
        }

        return LLMResponse(self.name, self.model, parsed, json.dumps(parsed), "end_turn",
                           latency_ms=round((time.perf_counter() - started) * 1000))


# ============================================================
# FACTORY
# ============================================================

def get_provider(name: str | None = None, **kwargs):
    """
    The requested provider if it is configured; with no name, the first
    provider that has a key (groq, then claude); otherwise offline.
    """

    load_env()
    name = (name or os.environ.get("FINSAGE_LLM_PROVIDER") or "").lower()
    has_claude = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                      or os.environ.get("ANTHROPIC_PROFILE"))
    has_groq = bool(os.environ.get("GROQ_API_KEY"))

    if name == "offline":
        return OfflineProvider()
    if name == "ollama":
        return ollama_provider(kwargs.get("model"))
    if name == "groq" and has_groq or name == "" and has_groq:
        return groq_provider(kwargs.get("model"))
    if name == "claude" and has_claude or name == "" and has_claude:
        return ClaudeProvider(**kwargs)

    if name in ("groq", "claude"):
        key = "GROQ_API_KEY" if name == "groq" else "ANTHROPIC_API_KEY"
        print(f"[WARNING] provider '{name}' requested but {key} is empty in D1-VIT/.env; using the offline provider.")
        return OfflineProvider()
    if name == "":
        return OfflineProvider()

    raise ValueError(f"Unknown LLM provider '{name}' (use groq, ollama, claude or offline)")


# ============================================================
# DEMO: check the LLM connection with a small fixed evidence pack
# ============================================================

if __name__ == "__main__":
    import argparse

    from evidence_formatter import EvidencePack
    from prompt_builder import build_request

    parser = argparse.ArgumentParser(description="Check the LLM provider (no Neo4j needed)")
    parser.add_argument("--provider", choices=["groq", "ollama", "claude", "offline"])
    args = parser.parse_args()

    sample = EvidencePack(
        question="What was Apple's revenue growth from 2024 to 2025?", intent="calculation",
        reasoning_status="ok", companies=["apple"], years=[2024, 2025],
        facts=[
            {"id": "F1", "company": "Apple Inc.", "metric": "Revenue", "period_year": 2024,
             "value_text": "$391.035 billion (391,035 USD millions)", "filing": "apple-2024-10k",
             "cell": "T23:R2C0", "chunk": "apple-2024-table-0014"},
            {"id": "F2", "company": "Apple Inc.", "metric": "Revenue", "period_year": 2025,
             "value_text": "$416.161 billion (416,161 USD millions)", "filing": "apple-2025-10k",
             "cell": "T23:R2C0", "chunk": "apple-2025-table-0014"},
        ],
        calculations=[{"id": "C1", "label": "apple Revenue FY2024 -> FY2025: % change",
                       "readable_label": "Apple Inc. Revenue FY2024 -> FY2025: % change",
                       "operation": "percentage_change", "display": "+6.43%",
                       "formula": "(416,161 - 391,035) / 391,035 x 100 = 6.43%", "direction": "increase",
                       "inputs": ["F1", "F2"], "warnings": []}],
        allowed_numbers=["391,035", "$391.035 billion", "416,161", "$416.161 billion", "6.43%", "6.4%"],
    )

    provider = get_provider(args.provider)
    print(f"[INFO] provider: {provider.name} ({provider.model})")
    try:
        result = provider.generate(build_request(sample))
    except LLMError as error:
        raise SystemExit(f"[ERROR] {error}")
    print(f"answer        : {result.parsed['answer']}")
    print(f"citations     : {result.parsed['citations']}")
    print(f"used_numbers  : {result.parsed['used_numbers']}")
    print(f"insufficient  : {result.parsed['insufficient_evidence']}")
    print(f"latency       : {result.latency_ms} ms   usage: {result.usage}")
