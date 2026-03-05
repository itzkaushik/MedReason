"""
agents/llm.py
=============
LLM call helpers, model profiles, fallback chains, bias profiles,
availability probe, safety filter, and the dead-letter queue (DLQ).
V10-P5: temperature and seed kwargs; RESEARCH defaults to temperature=0.0.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Optional

import litellm
from pydantic import BaseModel, ValidationError

from core.schemas import Complexity, LLM_TIMEOUT_SECS
from core.state import PipelineState

try:
    import aiohttp
    HAS_AIOHTTP = True
except ImportError:
    HAS_AIOHTTP = False

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

litellm.set_verbose = False
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# MODEL CONFIGURATION
# ══════════════════════════════════════════════════════════════════

ACTIVE_PROFILE = "gemini_only"   # "gemini_only" | "openrouter" | "mixed" | "local_heavy"

MODEL_PROFILES = {
   "gemini_only": {
    "frontier_a": "gemini/gemini-2.5-flash",
    "frontier_b": "gemini/gemini-2.5-flash",
    "mid":        "gemini/gemini-2.5-flash-lite",
    "small":      "gemini/gemini-2.5-flash-lite",
},
    "openrouter": {
    "frontier_a": "openrouter/anthropic/claude-sonnet-4.5",
    "frontier_b": "openrouter/google/gemini-3-pro-preview",
    "mid":        "openrouter/mistralai/mistral-small-3.2-24b-instruct-2506",
    "small":      "openrouter/google/gemini-2.5-flash-lite",
},
    "mixed": {
        "frontier_a": "gpt-4o",
        "frontier_b": "openrouter/anthropic/claude-3.5-sonnet",
        "mid":        "gemini/gemini-2.5-flash",
        "small":      "gemini/gemini-2.5-flash",
    },
    "local_heavy": {
        "frontier_a": "openrouter/anthropic/claude-3.5-sonnet",
        "frontier_b": "ollama/llama3",
        "mid":        "ollama/llama3",
        "small":      "ollama/llama3",
    },
}
MODELS = MODEL_PROFILES[ACTIVE_PROFILE]

FALLBACK_CHAINS: dict[str, list[str]] = {
    "gemini/gemini-2.5-pro":                      ["gemini/gemini-2.5-flash", "ollama/llama3"],
    "gemini/gemini-2.5-flash":                    ["gemini/gemini-2.5-pro",   "ollama/llama3"],
    "gpt-4o":                                     ["openrouter/anthropic/claude-3.5-sonnet", "ollama/llama3"],
    "claude-sonnet-4-5":                          ["gpt-4o", "openrouter/openai/gpt-4-turbo"],
    "openrouter/anthropic/claude-3.5-sonnet":     ["openrouter/openai/gpt-4-turbo", "ollama/llama3"],
    "openrouter/openai/gpt-4-turbo":              ["openrouter/anthropic/claude-3.5-sonnet", "openrouter/openai/gpt-3.5-turbo"],
    "openrouter/openai/gpt-3.5-turbo":            ["openrouter/anthropic/claude-3.5-sonnet", "ollama/llama3"],
    "openrouter/mistralai/mistral-7b-instruct":   ["ollama/llama3"],
    "ollama/llama3":                              ["openrouter/anthropic/claude-3.5-sonnet"],
    "vllm/llama-3-70b":                           ["ollama/llama3", "openrouter/openai/gpt-3.5-turbo"],
}

MODEL_BIAS_PROFILES: dict[str, dict] = {
    "gemini": {
        "family":          "gemini",
        "known_biases":    ["verbose authoritative-sounding answers",
                            "underweights uncertainty when answer appears coherent",
                            "strong prior toward consensus positions"],
        "critique_probes": ["Are there adversarial inputs that break this?",
                            "Does this handle boundary conditions explicitly?",
                            "What second-order effects are unaddressed?",
                            "Is this overconfident given actual uncertainty?"],
    },
    "openai": {
        "family":          "openai",
        "known_biases":    ["overconfident on factual claims",
                            "action-oriented over nuanced analysis"],
        "critique_probes": ["What implicit assumptions is this making?",
                            "Are there logical dependencies that break under edge cases?"],
    },
    "anthropic": {
        "family":          "anthropic",
        "known_biases":    ["over-hedges reducing clarity",
                            "applies safety framing to technical problems"],
        "critique_probes": ["Is this too conservative where pragmatic efficiency matters?",
                            "Are performance implications being underweighted?"],
    },
    "meta": {
        "family":          "meta",
        "known_biases":    ["brittle on complex structured output schemas",
                            "weaker multi-step logical chains"],
        "critique_probes": ["Is the logical chain complete without gaps?",
                            "Are all sub-steps justified, not just asserted?"],
    },
}

def get_model_family(m: str) -> str:
    if "gemini" in m:                                return "gemini"
    if "gpt" in m or "openai" in m:                  return "openai"
    if "claude" in m or "anthropic" in m:            return "anthropic"
    if "llama" in m or "ollama" in m or "vllm" in m: return "meta"
    return "unknown"

def get_bias_profile(m: str) -> dict:
    return MODEL_BIAS_PROFILES.get(get_model_family(m), {})

def check_monoculture(models: list[str]) -> tuple[bool, str]:
    families = {get_model_family(m) for m in models}
    is_mono  = len(families) == 1
    warn     = (f"⚠️  MONOCULTURE: all models are '{list(families)[0]}'-family. "
                "Use ACTIVE_PROFILE='mixed' for critical work." if is_mono else "")
    return is_mono, warn

# ══════════════════════════════════════════════════════════════════
# SAFETY FILTER / DLQ
# ══════════════════════════════════════════════════════════════════

class SafetyFilterError(Exception):
    def __init__(self, model: str, original_error: Exception):
        self.model          = model
        self.original_error = original_error
        super().__init__(f"Safety filter on {model}: {original_error}")

def is_safety_filter_error(exc: Exception) -> bool:
    msg     = str(exc).lower()
    signals = [
        "safety", "content_filter", "content filter", "filtered", "recitation",
        "blocked", "policy violation", "violates", "harm",
        "finish_reason: content_filter", "finish_reason: safety",
    ]
    return any(s in msg for s in signals)

_dead_letter_queue: list[dict] = []

def record_dlq(model: str, stage: str, exc: Exception,
               system: str, user: str) -> str:
    dlq_id = str(uuid.uuid4())[:8]
    _dead_letter_queue.append({
        "id": dlq_id, "timestamp": time.time(),
        "model": model, "stage": stage, "error": str(exc),
        "system": system[:500], "user": user[:500],
        "status": "pending", "resumed_with": None,
    })
    log.warning(f"  [DLQ] Safety filter on {model} at '{stage}' → id={dlq_id}")
    return dlq_id

def get_dlq() -> list[dict]:
    """Accessor for external modules (api/routes.py)."""
    return _dead_letter_queue

# ══════════════════════════════════════════════════════════════════
# E1: OS-AGNOSTIC AVAILABILITY PROBE
# ══════════════════════════════════════════════════════════════════

class AvailabilityProbe:
    _cache: dict[str, bool] = {}

    @classmethod
    async def is_available(cls, model: str) -> bool:
        if model in cls._cache:
            return cls._cache[model]
        if model.startswith("ollama/"):
            available = await cls._probe_http("http://localhost:11434/api/tags")
        elif model.startswith("vllm/"):
            available = await cls._probe_http("http://localhost:8001/health")
        else:
            available = True
        cls._cache[model] = available
        log.info(f"  [probe] {model}: {'ok' if available else 'unavailable'}")
        return available

    @classmethod
    async def _probe_http(cls, url: str) -> bool:
        if HAS_HTTPX:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    r = await client.get(url)
                    return r.status_code == 200
            except Exception:
                return False
        if HAS_AIOHTTP:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                            url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        return resp.status == 200
            except Exception:
                return False
        import urllib.request
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            return False

    @classmethod
    async def filter_chain(cls, chain: list[str]) -> list[str]:
        results = []
        for model in chain:
            is_local = model.startswith(("ollama/", "vllm/"))
            if not is_local or await cls.is_available(model):
                results.append(model)
        return results

# ══════════════════════════════════════════════════════════════════
# LLM CALL HELPERS
# V10-P5: temperature and seed; RESEARCH defaults temperature=0.0
# ══════════════════════════════════════════════════════════════════

async def llm(model: str, system: str, user: str,
              state: Optional[PipelineState] = None,
              stage: str = "",
              temperature: Optional[float] = None,
              seed: Optional[int] = None) -> str:
    t0    = time.time()
    chain = [model] + [m for m in FALLBACK_CHAINS.get(model, []) if m != model]
    chain = await AvailabilityProbe.filter_chain(chain)

    eff_temp = temperature if temperature is not None else (
        0.0 if (state and state.complexity == Complexity.RESEARCH) else 0.7)

    for attempt, active in enumerate(chain):
        is_local = active.startswith(("ollama/", "vllm/"))
        if is_local and state:
            state.local_model_active = True
        try:
            kwargs = dict(
    model=active,
    messages=[
        {"role": "system", "content": system},
        {"role": "user", "content": user}
    ],
    temperature=eff_temp,
    max_tokens=1200
)
            if seed is not None:
                kwargs["seed"] = seed
            resp = await asyncio.wait_for(
                litellm.acompletion(**kwargs), timeout=LLM_TIMEOUT_SECS)
            content = resp.choices[0].message.content or ""
            tokens  = resp.usage.total_tokens if resp.usage else 0
            if state and stage:
                state.stage_timings[stage] = (
                    state.stage_timings.get(stage, 0) + (time.time() - t0))
                state.stage_tokens[stage] = (
                    state.stage_tokens.get(stage, 0) + tokens)
            if active != model:
                log.warning(f"  [fallback] {model} → {active}")
            log.info(f"  [{stage}] {tokens} tok  {time.time()-t0:.1f}s")
            return content

        except asyncio.TimeoutError:
            log.warning(f"  Timeout ({active})")
        except Exception as e:
            if is_safety_filter_error(e):
                dlq_id = record_dlq(active, stage, e, system, user)
                if state:
                    state.safety_reroutes += 1
                    state.emit("safety_reroute",
                               f"Safety filter on {active} at {stage} "
                               f"(dlq={dlq_id})")
                continue
            wait = min(2 ** attempt, 8)
            log.warning(f"  Error ({active}): {e} — retry in {wait}s")
            await asyncio.sleep(wait)

    raise RuntimeError(f"All models exhausted for '{stage}'")


async def llm_structured(model: str, system: str, user: str,
                          schema: type[BaseModel],
                          state: Optional[PipelineState] = None,
                          stage: str = "",
                          temperature: Optional[float] = None,
                          seed: Optional[int] = None) -> BaseModel:
    for attempt in range(2):
        raw   = await llm(model, system, user, state=state, stage=stage,
                          temperature=temperature, seed=seed)
        clean = raw.replace("```json", "").replace("```", "").strip()
        s, e  = clean.find("{"), clean.rfind("}")
        if s != -1 and e != -1:
            clean = clean[s:e+1]
        try:
            return schema.model_validate_json(clean)
        except (ValidationError, json.JSONDecodeError) as err:
            if attempt == 0:
                log.warning(f"  Parse fail ({schema.__name__}), repairing")
                user = (f"Validation error: {err}\nBad response: {raw[:400]}\n\n"
                        f"Respond ONLY with valid JSON:\n"
                        f"{json.dumps(schema.model_json_schema(), indent=2)}")
            else:
                raise RuntimeError(f"Structured output failed: {err}") from err
