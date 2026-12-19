"""Gemini client with structured JSON, deadline-aware retries, and response cache."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time
from typing import Protocol

from jsonschema import validate as validate_json

from . import config


class LLMClient(Protocol):
    async def complete(self, system: str, user: str, schema: dict, deadline: float,
                       cache_context: str = "") -> tuple[dict, dict]: ...


def _stable_hash(value) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _usage(response) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return 0, 0, 0
    incoming = int(getattr(usage, "prompt_token_count", 0) or 0)
    outgoing = int(getattr(usage, "candidates_token_count", 0) or 0)
    outgoing += int(getattr(usage, "thoughts_token_count", 0) or 0)
    cached = int(getattr(usage, "cached_content_token_count", 0) or 0)
    return incoming, outgoing, min(incoming, cached)


@dataclass
class _CallStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0

    def add(self, response):
        incoming, outgoing, cached = _usage(response)
        self.input_tokens += incoming
        self.output_tokens += outgoing
        self.cost_usd += ((incoming - cached) * config.PRICE_IN_PER_M +
                          cached * config.PRICE_CACHED_IN_PER_M +
                          outgoing * config.PRICE_OUT_PER_M) / 1_000_000
        self.calls += 1


class GeminiClient:
    def __init__(self, *, model: str | None = None, api_key: str | None = None,
                 cache_dir: str | Path | None = None, timeout_s: float | None = None,
                 cache_enabled: bool = True):
        api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use the Gemini Developer API")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError("Install requirements.txt to use the Gemini backend") from exc
        self.model = model or config.GEMINI_MODEL
        self.timeout_s = timeout_s or config.LLM_TIMEOUT_S
        self.cache_dir = Path(cache_dir or config.LLM_CACHE_DIR)
        self.cache_enabled = cache_enabled
        self.client = genai.Client(api_key=api_key)
        self._types = types

    def _cache_path(self, system, user, schema, cache_context):
        key = _stable_hash({"provider": "gemini", "model": self.model, "system": system,
                            "user": user, "schema": schema, "kb_hash": cache_context})
        return self.cache_dir / f"{key}.json"

    async def _request(self, system: str, user: str, schema: dict, deadline: float,
                       stats: _CallStats) -> str:
        attempt = 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("ticket analysis deadline exceeded")
            cfg = self._types.GenerateContentConfig(
                system_instruction=system, temperature=0, max_output_tokens=1400,
                response_mime_type="application/json", response_json_schema=schema)
            try:
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=self.model, contents=user, config=cfg), timeout=remaining)
                stats.add(response)
                try:
                    return response.text or ""
                except (AttributeError, ValueError):
                    return ""
            except Exception as exc:
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                try:
                    status = int(status)
                except (TypeError, ValueError):
                    status = str(status).upper()
                transient = (isinstance(exc, (TimeoutError, asyncio.TimeoutError, OSError)) or
                    status == 429 or (isinstance(status, int) and status >= 500) or
                    status in {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED"})
                if not transient or attempt >= 2:
                    raise
                delay = min(0.2 * (2 ** attempt) + random.uniform(0, 0.15), 1.0)
                if deadline - time.monotonic() <= delay + 0.15:
                    raise TimeoutError("insufficient deadline for Gemini retry") from exc
                await asyncio.sleep(delay)
                attempt += 1

    async def complete(self, system: str, user: str, schema: dict, deadline: float,
                       cache_context: str = "") -> tuple[dict, dict]:
        cache_path = self._cache_path(system, user, schema, cache_context)
        if self.cache_enabled and cache_path.is_file():
            stored = json.loads(cache_path.read_text(encoding="utf-8"))
            return stored["result"], stored["telemetry"]
        started = time.perf_counter()
        stats = _CallStats()
        content = await self._request(system, user, schema, deadline, stats)
        try:
            result = json.loads(content)
            validate_json(instance=result, schema=schema)
        except Exception as first_error:
            repair = (user + "\n\nThe previous response did not validate. Return a corrected JSON object only, "
                      "matching the required schema exactly. Validation issue: " + str(first_error)[:300])
            content = await self._request(system, repair, schema, deadline, stats)
            result = json.loads(content)
            validate_json(instance=result, schema=schema)
        telemetry = {"input_tokens": stats.input_tokens, "output_tokens": stats.output_tokens,
            "cost_usd": stats.cost_usd, "model": self.model,
            "latency_ms": (time.perf_counter() - started) * 1000, "calls": stats.calls}
        if self.cache_enabled:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"result": result, "telemetry": telemetry},
                                      ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(cache_path)
        return result, telemetry


class FakeClient:
    """Deterministic, zero-network client for pipeline and security work."""
    def __init__(self, response: dict | None = None, *, model: str = "fake"):
        self.response = response
        self.model = model
        self.calls = 0

    async def complete(self, system: str, user: str, schema: dict, deadline: float,
                       cache_context: str = "") -> tuple[dict, dict]:
        self.calls += 1
        if time.monotonic() > deadline:
            raise TimeoutError("ticket analysis deadline exceeded")
        result = dict(self.response or {
            "solvable": True, "solvable_reason": "This appears to be a standard support issue.",
            "is_clear": False, "missing_information": ["exact error message", "steps to reproduce"],
            "suggested_rewrite": "Please include the exact message and steps that caused the issue.",
            "module": "other", "requires_developer": False, "no_answer_in_kb": True,
            "used_source_ids": [], "public_summary": "No known solution is available in the knowledge base.",
            "public_steps": ["Please share the missing details so support can investigate."],
            "dev_root_cause": "", "dev_fix_steps": [], "dev_components": []})
        validate_json(instance=result, schema=schema)
        return result, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0,
                        "model": self.model, "latency_ms": 0, "calls": 1}


def client_from_env(*, no_cache: bool = False):
    """Create the configured provider client without exposing credentials to callers."""
    backend = config.LLM_BACKEND
    if backend == "gemini":
        return GeminiClient(cache_enabled=not no_cache)
    if backend == "fake":
        return FakeClient()
    raise ValueError("LLM_BACKEND must be 'gemini' or 'fake'")
