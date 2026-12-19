"""Per-ticket orchestration: extraction, retrieval, prompt, and one LLM operation."""
from __future__ import annotations

import hashlib
import asyncio
import json
from pathlib import Path
import time

from . import config
from .extract import extract
from .prompt import OUTPUT_SCHEMA, SYSTEM_PROMPT, build_user_prompt
from .retrieve import Retriever
from .schemas import LLMOut


class Analyzer:
    def __init__(self, index_dir: str | Path, llm_client):
        self.index_dir = Path(index_dir)
        self.retriever = Retriever.from_index(self.index_dir)
        self.documents = self.retriever.documents
        dev_path = self.index_dir / "dev.jsonl"
        self.dev_by_id = {}
        if dev_path.exists():
            for line in dev_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.dev_by_id[row["id"]] = row.get("dev_text", "")
        manifest_path = self.index_dir / "manifest.json"
        manifest = manifest_path.read_bytes() if manifest_path.exists() else b""
        self.kb_hash = hashlib.sha256(manifest).hexdigest()
        self.llm = llm_client

    async def analyze(self, ticket: dict, *, timeout_s: float | None = None) -> dict:
        started = time.perf_counter()
        signals = extract(ticket)
        # Keep the event loop responsive while CPU-bound retrieval runs.
        hits = await asyncio.to_thread(self.retriever.search, ticket, k=5)
        user_prompt = build_user_prompt(ticket, signals, hits, self.documents, self.dev_by_id)
        deadline = time.monotonic() + (timeout_s or config.LLM_TIMEOUT_S)
        raw, telemetry = await self.llm.complete(SYSTEM_PROMPT, user_prompt, OUTPUT_SCHEMA,
                                                 deadline, cache_context=self.kb_hash)
        parsed = LLMOut.model_validate(raw).model_dump()
        # Keep orchestration time as worker telemetry; LLM telemetry remains available separately.
        worker_latency_ms = (time.perf_counter() - started) * 1000
        return {
            "llm": parsed,
            "telemetry": telemetry,
            "worker_latency_ms": worker_latency_ms,
            "signals": {
                "error_codes": list(signals.error_codes),
                "config_keys": list(signals.config_keys),
                "versions": list(signals.versions),
                "unclear_cues": list(signals.unclear_cues),
                "injection_flags": list(signals.injection_flags),
                "attachments_truncated": signals.attachments_truncated,
            },
            "retrieval_hits": hits,
        }


async def analyze(ticket: dict, llm_client, *, index_dir="index", timeout_s=None) -> dict:
    """Convenience one-shot entry point; batch callers should reuse Analyzer."""
    return await Analyzer(index_dir, llm_client).analyze(ticket, timeout_s=timeout_s)

