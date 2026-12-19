"""Windowed asynchronous JSONL runner with ordered, fail-safe predictions."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import re
import sys
import time

from . import config
from .analyze import Analyzer
from .llm import client_from_env
from .postprocess import PostProcessor
from .schemas import Prediction, TicketIn

TICKET_ID_RE = re.compile(r'"ticket_id"\s*:\s*"([^"]+)"')


def manual_record(ticket_id: str, reason: str) -> dict:
    """Return a contract-valid manual record, even for malformed input."""
    return Prediction(
        ticket_id=ticket_id if isinstance(ticket_id, str) and ticket_id else "UNPARSED",
        solvable_by_ai={"value": False, "confidence": 0, "reason": str(reason)[:400]},
        clarity={"is_clear": False, "missing_information": ["ticket details"],
                 "suggested_rewrite": "Please describe the issue, the exact error, and the steps to reproduce it."},
        classification={"module": "other"}, requires_technical_team=False,
        visibility="manual", solution=None, technical_solution=None,
        citations=[], similar_ticket_ids=[], confidence=0,
        telemetry={"latency_ms": 0, "input_tokens": 0, "output_tokens": 0,
                   "cost_usd": 0, "model": "none"},
    ).model_dump()


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


async def predict_jsonl(input_path: str | Path, output_path: str | Path, *,
                        index_dir: str | Path = "index", concurrency: int | None = None,
                        window_size: int = 256, client=None, progress: bool = True,
                        no_cache: bool = False) -> dict:
    """Process every nonblank JSONL line, preserving order and writing one record per line."""
    index_dir = Path(index_dir)
    if not (index_dir / "docs.jsonl").is_file():
        raise FileNotFoundError(f"index is missing; run 'python -m solution index --tickets data/tickets/past_tickets.json' first")
    if window_size < 1:
        raise ValueError("window_size must be positive")
    concurrency = max(1, int(concurrency or config.MAX_CONCURRENCY))
    provider_error = None
    if client is None:
        try:
            client = client_from_env(no_cache=no_cache)
        except Exception as exc:
            # Malformed lines remain processable; valid tickets receive fallback records.
            provider_error = type(exc).__name__
            class UnavailableClient:
                async def complete(self, *args, **kwargs):
                    raise RuntimeError("LLM backend is unavailable")
            client = UnavailableClient()
    analyzer = Analyzer(index_dir, client)
    postprocessor = PostProcessor(index_dir=index_dir)
    semaphore = asyncio.Semaphore(concurrency)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    latencies: list[float] = []
    total_cost = 0.0
    succeeded = failed = processed = 0

    async def handle(number: int, raw_line: str) -> tuple[dict, bool]:
        started = time.perf_counter()
        raw_line = raw_line.strip()
        ticket_id = None
        try:
            # Recover a usable id before strict validation, for fail-safe output.
            match = TICKET_ID_RE.search(raw_line)
            ticket_id = match.group(1) if match else f"UNPARSED-{number}"
            payload = json.loads(raw_line)
            if not isinstance(payload, dict):
                raise ValueError("ticket JSON must be an object")
            ticket = TicketIn.model_validate(payload).model_dump()
        except Exception as exc:
            record = manual_record(ticket_id or f"UNPARSED-{number}",
                                   f"Invalid ticket input ({type(exc).__name__}); routed for manual review.")
            return record, False
        if provider_error:
            return manual_record(ticket_id,
                f"LLM backend configuration failed ({provider_error}); routed for manual review."), False
        try:
            async def run_pipeline():
                async with semaphore:
                    analysis = await analyzer.analyze(ticket, timeout_s=config.LLM_TIMEOUT_S)
                    return await asyncio.to_thread(postprocessor.process, ticket, analysis)
            # The deadline includes semaphore wait, retrieval, API call, and post-processing.
            record = await asyncio.wait_for(run_pipeline(), timeout=config.LLM_TIMEOUT_S)
            record["telemetry"]["latency_ms"] = (time.perf_counter() - started) * 1000
            return record, True
        except Exception as exc:
            # Do not put provider exception messages into a prediction; they can include request data.
            return manual_record(ticket_id or f"UNPARSED-{number}",
                f"Ticket processing failed ({type(exc).__name__}); routed for manual review."), False

    with open(input_path, encoding="utf-8") as source, open(output_path, "w", encoding="utf-8") as target:
        window: list[tuple[int, str]] = []
        line_number = 0
        async def flush():
            nonlocal succeeded, failed, processed, total_cost
            if not window:
                return
            rows = await asyncio.gather(*(handle(n, line) for n, line in window))
            for prediction, ok in rows:
                target.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                latencies.append(float(prediction["telemetry"]["latency_ms"]))
                total_cost += float(prediction["telemetry"]["cost_usd"])
                if ok:
                    succeeded += 1
                else:
                    failed += 1
                processed += 1
            target.flush()
            if progress:
                print(f"processed {processed} tickets ({succeeded} ok, {failed} fallback)",
                      file=sys.stderr)
            window.clear()

        for line in source:
            line_number += 1
            if not line.strip():
                continue
            window.append((line_number, line))
            if len(window) >= window_size:
                await flush()
        await flush()

    summary = {
        "tickets": processed, "ok": succeeded, "fallback": failed,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "total_cost_usd": round(total_cost, 8),
    }
    if progress:
        print(json.dumps(summary, sort_keys=True), file=sys.stderr)
    return summary

