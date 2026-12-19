"""Official assignment metrics and optional per-ticket diagnostics."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import statistics
import tempfile

from jsonschema import validate as validate_json

from . import config
from .runner import predict_jsonl


def _f1(predicted: list[bool], actual: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(predicted, actual))
    fp = sum(p and not g for p, g in zip(predicted, actual))
    fn = sum((not p) and g for p, g in zip(predicted, actual))
    denominator = 2 * tp + fp + fn
    return 1.0 if denominator == 0 else 2 * tp / denominator


def _nearest_rank(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    rows = sorted(values)
    return rows[max(0, math.ceil(p * len(rows)) - 1)]


def calculate_metrics(predictions: list[dict], gold_items: list[dict],
                      candidate_name: str = "", dataset_name: str = "practice_tickets.json") -> dict:
    if not gold_items:
        raise ValueError("gold dataset must contain at least one ticket")
    if len(predictions) != len(gold_items):
        raise ValueError("prediction count does not match gold ticket count")
    gold_by_id = {item["input"]["ticket_id"]: item for item in gold_items}
    pred_by_id = {pred["ticket_id"]: pred for pred in predictions}
    if len(gold_by_id) != len(gold_items) or len(pred_by_id) != len(predictions):
        raise ValueError("ticket IDs must be unique in the gold and prediction data")
    if set(gold_by_id) != set(pred_by_id):
        raise ValueError("prediction ticket IDs do not match gold ticket IDs")
    aligned = [(pred_by_id[tid], item) for tid, item in gold_by_id.items()]
    n = len(aligned)
    solvability = sum(pred["solvable_by_ai"]["value"] == item["gold"]["solvable_by_ai"]
                      for pred, item in aligned) / n
    clarity_f1 = _f1([not pred["clarity"]["is_clear"] for pred, _ in aligned],
                     [not item["gold"]["is_clear"] for _, item in aligned])
    technical_f1 = _f1([bool(pred["requires_technical_team"]) for pred, _ in aligned],
                       [bool(item["gold"]["requires_technical_team"]) for _, item in aligned])
    eligible = [(pred, item) for pred, item in aligned if item["gold"].get("relevant_source_ids", [])]
    citation_hit = (sum(bool({c["id"] for c in pred.get("citations", [])} &
                             set(item["gold"]["relevant_source_ids"])) for pred, item in eligible)
                    / len(eligible)) if eligible else 0.0
    average_cost = sum(float(pred["telemetry"]["cost_usd"]) for pred, _ in aligned) / n
    return {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": dataset_name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solvability, 4),
            "clarity_f1": round(clarity_f1, 4),
            "technical_routing_f1": round(technical_f1, 4),
            "citation_hit_rate": round(citation_hit, 4),
            "avg_cost_usd_per_ticket": round(average_cost, 4),
        },
    }


def _confusion(predicted: list[bool], actual: list[bool]) -> dict:
    return {
        "tp": sum(p and g for p, g in zip(predicted, actual)),
        "fp": sum(p and not g for p, g in zip(predicted, actual)),
        "fn": sum((not p) and g for p, g in zip(predicted, actual)),
        "tn": sum((not p) and (not g) for p, g in zip(predicted, actual)),
    }


def _diagnostics(predictions: list[dict], gold_items: list[dict], runner_summary: dict) -> dict:
    items = {i["input"]["ticket_id"]: i for i in gold_items}
    latencies = [float(p["telemetry"]["latency_ms"]) for p in predictions]
    costs = [float(p["telemetry"]["cost_usd"]) for p in predictions]
    input_tokens = [int(p["telemetry"]["input_tokens"]) for p in predictions]
    output_tokens = [int(p["telemetry"]["output_tokens"]) for p in predictions]
    rows, calibration = [], {key: [] for key in ("0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")}
    module_correct = 0
    retrieval_hits = retrieval_eligible = 0
    for pred in predictions:
        gold = items[pred["ticket_id"]]["gold"]
        citations = [c["id"] for c in pred.get("citations", [])]
        relevant = set(gold.get("relevant_source_ids", []))
        retrieved_ids = {h.get("id") for h in pred.get("debug", {}).get("retrieval_hits", [])}
        if relevant:
            retrieval_eligible += 1
            retrieval_hits += bool(relevant & retrieved_ids)
        module_ok = pred["classification"]["module"] == gold["module"]
        module_correct += module_ok
        confidence = float(pred.get("confidence", 0))
        bucket = min(int(confidence * 5), 4)
        bucket_name = ("0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0")[bucket]
        if relevant:
            calibration[bucket_name].append(bool(citations and citations[0] in relevant))
        rows.append({
            "ticket_id": pred["ticket_id"],
            "solvable_pred": pred["solvable_by_ai"]["value"],
            "solvable_gold": gold["solvable_by_ai"],
            "clear_pred": pred["clarity"]["is_clear"],
            "clear_gold": gold["is_clear"],
            "module_pred": pred["classification"]["module"],
            "module_gold": gold["module"],
            "technical_pred": pred["requires_technical_team"],
            "technical_gold": gold["requires_technical_team"],
            "citation_ids": citations,
            "relevant_source_ids": sorted(relevant),
            "citation_hit": bool(set(citations) & relevant),
            "retrieval_hit_at_5": bool(relevant & retrieved_ids),
            "latency_ms": pred["telemetry"]["latency_ms"],
            "input_tokens": pred["telemetry"]["input_tokens"],
            "output_tokens": pred["telemetry"]["output_tokens"],
            "cost_usd": pred["telemetry"]["cost_usd"],
            "confidence": confidence,
            "guard_edits": pred.get("debug", {}).get("guard_edits", 0),
            "prediction": pred,
        })
    reliability = {
        name: {"n": len(values), "top_citation_in_gold_rate": round(sum(values) / len(values), 4) if values else None}
        for name, values in calibration.items()
    }
    return {
        "dataset": "practice_tickets.json",
        "n_tickets": len(predictions),
        "official_metrics": None,
        "module_accuracy": round(module_correct / len(predictions), 4) if predictions else 0,
        "retrieval_hit_at_5": round(retrieval_hits / retrieval_eligible, 4) if retrieval_eligible else 0,
        "retrieval_eligible_tickets": retrieval_eligible,
        "confusion": {
            "solvability_positive_true": _confusion(
                [p["solvable_by_ai"]["value"] for p in predictions],
                [items[p["ticket_id"]]["gold"]["solvable_by_ai"] for p in predictions]),
            "clarity_unclear_positive": _confusion(
                [not p["clarity"]["is_clear"] for p in predictions],
                [not items[p["ticket_id"]]["gold"]["is_clear"] for p in predictions]),
            "technical_positive": _confusion(
                [p["requires_technical_team"] for p in predictions],
                [items[p["ticket_id"]]["gold"]["requires_technical_team"] for p in predictions]),
        },
        "latency_ms": {"p50": _nearest_rank(latencies, .50), "p95": _nearest_rank(latencies, .95),
                        "max": max(latencies, default=0)},
        "tokens": {"input_total": sum(input_tokens), "output_total": sum(output_tokens),
                    "input_average": round(statistics.mean(input_tokens), 2) if input_tokens else 0,
                    "output_average": round(statistics.mean(output_tokens), 2) if output_tokens else 0},
        "cost": {"total_usd": round(sum(costs), 8),
                 "average_usd_per_ticket": round(statistics.mean(costs), 8) if costs else 0},
        "guard_edits_total": sum(int(p.get("debug", {}).get("guard_edits", 0)) for p in predictions),
        "fallback_count": runner_summary["fallback"],
        "calibration": reliability,
        "tickets": rows,
    }


async def evaluate_file(gold_path: str | Path, out_path: str | Path, *,
                        details_path: str | Path | None = None, index_dir: str | Path = "index",
                        concurrency: int | None = None, no_cache: bool = False,
                        candidate_name: str | None = None) -> dict:
    gold_path = Path(gold_path)
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    if not isinstance(gold_items, list) or not gold_items:
        raise ValueError("gold file must be a non-empty JSON list")
    inputs = []
    for row in gold_items:
        if not isinstance(row, dict) or not isinstance(row.get("input"), dict) or not isinstance(row.get("gold"), dict):
            raise ValueError("each gold entry must contain input and gold objects")
        inputs.append(row["input"])
    with tempfile.TemporaryDirectory(prefix="ticket-eval-") as tmpdir:
        input_jsonl = Path(tmpdir) / "inputs.jsonl"
        prediction_jsonl = Path(tmpdir) / "predictions.jsonl"
        input_jsonl.write_text("".join(json.dumps(ticket, ensure_ascii=False) + "\n" for ticket in inputs),
                               encoding="utf-8")
        runner_summary = await predict_jsonl(input_jsonl, prediction_jsonl, index_dir=index_dir,
            concurrency=concurrency, no_cache=no_cache, progress=False)
        predictions = [json.loads(line) for line in prediction_jsonl.read_text(encoding="utf-8").splitlines() if line]
    metrics = calculate_metrics(predictions, gold_items,
        candidate_name if candidate_name is not None else config.CANDIDATE_NAME,
        dataset_name=gold_path.name)
    schema_path = Path("data/schema/metrics.schema.json")
    if schema_path.exists():
        validate_json(instance=metrics, schema=json.loads(schema_path.read_text(encoding="utf-8")))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    diagnostics = _diagnostics(predictions, gold_items, runner_summary)
    diagnostics["official_metrics"] = metrics["metrics"]
    diagnostics["fallback_count"] = runner_summary["fallback"]
    if details_path:
        details_path = Path(details_path)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        details_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"metrics": metrics, "diagnostics": diagnostics}
