"""Command line entry points for index, predict, evaluate, and role-safe view."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .access import AccessError, render
from .evaluate import evaluate_file
from .kb import build_index
from .runner import predict_jsonl


def _view(args) -> int:
    try:
        found = None
        with open(args.predictions, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("ticket_id") == args.ticket_id:
                    found = row
                    break
        if found is None:
            raise KeyError("ticket not found")
        print(json.dumps(render(found, args.role, args.user, args.assigned_to), ensure_ascii=False))
        return 0
    except (OSError, KeyError, AccessError, ValueError, TypeError) as exc:
        print(json.dumps({"error": str(exc)}))
        return 2


def _index(args) -> int:
    try:
        manifest = build_index(args.tickets, args.output, args.modules, args.practice)
        print(json.dumps(manifest, sort_keys=True))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


def _predict(args) -> int:
    try:
        summary = asyncio.run(predict_jsonl(
            args.input, args.output, index_dir=args.index,
            concurrency=args.concurrency,
        ))
        return 0 if summary["fallback"] == 0 else 1
    except FileNotFoundError as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


def _evaluate(args) -> int:
    try:
        result = asyncio.run(evaluate_file(
            args.gold, args.out, details_path=args.details, index_dir=args.index,
            concurrency=args.concurrency, no_cache=args.no_cache,
        ))
        if result["diagnostics"]["fallback_count"]:
            print(f"warning: {result['diagnostics']['fallback_count']} tickets used manual fallback",
                  file=sys.stderr)
        print(json.dumps(result["metrics"], ensure_ascii=False, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2
    except (OSError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="solution")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="build the deterministic knowledge-base index")
    index.add_argument("--tickets", required=True)
    index.add_argument("--output", default="index")
    index.add_argument("--modules")
    index.add_argument("--practice")

    predict = sub.add_parser("predict", help="analyse tickets from JSONL input")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--index", default="index")
    predict.add_argument("--concurrency", type=int)

    evaluate = sub.add_parser("evaluate", help="compute assignment metrics")
    evaluate.add_argument("--gold", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--details")
    evaluate.add_argument("--no-cache", action="store_true")
    evaluate.add_argument("--concurrency", type=int)
    evaluate.add_argument("--index", default="index")

    view = sub.add_parser("view", help="show only the fields a viewer is allowed to access")
    view.add_argument("--predictions", required=True)
    view.add_argument("--ticket-id", required=True)
    view.add_argument("--role", required=True)
    view.add_argument("--user")
    view.add_argument("--assigned-to")

    args = parser.parse_args(argv)
    if args.command == "index":
        return _index(args)
    if args.command == "predict":
        return _predict(args)
    if args.command == "view":
        return _view(args)
    return _evaluate(args)

