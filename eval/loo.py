"""Leave-one-out retrieval evaluation on past tickets only (no practice data)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution.retrieve import Retriever


def evaluate(tickets_path: str | Path, index_dir: str | Path) -> dict:
    tickets = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
    # Use the phase-2 sanitized documents, ensuring no developer text enters retrieval.
    docs_path = Path(index_dir) / "docs.jsonl"
    all_docs = [json.loads(line) for line in docs_path.read_text(encoding="utf-8").splitlines() if line]
    ticket_docs = [d for d in all_docs if d["type"] == "ticket"]
    results = {name: {"hits": 0, "reciprocal_rank": 0.0, "n": 0}
               for name in ("bm25", "bm25_char", "bm25_exact", "bm25_char_exact")}
    scored = 0
    for ticket in tickets:
        gold_codes = set(ticket.get("error_codes") or [])
        if not gold_codes:
            continue
        pseudo_gold = {d["id"] for d in ticket_docs if d["id"] != ticket["ticket_id"]
                       and gold_codes.intersection(d.get("error_codes", []))}
        if not pseudo_gold:
            continue
        scored += 1
        remaining = [d for d in all_docs if not (d["type"] == "ticket" and d["id"] == ticket["ticket_id"])]
        code_map: dict[str, list[str]] = {}
        for doc in remaining:
            if doc["type"] != "ticket":
                continue
            for key in (*doc.get("error_codes", []), *doc.get("config_keys", [])):
                code_map.setdefault(key, []).append(doc["id"])
        query = "\n".join((ticket.get("subject", ""), ticket.get("description", ""),
                            " ".join(ticket.get("error_codes") or []),
                            " ".join(ticket.get("config_keys") or [])))
        for name, use_char, use_exact in (
            ("bm25", False, False), ("bm25_char", True, False),
            ("bm25_exact", False, True), ("bm25_char_exact", True, True)):
            retriever = Retriever(remaining, code_map, use_char=use_char)
            hits = retriever.search(query, k=5, use_char=use_char, use_exact=use_exact)
            rank = next((i for i, h in enumerate(hits, 1) if h["id"] in pseudo_gold), None)
            results[name]["n"] += 1
            if rank is not None:
                results[name]["hits"] += 1
                results[name]["reciprocal_rank"] += 1 / rank
    summary = {}
    for name, row in results.items():
        n = row["n"]
        summary[name] = {"n": n, "hit_at_5": round(row["hits"] / n, 4) if n else 0.0,
                         "mrr": round(row["reciprocal_rank"] / n, 4) if n else 0.0}
    return {"dataset": "past_tickets_leave_one_out", "pseudo_gold_definition": "other tickets sharing an error code",
            "tickets_with_pseudo_gold": scored, "dense": "not run (optional backend disabled)", "channels": summary}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickets", default="data/tickets/past_tickets.json")
    parser.add_argument("--index", default="index")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    result = evaluate(args.tickets, args.index)
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
