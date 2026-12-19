"""Turn untrusted model output into a grounded, access-safe Prediction record."""
from __future__ import annotations

import json
from pathlib import Path
import re
import time

from jsonschema import validate as validate_json

from .extract import extract, query_text
from .guards import ground_steps, policy_violates, remove_public_leaks
from .kb import MODULE_NAMES
from .schemas import Prediction

TAU_CITE = 0.20
TAU_TECH = 0.25
TAU_SIMILAR = 0.20
WORD_RE = re.compile(r"[A-Za-z0-9]+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _quote(public_text: str, query: str, max_chars: int = 500) -> str | None:
    """Select a verbatim evidence excerpt from a public source."""
    if not public_text:
        return None
    sentences = [s.strip() for s in SENTENCE_RE.split(public_text) if s.strip()]
    if not sentences:
        return None
    q = set(WORD_RE.findall(query.lower()))
    chosen = max(enumerate(sentences),
        key=lambda pair: (len(q & set(WORD_RE.findall(pair[1].lower()))), -pair[0]))[1]
    return chosen if len(chosen) <= max_chars else chosen[:max_chars].rsplit(" ", 1)[0]


class PostProcessor:
    def __init__(self, index_dir: str | Path = "index",
                 practice_path: str | Path = "data/tickets/practice_tickets.json",
                 prediction_schema_path: str | Path = "data/schema/prediction.schema.json"):
        self.index_dir = Path(index_dir)
        self.documents = _read_jsonl(self.index_dir / "docs.jsonl")
        self.docs_by_id: dict[str, list[dict]] = {}
        for doc in self.documents:
            self.docs_by_id.setdefault(doc["id"], []).append(doc)
        self.dev_by_id = {r["id"]: r.get("dev_text", "") for r in _read_jsonl(self.index_dir / "dev.jsonl")}
        self.forbidden = json.loads((self.index_dir / "forbidden.json").read_text(encoding="utf-8"))
        self.practice_ids = set()
        practice_path = Path(practice_path)
        if practice_path.exists():
            practice = json.loads(practice_path.read_text(encoding="utf-8"))
            self.practice_ids = {x.get("input", {}).get("ticket_id") for x in practice
                                 if isinstance(x, dict) and isinstance(x.get("input"), dict)}
        schema_path = Path(prediction_schema_path)
        self.schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else None
        self.known_ids = set(self.docs_by_id)
        self.valid_modules = MODULE_NAMES

    def _citations(self, llm: dict, hits: list[dict], no_answer: bool, query: str) -> list[dict]:
        if no_answer:
            return []
        retrieved = {h["id"] for h in hits}
        by_id = {}
        for hit in hits:
            by_id.setdefault(hit["id"], hit)
        selected = []
        for source_id in llm.get("used_source_ids", []):
            if (source_id in retrieved and source_id in self.known_ids and
                    source_id not in self.practice_ids and source_id not in selected):
                selected.append(source_id)
        for hit in hits:
            if hit.get("exact_key") and hit["type"] == "ticket" and hit["id"] not in selected:
                selected.append(hit["id"])
        rows = []
        for source_id in selected[:4]:
            hit = by_id[source_id]
            doc = next((d for d in self.docs_by_id[source_id]
                        if d.get("chunk") == hit.get("chunk")), self.docs_by_id[source_id][0])
            rows.append({
                "source_type": "module_note" if hit["type"] == "module_note" else "ticket",
                "id": source_id,
                "relevance": round(float(hit.get("relevance", 0)), 4),
                "quote": _quote(doc.get("public_text", ""), query),
            })
        return rows

    def _module(self, llm_module: str, hits: list[dict], portal_module) -> str:
        exact = next((h for h in hits if h.get("exact_key") and h["type"] == "ticket"
                      and h.get("module_inferred") in self.valid_modules - {"other"}), None)
        if exact:
            return exact["module_inferred"]
        if llm_module in self.valid_modules and llm_module != "other":
            return llm_module
        if portal_module in self.valid_modules:
            return portal_module
        return "other"

    @staticmethod
    def _technical(llm: dict, hits: list[dict], exact_ids: set[str]) -> tuple[bool, dict]:
        dev_exact = any(h["type"] == "ticket" and h.get("role") == "developer"
                        and h["id"] in exact_ids for h in hits)
        nondev_exact = any(h["type"] == "ticket" and h["id"] in exact_ids
                           and h.get("role") != "developer" for h in hits)
        dev_near = any(h["type"] == "ticket" and h.get("role") == "developer"
                       and h.get("relevance", 0) >= TAU_TECH for h in hits[:3])
        strong = any(h.get("relevance", 0) >= TAU_TECH for h in hits)
        tech = dev_exact or (bool(llm.get("requires_developer")) and (dev_near or not strong))
        if nondev_exact and not dev_exact:
            tech = False
        return tech, {"dev_exact": dev_exact, "dev_near": dev_near,
                      "nondev_exact": nondev_exact, "strong_evidence": strong}

    def process(self, ticket: dict, analysis: dict) -> dict:
        started = time.perf_counter()
        llm, hits = analysis["llm"], analysis.get("retrieval_hits", [])
        signals = extract(ticket)
        query = query_text(ticket)
        exact_hits = [h for h in hits if h.get("exact_key")]
        known_code_hits = [h for h in exact_hits if h["type"] == "ticket"
                           and set(signals.error_codes).intersection(h.get("error_codes", []))]
        exact_ids = {h["id"] for h in known_code_hits}
        known_code = bool(known_code_hits)
        solvable = bool(llm["solvable"] or known_code)
        strong_hit = any(h.get("relevance", 0) >= TAU_CITE for h in hits)
        if known_code and solvable:
            solvable_conf = 0.95
        elif solvable and strong_hit:
            solvable_conf = 0.85
        elif solvable:
            solvable_conf = 0.6
        elif not strong_hit:
            solvable_conf = 0.8
        else:
            solvable_conf = 0.5

        module = self._module(llm.get("module", "other"), hits, ticket.get("module"))
        tech, routing = self._technical(llm, hits, exact_ids)
        if not solvable:
            tech = False
        is_clear = bool(llm.get("is_clear", False))
        if len(WORD_RE.findall(query)) < 5:
            is_clear = False
        missing = list(dict.fromkeys(llm.get("missing_information", [])))
        suggested = (llm.get("suggested_rewrite") or "").strip()
        if not is_clear:
            if not missing:
                missing = ["exact error message", "module or screen", "steps to reproduce", "when the issue started"]
            if not suggested:
                suggested = ("Please include the exact error message, affected module or screen, "
                             "steps to reproduce it, and when it started.")
        else:
            missing, suggested = [], ""

        no_answer = bool(llm.get("no_answer_in_kb", False))
        citations = self._citations(llm, hits, no_answer, query)
        visibility = "manual" if not solvable else ("technical_restricted" if tech else "direct")
        guard_edits = 0
        ticket_text = query
        reason = llm.get("solvable_reason", "")
        reason, edits = remove_public_leaks(reason, self.forbidden, ticket_text, block_technical=True)
        guard_edits += edits
        missing_safe = []
        for item in missing:
            clean, edits = remove_public_leaks(item, self.forbidden, ticket_text, block_technical=True)
            guard_edits += edits
            if clean:
                missing_safe.append(clean)
        missing = missing_safe
        suggested, edits = remove_public_leaks(suggested, self.forbidden, ticket_text, block_technical=True)
        guard_edits += edits
        if not is_clear:
            if not missing:
                missing = ["exact error message", "steps to reproduce"]
            if not suggested:
                suggested = "Please provide the exact error message and steps to reproduce the issue."

        if visibility == "manual":
            solution = technical_solution = None
        elif visibility == "technical_restricted":
            # Restricted tickets expose only a neutral routing message in the public answer.
            solution = {
                "summary": "This appears to be a technical issue. It has been escalated to the technical team.",
                "steps": ["Please wait for the technical team to confirm the next safe step."],
                "audience": "client",
            }
            for key in ("summary",):
                solution[key], edits = remove_public_leaks(
                    solution[key], self.forbidden, ticket_text, block_technical=True)
                guard_edits += edits
            safe_public_steps = []
            for step in solution["steps"]:
                clean, edits = remove_public_leaks(step, self.forbidden, ticket_text, block_technical=True)
                guard_edits += edits
                if clean:
                    safe_public_steps.append(clean)
            solution["steps"] = safe_public_steps
            if not solution["summary"]:
                solution["summary"] = "This ticket has been escalated to the technical team."
            allowed = " ".join([ticket_text, *(h.get("public_text", "") for h in hits),
                                *(self.dev_by_id.get(h["id"], "") for h in hits if h["type"] == "ticket")])
            root = llm.get("dev_root_cause", "").strip()
            root_steps, edits = ground_steps([root] if root else [], allowed)
            guard_edits += edits
            fix_steps, edits = ground_steps(llm.get("dev_fix_steps", []), allowed)
            guard_edits += edits
            components, edits = ground_steps(llm.get("dev_components", []), allowed)
            guard_edits += edits
            if not fix_steps:
                fix_steps = ["Investigate with a developer; no verified fix is available in the retrieved knowledge base."]
            technical_solution = {
                "root_cause_hypothesis": root_steps[0] if root_steps else
                    (root if not _has_identifiers(root) else "No verified root-cause hypothesis is available."),
                "fix_steps": fix_steps, "affected_components": components,
            }
        else:
            if no_answer or (not citations and not exact_hits):
                summary = "No known solution is available in the knowledge base."
                steps = (["Please provide the missing details so support can investigate."] if not is_clear else
                         ["Ask support to investigate and provide the exact error and affected record."])
            elif not is_clear:
                summary = llm.get("public_summary", "") or "Please provide the missing details so support can investigate."
                exact_ticket = any(h.get("exact_key") and h["type"] == "ticket" for h in hits)
                steps = list(llm.get("public_steps", [])) if exact_ticket else []
                steps = [f"Please provide: {', '.join(missing)}."] + steps
            else:
                summary = llm.get("public_summary", "")
                steps = list(llm.get("public_steps", []))

            summary, edits = remove_public_leaks(summary, self.forbidden, ticket_text, block_technical=True)
            guard_edits += edits
            clean_steps = []
            for step in steps:
                clean, edits = remove_public_leaks(step, self.forbidden, ticket_text, block_technical=True)
                guard_edits += edits
                if clean:
                    clean_steps.append(clean)
            public_sources = " ".join([ticket_text, *(h.get("public_text", "") for h in hits)])
            clean_steps, edits = ground_steps(clean_steps, public_sources)
            guard_edits += edits
            constraints = [h.get("public_text", "") for h in hits]
            if any(policy_violates(text, constraints) for text in [summary, *clean_steps]):
                guard_edits += 1
                summary, clean_steps = "Please contact the support team for a safe next step.", []
            solution = {"summary": summary or "Please contact the support team for a safe next step.",
                        "steps": clean_steps, "audience": "client"}
            technical_solution = None

        if not is_clear:
            if not missing:
                missing = ["exact error message", "steps to reproduce"]
            if not suggested:
                suggested = "Please provide the exact error message and steps to reproduce the issue."

        cited_hits = [next((h for h in hits if h["id"] == c["id"]), {}) for c in citations]
        top_relevance = [float(h.get("relevance", 0)) for h in cited_hits[:2]]
        evidence = sum(top_relevance) / len(top_relevance) if top_relevance else 0.0
        cited_codes = {code for h in cited_hits for code in h.get("error_codes", [])}
        code_match = bool(set(signals.error_codes) & cited_codes)
        module_agreement = (sum(h.get("module_inferred") == module for h in cited_hits) / len(cited_hits)
                            if cited_hits else 0.0)
        confidence = max(0.0, min(1.0, 0.45 * evidence + 0.20 * float(code_match) +
            0.15 * module_agreement + 0.10 * (1.0 if is_clear else 0.6) +
            0.10 * (1.0 if guard_edits == 0 else 0.5)))
        if not citations or no_answer:
            confidence = min(confidence, 0.30)
        if not is_clear:
            confidence = min(confidence, 0.60)
        if any(h.get("hedged") for h in cited_hits):
            confidence = min(confidence, 0.65)

        similar_ids = []
        for hit in hits:
            if (hit["type"] == "ticket" and hit["id"] not in self.practice_ids and
                    hit.get("relevance", 0) >= TAU_SIMILAR and hit["id"] not in similar_ids):
                similar_ids.append(hit["id"])
            if len(similar_ids) == 3:
                break
        usage = analysis.get("telemetry", {})
        telemetry = {
            "latency_ms": float(analysis.get("worker_latency_ms", usage.get("latency_ms", 0))) +
                          (time.perf_counter() - started) * 1000,
            "input_tokens": int(usage.get("input_tokens", 0)),
            "output_tokens": int(usage.get("output_tokens", 0)),
            "cost_usd": float(usage.get("cost_usd", 0)),
            "model": str(usage.get("model", "none")),
        }
        prediction = Prediction(
            ticket_id=str(ticket.get("ticket_id", "UNPARSED")),
            solvable_by_ai={"value": solvable, "confidence": solvable_conf, "reason": reason[:400]},
            clarity={"is_clear": is_clear, "missing_information": missing,
                     "suggested_rewrite": suggested if not is_clear else None},
            classification={"module": module}, requires_technical_team=tech,
            visibility=visibility, solution=solution, technical_solution=technical_solution,
            citations=citations, similar_ticket_ids=similar_ids, confidence=confidence,
            telemetry=telemetry, debug={"retrieval_hits": hits, "guard_edits": guard_edits,
                "routing": routing, "confidence_breakdown": {
                    "evidence": evidence, "code_match": code_match,
                    "module_agreement": module_agreement, "clear_factor": 1.0 if is_clear else 0.6,
                    "guard_factor": 1.0 if guard_edits == 0 else 0.5}},
        ).model_dump()
        self.assert_invariants(prediction)
        return prediction

    def assert_invariants(self, pred: dict) -> None:
        if pred["visibility"] == "manual":
            assert pred["solution"] is None and pred["technical_solution"] is None
            assert pred["requires_technical_team"] is False
        if pred["requires_technical_team"]:
            assert pred["visibility"] == "technical_restricted" and pred["technical_solution"] is not None
        if pred["visibility"] == "direct":
            assert pred["technical_solution"] is None
        if not pred["clarity"]["is_clear"]:
            assert pred["clarity"]["suggested_rewrite"] and pred["clarity"]["missing_information"]
        for item in pred["citations"]:
            assert item["id"] in self.known_ids and item["id"] not in self.practice_ids
        assert all(i in self.known_ids and i not in self.practice_ids for i in pred.get("similar_ticket_ids", []))
        assert 0 <= pred["confidence"] <= 1
        assert 0 <= pred["solvable_by_ai"]["confidence"] <= 1
        telemetry = pred["telemetry"]
        assert isinstance(telemetry["latency_ms"], (int, float))
        assert isinstance(telemetry["input_tokens"], int) and isinstance(telemetry["output_tokens"], int)
        assert isinstance(telemetry["cost_usd"], (int, float)) and isinstance(telemetry["model"], str)
        if self.schema:
            validate_json(instance=pred, schema=self.schema)


def _has_identifiers(text: str) -> bool:
    from .guards import grounding_identifiers
    return bool(grounding_identifiers(text))


def postprocess(ticket: dict, analysis: dict, **kwargs) -> dict:
    return PostProcessor(**kwargs).process(ticket, analysis)
