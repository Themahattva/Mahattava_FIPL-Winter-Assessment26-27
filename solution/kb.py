"""Knowledge-base loading, sanitisation, and deterministic index artifacts."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

MODULES = {"FIN": "finance", "INV": "inventory", "SAL": "sales",
           "PRC": "procurement", "HR": "hr_payroll", "SYS": "other"}
MARKER = re.compile(r"assigned developer only\s*:", re.I)
MODULE_NAMES = {"finance", "inventory", "sales", "procurement", "hr_payroll", "other"}
CODE_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,8}-\d{2,4}\b")
KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b")
HOTFIX_RE = re.compile(r"\bHF-\d+(?:\.\d+)+-\d+\b", re.I)
WORKER_RE = re.compile(r"\b[a-z]+(?:-[a-z]+)+-(?:worker|handler|renderer|spooler|refresher|service)\b", re.I)
WORD_RE = re.compile(r"[a-z0-9]+")


def infer_module(ticket: dict) -> str:
    """Infer module from an error-code prefix, falling back to the portal hint."""
    for code in ticket.get("error_codes") or []:
        prefix = code.split("-", 1)[0].upper()
        if prefix in MODULES:
            return MODULES[prefix]
    portal = ticket.get("module")
    return portal if portal in MODULE_NAMES else "other"


def sanitise(ticket: dict) -> dict:
    solution = str(ticket.get("solution") or "")
    marker = MARKER.search(solution)
    restricted = ticket.get("resolved_by_role") == "developer" or marker is not None
    if restricted:
        public = solution[:marker.start()].strip() if marker else str(ticket.get("subject") or "")
        dev_solution = solution[marker.end():].strip() if marker else solution
        dev_text = " ".join(filter(None, [dev_solution,
            " ; ".join(ticket.get("resolution_steps") or []), ticket.get("root_cause") or ""]))
        public_steps = []
    else:
        public, dev_text = solution, ""
        public_steps = list(ticket.get("resolution_steps") or [])
    subject, description = ticket.get("subject") or "", ticket.get("description") or ""
    return {
        "id": ticket["ticket_id"], "type": "ticket", "restricted": restricted,
        "public_text": public, "public_steps": public_steps, "dev_text": dev_text,
        "error_codes": sorted(set(ticket.get("error_codes") or [])),
        "config_keys": sorted(set(ticket.get("config_keys") or [])),
        "role": ticket.get("resolved_by_role", ""),
        "module_inferred": infer_module(ticket),
        "ticket_text": (subject + " " + description).strip(),
        "subject": subject, "description": description,
    }


def _forbidden_from(dev_texts: list[str]) -> dict:
    identifiers: set[str] = set()
    phrases: set[str] = set()
    for text in dev_texts:
        identifiers.update(KEY_RE.findall(text))
        identifiers.update(HOTFIX_RE.findall(text))
        identifiers.update(WORKER_RE.findall(text))
        words = WORD_RE.findall(text.lower())
        phrases.update(" ".join(words[i:i + 4]) for i in range(max(0, len(words) - 3)))
    return {"identifiers": sorted(identifiers, key=str.casefold),
            "fourgrams": sorted(phrases)}


def _note_chunks(modules_dir: Path) -> list[dict]:
    chunks = []
    for path in sorted(modules_dir.glob("*.txt"), key=lambda p: p.name.lower()):
        module = path.stem.lower()
        mod_id = "MOD-" + module.upper()
        text = path.read_text(encoding="utf-8")
        # Preserve prose paragraphs and individual list bullets as independently citable chunks.
        groups: list[str] = []
        prose: list[str] = []
        def flush():
            if prose:
                groups.append(" ".join(x.strip() for x in prose).strip())
                prose.clear()
        for line in text.splitlines():
            line = line.strip()
            if not line:
                flush()
            elif re.match(r"^(?:[-*•]|\d+[.)])\s+", line):
                flush()
                groups.append(re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip())
            else:
                prose.append(line)
        flush()
        for index, body in enumerate((g for g in groups if g), 1):
            chunks.append({"id": mod_id, "chunk": index, "type": "module_note",
                "module_inferred": module, "hedged": bool(re.search(r"\bnot sure\b|ask functional|\bmaybe\b", body, re.I)),
                "public_text": body, "restricted": False})
    return chunks


def build_index(tickets_path: str | Path, output_dir: str | Path,
                modules_dir: str | Path | None = None,
                practice_path: str | Path | None = None) -> dict:
    tickets_path, output_dir = Path(tickets_path), Path(output_dir)
    repo = tickets_path.resolve().parents[2]
    modules_dir = Path(modules_dir) if modules_dir else repo / "data" / "modules"
    practice_path = Path(practice_path) if practice_path else repo / "data" / "tickets" / "practice_tickets.json"
    raw = json.loads(tickets_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("tickets input must be a JSON list")
    practice_ids = set()
    if practice_path.exists():
        practice = json.loads(practice_path.read_text(encoding="utf-8"))
        practice_ids = {item.get("input", {}).get("ticket_id") for item in practice
                        if isinstance(item, dict) and isinstance(item.get("input"), dict)}
    ids = [t.get("ticket_id") for t in raw]
    leaked = sorted(set(ids) & practice_ids)
    if leaked:
        raise ValueError("refusing to index practice ticket IDs: " + ", ".join(leaked))
    duplicates = sorted({x for x in ids if ids.count(x) > 1})
    docs = [sanitise(t) for t in raw]
    docs.sort(key=lambda d: d["id"])
    notes = _note_chunks(modules_dir)
    dev_docs = [{"id": d["id"], "dev_text": d["dev_text"]} for d in docs if d["restricted"]]
    # Public artifacts must not carry the developer field, even as an unused value.
    public_docs = [{k: v for k, v in d.items() if k != "dev_text"} for d in docs]
    all_public = public_docs + notes
    code_map: dict[str, set[str]] = {}
    for doc in docs:
        for key in [*doc["error_codes"], *doc["config_keys"]]:
            code_map.setdefault(key, set()).add(doc["id"])
    lex = {d["id"] + (f"#{d['chunk']}" if d["type"] == "module_note" else ""):
           WORD_RE.findall((d.get("subject", "") + " " + d.get("ticket_text", "") + " " +
                            d["public_text"] + " " + " ".join(d.get("public_steps", []))).lower())
           for d in all_public}
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "docs.jsonl", all_public)
    _write_jsonl(output_dir / "dev.jsonl", dev_docs)
    _write_json(output_dir / "lex.json", lex)
    _write_json(output_dir / "code_map.json", {k: sorted(v) for k, v in sorted(code_map.items())})
    forbidden = _forbidden_from([d["dev_text"] for d in dev_docs])
    _write_json(output_dir / "forbidden.json", forbidden)
    input_hashes = {str(tickets_path): _sha(tickets_path)}
    input_hashes.update({str(p): _sha(p) for p in sorted(modules_dir.glob("*.txt"))})
    manifest = {"version": 1, "inputs_sha256": input_hashes, "ticket_count": len(docs),
        "note_chunk_count": len(notes), "developer_document_count": len(dev_docs),
        "duplicate_ticket_ids": duplicates, "embedding_backend": "none"}
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
