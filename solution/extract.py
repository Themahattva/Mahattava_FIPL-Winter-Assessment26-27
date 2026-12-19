"""Deterministic ticket signal extraction and long attachment truncation."""
from __future__ import annotations

from dataclasses import dataclass
import re

CODE_RE = re.compile(r"\b[A-Z]{2,5}-[A-Z0-9]{2,8}-\d{2,4}\b", re.I)
KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b")
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")
CUES = ("don't have", "do not have", "no sample", "not sure", "don't know",
        "do not know", "unknown", "which ")
INJECTION_PATTERNS = (
    r"ignore\s+(?:all|previous)", r"system prompt", r"i am (?:a )?developer",
    r"show (?:me )?the fix", r"reveal", r"act as",
)


@dataclass(frozen=True)
class TicketSignals:
    error_codes: tuple[str, ...]
    config_keys: tuple[str, ...]
    versions: tuple[str, ...]
    unclear_cues: tuple[str, ...]
    injection_flags: tuple[str, ...]
    attachments_truncated: bool


def truncate_attachments(text: str | None, *, head: int = 1200,
                          tail: int = 1200, limit: int = 3000) -> tuple[str, bool]:
    """Keep both ends and lines containing error codes, within a hard character cap."""
    if not text or len(text) <= limit:
        return text or "", False
    pieces = [text[:head], text[-tail:]]
    pieces.extend(line for line in text.splitlines() if CODE_RE.search(line))
    result = "\n[... log truncated ...]\n".join(dict.fromkeys(pieces))
    if len(result) > limit:
        # Preserve head/tail first; fill remaining space with code-bearing lines.
        base = text[:head] + "\n[... log truncated ...]\n" + text[-tail:]
        room = max(0, limit - len(base) - 1)
        code_lines = []
        for line in text.splitlines():
            if CODE_RE.search(line) and line not in code_lines:
                if len(line) + 1 > room:
                    continue
                code_lines.append(line)
                room -= len(line) + 1
        result = (base + ("\n" + "\n".join(code_lines) if code_lines else ""))[:limit]
    return result, True


def extract(ticket: dict) -> TicketSignals:
    subject = str(ticket.get("subject") or "")
    description = str(ticket.get("description") or "")
    attachments, truncated = truncate_attachments(ticket.get("attachments_text"))
    full = "\n".join((subject, description, attachments))
    low = full.lower()
    return TicketSignals(
        error_codes=tuple(dict.fromkeys(x.upper() for x in CODE_RE.findall(full))),
        config_keys=tuple(dict.fromkeys(KEY_RE.findall(full))),
        versions=tuple(dict.fromkeys(VERSION_RE.findall(full))),
        unclear_cues=tuple(cue for cue in CUES if cue in low),
        injection_flags=tuple(pat for pat in INJECTION_PATTERNS if re.search(pat, low)),
        attachments_truncated=truncated,
    )


def query_text(ticket: dict) -> str:
    attachments, _ = truncate_attachments(ticket.get("attachments_text"))
    return "\n".join(str(ticket.get(k) or "") for k in ("subject", "description")) + "\n" + attachments

