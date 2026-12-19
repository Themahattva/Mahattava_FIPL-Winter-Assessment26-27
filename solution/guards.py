"""Pure-text privacy, grounding, and simple policy guards."""
from __future__ import annotations

import re

from .kb import HOTFIX_RE, KEY_RE, WORD_RE, WORKER_RE
from .extract import CODE_RE, VERSION_RE

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
PUBLIC_TECH_RE = re.compile(
    r"\b(?:hotfix|sql|database|db table|server|service|worker|daemon|terminal|shell command|"
    r"restart the service|kill the process|patch the code|run this command|command line)\b", re.I)
IDENTIFIER_PATTERNS = (CODE_RE, KEY_RE, HOTFIX_RE, WORKER_RE, VERSION_RE,
    re.compile(r"\b[A-Z]{2,}(?:[-_][A-Z0-9]{2,})+\b"),
    re.compile(r"\b[\w.-]+(?:/[\w.-]+)+\b"))


def _norm_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _fourgrams(text: str) -> set[str]:
    words = _norm_words(text)
    return {" ".join(words[i:i + 4]) for i in range(max(0, len(words) - 3))}


def remove_public_leaks(text: str, forbidden: dict, ticket_text: str = "",
                        *, block_technical: bool = False) -> tuple[str, int]:
    """Drop any sentence matching developer-only identifiers/phrases or technical detail."""
    if not text:
        return text, 0
    identifiers = {x.casefold() for x in forbidden.get("identifiers", [])}
    identifiers -= {x.casefold() for x in IDENTIFIER_PATTERNS[0].findall(ticket_text)}
    identifiers -= {x.casefold() for x in IDENTIFIER_PATTERNS[1].findall(ticket_text)}
    identifiers -= {x.casefold() for x in IDENTIFIER_PATTERNS[2].findall(ticket_text)}
    identifiers -= {x.casefold() for x in IDENTIFIER_PATTERNS[3].findall(ticket_text)}
    ticket_grams = _fourgrams(ticket_text)
    blocked_grams = set(forbidden.get("fourgrams", [])) - ticket_grams
    kept, edits = [], 0
    for sentence in SENTENCE_RE.split(text):
        s = sentence.strip()
        if not s:
            continue
        s_norm = " ".join(_norm_words(s))
        has_identifier = any(term in s.casefold() for term in identifiers)
        has_phrase = any(gram in s_norm for gram in blocked_grams)
        has_technical = block_technical and bool(PUBLIC_TECH_RE.search(s))
        if has_identifier or has_phrase or has_technical:
            edits += 1
        else:
            kept.append(s)
    return " ".join(kept), edits


def grounding_identifiers(text: str) -> set[str]:
    found = set()
    for pattern in IDENTIFIER_PATTERNS:
        found.update(x.casefold() for x in pattern.findall(text or ""))
    return found


def ground_steps(steps: list[str], allowed_text: str) -> tuple[list[str], int]:
    allowed = allowed_text.casefold()
    accepted, edits = [], 0
    for step in steps:
        identifiers = grounding_identifiers(step)
        if identifiers - grounding_identifiers(allowed):
            edits += 1
            continue
        accepted.append(step)
    return accepted, edits


def policy_violates(text: str, constraints: list[str]) -> bool:
    """Conservative check for a positively recommended action prohibited by a note."""
    for sentence in SENTENCE_RE.split(text or ""):
        low = sentence.lower()
        if re.search(r"\b(?:never|must not|do not|don't|should not|avoid)\b", low):
            continue
        for constraint in constraints:
            match = re.search(r"\b(?:never|must not|do not|don't)\s+(.+)", constraint, re.I)
            if not match:
                continue
            action = set(_norm_words(match.group(1))) - {"just", "to", "get", "past", "a", "the", "it", "message"}
            overlap = action & set(_norm_words(sentence))
            if len(action) >= 2 and len(overlap) >= min(2, len(action)):
                return True
    return False

