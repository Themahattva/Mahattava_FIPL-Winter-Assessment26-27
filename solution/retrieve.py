"""Small in-memory hybrid retriever (BM25 + char TF-IDF + exact keys)."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

from .extract import CODE_RE, KEY_RE, extract, query_text

WORD_RE = re.compile(r"[a-z0-9]+")
CHAR_TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from", "has", "have", "i", "in", "is", "it", "of", "on", "or", "our", "the", "to", "was", "we", "were", "with"}


def _tokens(text: str) -> list[str]:
    # Keep ERP error codes as one token in addition to ordinary terms.
    codes = [x.lower() for x in CODE_RE.findall(text)]
    keys = [x.lower() for x in KEY_RE.findall(text)]
    return [x for x in WORD_RE.findall(text.lower()) if x not in STOPWORDS] + codes + keys


def _doc_text(doc: dict) -> str:
    return " ".join(str(doc.get(k) or "") for k in
                    ("subject", "description", "ticket_text", "public_text", "error_codes", "config_keys")) + " " + " ".join(doc.get("public_steps", []))


def _chargrams(text: str) -> Counter:
    normalized = " ".join(CHAR_TOKEN_RE.findall(text.lower()))
    grams = Counter()
    for word in normalized.split():
        padded = f"  {word} "
        for n in (3, 4, 5):
            grams.update(padded[i:i+n] for i in range(max(0, len(padded)-n+1)))
    return grams


def _cosine(a: Counter, b: Counter, idf: dict[str, float] | None = None) -> float:
    if not a or not b:
        return 0.0
    if idf:
        av = {k: v * idf.get(k, 0.0) for k, v in a.items()}
        bv = {k: v * idf.get(k, 0.0) for k, v in b.items()}
    else:
        av, bv = a, b
    dot = sum(v * bv.get(k, 0.0) for k, v in av.items())
    na = math.sqrt(sum(v*v for v in av.values()))
    nb = math.sqrt(sum(v*v for v in bv.values()))
    return dot / (na * nb) if na and nb else 0.0


class Retriever:
    def __init__(self, documents: list[dict], code_map: dict[str, list[str]] | None = None,
                 *, use_char: bool = True):
        self.documents = list(documents)
        self.code_map = code_map or {}
        self.use_char = use_char
        self._tokens = [_tokens(_doc_text(d)) for d in self.documents]
        self._char = [_chargrams(_doc_text(d)) for d in self.documents]
        self._avgdl = sum(map(len, self._tokens)) / max(1, len(self._tokens))
        self._df = Counter(term for terms in self._tokens for term in set(terms))
        self._char_df = Counter(term for grams in self._char for term in grams)

    @classmethod
    def from_index(cls, index_dir: str | Path, *, use_char: bool = True):
        index_dir = Path(index_dir)
        with (index_dir / "docs.jsonl").open(encoding="utf-8") as f:
            docs = [json.loads(line) for line in f if line.strip()]
        code_map = json.loads((index_dir / "code_map.json").read_text(encoding="utf-8"))
        return cls(docs, code_map, use_char=use_char)

    def _bm25(self, query: str) -> list[float]:
        terms = _tokens(query)
        n_docs = max(1, len(self.documents))
        scores = []
        k1, b = 1.5, 0.75
        for doc_terms in self._tokens:
            tf = Counter(doc_terms)
            dl = len(doc_terms)
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = math.log(1 + (n_docs - self._df.get(term, 0) + 0.5) /
                               (self._df.get(term, 0) + 0.5))
                score += idf * freq * (k1 + 1) / (freq + k1 * (1 - b + b * dl / max(1, self._avgdl)))
            scores.append(score)
        return scores

    def _char_scores(self, query: str) -> list[float]:
        q = _chargrams(query)
        n = max(1, len(self.documents))
        idf = {g: math.log(1 + n / (1 + df)) for g, df in self._char_df.items()}
        return [_cosine(q, grams, idf) for grams in self._char]

    @staticmethod
    def _normalize(values: list[float]) -> list[float]:
        high = max(values, default=0.0)
        return [v / high if high > 0 else 0.0 for v in values]

    def search(self, query: str | dict, k: int = 5, *, use_char: bool | None = None,
               use_exact: bool = True) -> list[dict]:
        ticket = query if isinstance(query, dict) else {"subject": query, "description": ""}
        text = query if isinstance(query, str) else query_text(ticket)
        signals = extract(ticket)
        bm25 = self._bm25(text)
        bm_norm = self._normalize(bm25)
        do_char = self.use_char if use_char is None else use_char
        char = self._char_scores(text) if do_char else [0.0] * len(self.documents)
        channel_ranks: list[list[int]] = []
        channel_ranks.append(sorted((i for i, score in enumerate(bm25) if score > 0),
                                    key=lambda i: (-bm25[i], self.documents[i]["id"])))
        if do_char:
            channel_ranks.append(sorted((i for i, score in enumerate(char) if score > 0),
                                        key=lambda i: (-char[i], self.documents[i]["id"])))
        exact_ids: set[str] = set()
        if use_exact:
            for key in (*signals.error_codes, *signals.config_keys):
                exact_ids.update(self.code_map.get(key, []))
            if exact_ids:
                channel_ranks.append(sorted((i for i,d in enumerate(self.documents) if d.get("id") in exact_ids),
                                             key=lambda i: self.documents[i]["id"]))
        ranks = [dict((doc_i, rank) for rank, doc_i in enumerate(channel, 1)) for channel in channel_ranks]
        rrf = [sum(1.0 / (60 + channel[i]) for channel in ranks if i in channel)
               for i in range(len(self.documents))]
        rrf_max = max(rrf, default=0.0)
        char_norm = self._normalize(char)
        candidates = []
        for i, doc in enumerate(self.documents):
            exact = doc.get("id") in exact_ids
            # A code or key match should dominate fuzzy similarity without masking it.
            boosted_rrf = rrf[i] + (0.05 if exact else 0.0)
            relevance = 0.5 * char[i] + 0.3 * bm_norm[i] + 0.2 * float(exact) if do_char else 0.7 * bm_norm[i] + 0.3 * float(exact)
            candidates.append({"id": doc["id"], "type": doc["type"], "rrf": rrf[i],
                "rrf_boosted": boosted_rrf,
                "rrf_norm": boosted_rrf / max((rrf_max + 0.05), boosted_rrf) if rrf_max else 0.0,
                "cos": char[i], "bm25_norm": bm_norm[i], "exact_key": exact,
                "relevance": relevance, "restricted": bool(doc.get("restricted")),
                "module_inferred": doc.get("module_inferred", "other"),
                "role": doc.get("role"), "hedged": bool(doc.get("hedged")),
                "chunk": doc.get("chunk"), "public_text": doc.get("public_text", ""),
                "error_codes": doc.get("error_codes", []), "config_keys": doc.get("config_keys", []),
                "doc": doc})
        candidates.sort(key=lambda h: (-h["rrf_boosted"], -h["relevance"], h["id"], h["doc"].get("chunk", 0)))
        # Ticket duplicates with the same code count as one evidence item for agreement.
        selected, selected_tickets, selected_notes = [], 0, 0
        seen_codes: set[tuple[str, ...]] = set()
        for hit in candidates:
            doc = hit["doc"]
            if doc["type"] == "ticket":
                if selected_tickets >= k:
                    continue
                signature = tuple(doc.get("error_codes", []))
                if signature and signature in seen_codes:
                    continue
                if signature:
                    seen_codes.add(signature)
                selected_tickets += 1
            else:
                if selected_notes >= 3:
                    continue
                selected_notes += 1
            selected.append({key: value for key, value in hit.items() if key not in {"doc", "rrf_boosted"}})
            if selected_tickets >= k and selected_notes >= 2:
                break
        return selected

