"""Tiered retrieval waterfall: exact keys -> meta BM25 -> gated widening.

All ranking is lexical/structural (SQLite FTS5 in C + exact-key indexes).
Reciprocal Rank Fusion merges sources without score-scale normalization.
"""
from __future__ import annotations

import bisect
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from keyrag.db import KeyRAGDB, compact_key, estimate_tokens, trigrams
from keyrag.formulae import latex_to_plain
from keyrag.static_vectors import StaticVectorIndex

try:  # optional C++ kernels; pure-Python fallbacks below are the reference
    from keyrag import _native as _native_module
except Exception:  # pragma: no cover
    _native_module = None  # type: ignore[assignment]

try:  # optional acceleration only; waterfall works without it
    from rapidfuzz import fuzz as _rapidfuzz_fuzz
    from rapidfuzz import process as _rapidfuzz_process
except Exception:  # pragma: no cover - dependency-present path not in core tests
    _rapidfuzz_fuzz = None
    _rapidfuzz_process = None

_STOPWORDS = frozenset(
    "a an and are as at be by for from how in into is it of on or that the to what when where which why with".split()
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SAFE_PREFIX_TOKEN_RE = re.compile(r"^[^\W_]{2,}$", re.UNICODE)

_ID_PATTERNS = [
    re.compile(r"\b10\.\d{4,9}/[^\s<>\"']+", re.I),
    re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I),
    re.compile(r"\bCWE-\d+\b", re.I),
    re.compile(r"\bCAPEC-\d+\b", re.I),
    re.compile(r"\bT\d{4}(?:\.\d{3})?\b|\bTA\d{4}\b", re.I),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\("),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*_[A-Za-z0-9_]+\b"),
    re.compile(r"\b[A-Z]{2,}[0-9]{0,3}\b"),
    re.compile(r"\bchapter\s+\d+\b", re.I),
    re.compile(r"\bsection\s+\d+(?:\.\d+)*\b", re.I),
]


@dataclass
class SearchHit:
    node_pk: int
    node_id: str
    doc_pk: int
    doc_id: str
    doc_title: str
    source_type: str
    title: str
    title_path: str
    summary: str
    keys: str
    full_text: str
    level: int
    parent_id: int | None
    prev_id: int | None
    next_id: int | None
    page_start: int | None
    page_end: int | None
    token_est: int
    content_hash: str
    score: float = 0.0
    sources: tuple[str, ...] = ()


@dataclass
class ContextPacket:
    node_id: str
    doc_id: str
    doc_title: str
    source_type: str
    title_path: str
    page_start: int | None
    page_end: int | None
    snippet: str
    summary: str = ""
    parent_summary: str = ""
    parent_title: str = ""
    tokens: int = 0

    @property
    def token_est(self) -> int:
        if self.tokens:
            return self.tokens
        return estimate_tokens(self.snippet) + estimate_tokens(self.parent_summary)


@dataclass
class QueryResult:
    query: str
    hits: list[SearchHit] = field(default_factory=list)
    packets: list[ContextPacket] = field(default_factory=list)
    tier_reached: str = "empty"
    confidence: float = 0.0
    confidence_label: str = "none"  # high|medium|low|none
    coverage: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)
    candidate_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class QueryConfig:
    result_k: int = 5
    token_budget: int = 2500
    max_parent_hits: int = 2
    candidate_limit: int = 100
    high_coverage: float = 0.75
    high_margin_ratio: float = 0.15
    static_index: StaticVectorIndex | None = None
    static_weight: float = 1.0
    arctic_index: Any = None
    arctic_weight: float = 0.5
    semantic_index: Any = None
    semantic_weight: float = 2.5
    semantic_gate_coverage: float = 0.5
    semantic_gate_exact_ambiguous: int = 10
    field_weight: float = 0.8
    rerank: bool = True
    rerank_pool: int = 50
    rerank_heading_weight: float = 0.4
    rerank_body_weight: float = 0.2
    rerank_proximity_weight: float = 0.1
    rerank_phrase_weight: float = 0.0
    rerank_fuzzy_weight: float = 0.3
    token_counter: Any = None


def _query_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(query.lower()):
        # Single digits are meaningful in headings ("Part 1", "Chapter 3").
        if (len(token) < 2 and not token.isdigit()) or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _content_tokens(query: str) -> list[str]:
    tokens = [t for t in _query_tokens(query) if t not in _STOPWORDS]
    return tokens or _query_tokens(query)


def extract_query_ids(query: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        display = value.strip().rstrip(".,;:)")
        key = display.casefold()
        if len(display) >= 2 and key not in seen:
            seen.add(key)
            found.append(display)

    for pattern in _ID_PATTERNS:
        for match in pattern.finditer(query):
            add(match.group(0))
    stripped = query.strip()
    if stripped and " " not in stripped and len(stripped) <= 80:
        add(stripped)
    return found


def _quoted_match(terms: list[str], operator: str = "AND") -> str:
    parts = ['"' + term.replace('"', '""') + '"' for term in terms]
    return f" {operator} ".join(parts)


_SYMBOL_WORDS = {
    "∫": "integral",
    "∑": "sum",
    "∏": "product",
    "√": "sqrt",
    "π": "pi",
    "θ": "theta",
    "λ": "lambda",
    "μ": "mu",
    "∞": "infinity",
    "≤": "less equal",
    "≥": "greater equal",
    "±": "plus minus",
    "×": "times",
    "÷": "div",
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "ε": "epsilon",
    "σ": "sigma",
    "φ": "phi",
    "ω": "omega",
    "∂": "partial",
    "∇": "nabla",
    "→": "arrow",
}
_MATH_COMMAND_RE = re.compile(r"\\([a-zA-Z]+)")


def _has_math_tokens(query: str) -> bool:
    return any(ch in _SYMBOL_WORDS for ch in query) or bool(_MATH_COMMAND_RE.search(query))


def _formula_search_tokens(query: str, terms: list[str]) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def add(token: str) -> None:
        token = token.strip().casefold()
        if token and token not in seen:
            seen.add(token)
            tokens.append(token)

    for term in terms:
        add(term)
    for command in _MATH_COMMAND_RE.findall(query):
        for token in latex_to_plain("\\" + command).split():
            add(token)
    for ch in query:
        if ch in _SYMBOL_WORDS:
            for token in _SYMBOL_WORDS[ch].split():
                add(token)
    return tokens[:24]


def _fit_tokens(text: str, max_tokens: int, counter: Any) -> str:
    """Trim text to at most max_tokens under counter (exact or estimated)."""
    if max_tokens <= 0 or not text:
        return ""
    if counter(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    if lo <= 0:
        return ""
    trimmed = text[:lo]
    if lo < len(text):
        cut = trimmed.rfind(" ")
        if cut > 0:
            trimmed = trimmed[:cut]
    return trimmed


def _snippet_around_terms(text: str, terms: list[str], max_chars: int = 900) -> str:
    if len(text) <= max_chars:
        return text
    lowered = text.lower()
    best_index: int | None = None
    best_term = ""
    for term in terms:
        idx = lowered.find(term.lower())
        if idx >= 0 and (best_index is None or idx < best_index):
            best_index, best_term = idx, term
    if best_index is None:
        return text[:max_chars].rsplit(" ", 1)[0] + "…"
    start = max(0, best_index - 250)
    if start > 0:
        space = text.find(" ", start)
        if 0 <= space < best_index:
            start = space + 1
    end = min(len(text), start + max_chars)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet.rsplit(" ", 1)[0] + "…"
    return snippet


class QueryEngine:
    def __init__(self, db: KeyRAGDB, config: QueryConfig | None = None) -> None:
        self.db = db
        self.config = config or QueryConfig()
        self._searchable_count: int | None = None
        self._gram_df_cache: dict[str, int] = {}
        self._term_present_cache: dict[str, bool] = {}
        self._spell_cache: dict[str, str] = {}

    def refresh_stats(self) -> None:
        self._searchable_count = None
        self._gram_df_cache.clear()
        self._term_present_cache.clear()
        self._spell_cache.clear()

    # -- low-level ranked sources ------------------------------------------
    def _tier1_candidates(self, ids: list[str], limit: int) -> list[tuple[int, float]]:
        if not ids:
            return []
        raw_variants = {value.casefold() for value in ids}
        compact_variants = {compact_key(value) for value in ids}
        compact_variants.discard("")
        scores: dict[int, float] = {}
        conn = self.db.conn
        for variant_set, column in (
            (raw_variants, "key_raw_lower"),
            (compact_variants, "key_alnum_compact"),
        ):
            if not variant_set:
                continue
            placeholders = ",".join("?" for _ in variant_set)
            rows = conn.execute(
                f"SELECT node_pk, MAX(weight) AS w FROM node_keys"
                f" WHERE {column} IN ({placeholders}) GROUP BY node_pk",
                tuple(variant_set),
            ).fetchall()
            for row in rows:
                pk = int(row[0])
                scores[pk] = max(scores.get(pk, 0.0), float(row[1]))
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(pk, score) for pk, score in ranked[:limit]]

    def _fts_ranked(
        self,
        table: str,
        terms: list[str],
        *,
        operator: str = "AND",
        prefix: bool = False,
        limit: int = 100,
    ) -> list[tuple[int, float]]:
        if not terms:
            return []
        if prefix:
            safe_terms = [t for t in terms if _SAFE_PREFIX_TOKEN_RE.match(t)]
            if not safe_terms:
                return []
            match_expr = " OR ".join(f"{term}*" for term in safe_terms)
            order_expr = (
                "bm25(meta_fts, 6.0, 3.0, 1.0)" if table == "meta_fts" else f"bm25({table})"
            )
        else:
            match_expr = _quoted_match(terms, operator)
            order_expr = (
                "bm25(meta_fts, 6.0, 3.0, 1.0)" if table == "meta_fts" else f"bm25({table})"
            )
        try:
            rows = self.db.conn.execute(
                f"SELECT rowid AS node_pk, {order_expr} AS score FROM {table}"
                f" WHERE {table} MATCH ? ORDER BY score ASC, rowid ASC LIMIT ?",
                (match_expr, int(limit)),
            ).fetchall()
        except sqlite3.Error:
            return []
        return [(int(row[0]), float(row[1])) for row in rows]

    def _term_in_index(self, term: str) -> bool:
        cached = self._term_present_cache.get(term)
        if cached is not None:
            return cached
        try:
            present = (
                self.db.conn.execute(
                    "SELECT 1 FROM meta_fts WHERE meta_fts MATCH ? LIMIT 1",
                    (_quoted_match([term]),),
                ).fetchone()
                is not None
            )
        except sqlite3.Error:
            present = False
        self._term_present_cache[term] = present
        return present

    def _spell_corrections(self, terms: list[str], max_corrections: int = 4) -> list[str]:
        """Corpus-derived corrections for out-of-vocabulary query terms.

        Deletion prefixes of an OOV term are matched against the meta FTS
        vocabulary; the most frequent vocabulary term within two characters
        wins. Only terms absent from the index are corrected.
        """
        corrections: list[str] = []
        for term in terms:
            if len(term) < 5 or self._term_in_index(term):
                continue
            cached = self._spell_cache.get(term)
            if cached is not None:
                if cached:
                    corrections.append(cached)
                continue
            best: tuple[int, int, str] | None = None
            stems = {term[:length] for length in range(4, len(term))}
            stems.update(
                term[:index] + term[index + 1 :] for index in range(len(term))
            )
            for stem in sorted(stems, key=len, reverse=True):
                if len(stem) < 4:
                    continue
                try:
                    rows = self.db.conn.execute(
                        "SELECT term, doc FROM meta_vocab WHERE term >= ?"
                        " AND term < ? ORDER BY doc DESC LIMIT 8",
                        (stem, stem + "\uffff"),
                    ).fetchall()
                except sqlite3.Error:
                    rows = []
                for row in rows:
                    candidate = str(row["term"])
                    distance = abs(len(candidate) - len(term))
                    if distance > 2:
                        continue
                    key = (-distance, int(row["doc"]), candidate)
                    if best is None or key > best:
                        best = key
            correction = best[2] if best is not None else ""
            self._spell_cache[term] = correction
            if correction:
                corrections.append(correction)
        return corrections[:max_corrections]

    def _trigram_candidates(self, terms: list[str], ids: list[str], limit: int = 50) -> list[int]:
        grams: set[str] = set()
        for value in list(terms) + list(ids):
            grams.update(trigrams(value))
            if len(grams) >= 40:
                break
        if not grams:
            return []
        # Skip ultra-common grams: counting matches for them dominates cost
        # and they carry little discriminative value. If filtering leaves
        # too few grams to recover a typo, fall back to the rarest grams
        # (cheapest to count, most discriminative).
        max_df = max(200, int(0.05 * max(self._searchable_total(), 1)))
        scored_grams: list[tuple[str, int]] = []
        for gram in sorted(grams)[:40]:
            df = self._gram_df_cache.get(gram)
            if df is None:
                df = int(
                    self.db.conn.execute(
                        "SELECT COUNT(*) FROM key_trigrams WHERE trigram = ?", (gram,)
                    ).fetchone()[0]
                )
                self._gram_df_cache[gram] = df
            scored_grams.append((gram, df))
        scored_grams.sort(key=lambda item: (item[1], item[0]))
        gram_list = [gram for gram, df in scored_grams if df <= max_df]
        if len(gram_list) < 3:
            gram_list = [gram for gram, _ in scored_grams[:10]]
        if not gram_list:
            return []
        placeholders = ",".join("?" for _ in gram_list)
        rows = self.db.conn.execute(
            "SELECT node_pk, COUNT(*) AS shared FROM key_trigrams"
            f" WHERE trigram IN ({placeholders}) GROUP BY node_pk"
            " ORDER BY shared DESC, node_pk ASC LIMIT ?",
            (*gram_list, int(limit)),
        ).fetchall()
        # Require meaningful overlap so unrelated queries don't surface
        # incidental trigram collisions as hits.
        threshold = max(1, math.ceil(0.35 * len(gram_list)))
        return [int(row[0]) for row in rows if int(row[1]) >= threshold]

    def _formula_ranked(self, query: str, terms: list[str], limit: int = 100) -> list[int]:
        tokens = _formula_search_tokens(query, terms)
        if not tokens:
            return []
        try:
            rows = self.db.conn.execute(
                "SELECT f.node_pk, bm25(formula_fts, 2.0, 1.0) AS score"
                " FROM formula_fts JOIN formulae f ON f.formula_pk = formula_fts.rowid"
                " WHERE formula_fts MATCH ? ORDER BY score ASC, f.node_pk ASC LIMIT ?",
                (_quoted_match(tokens, "OR"), int(limit)),
            ).fetchall()
        except sqlite3.Error:
            return []
        return [int(row[0]) for row in rows]

    # -- coverage gate -------------------------------------------------------
    def _searchable_total(self) -> int:
        if self._searchable_count is None:
            self._searchable_count = int(
                self.db.conn.execute(
                    "SELECT COUNT(*) FROM nodes WHERE searchable = 1"
                ).fetchone()[0]
            )
        return self._searchable_count

    def _coverage(self, node_pk: int, terms: list[str]) -> float:
        """Fraction of query terms present in the candidate's meta fields.

        Deliberately unweighted: per-term DF counting over common terms
        costs more than the rest of Tier 2 combined at scale. Rarity is
        already reflected in the BM25 margin; this gate only asks whether
        the top candidate actually contains the query's terms.
        """
        terms = [t for t in terms if t][:12]
        if not terms:
            return 0.0
        hits = 0
        for term in terms:
            try:
                exists = self.db.conn.execute(
                    "SELECT 1 FROM meta_fts WHERE rowid = ? AND meta_fts MATCH ? LIMIT 1",
                    (node_pk, _quoted_match([term])),
                ).fetchone()
            except sqlite3.Error:
                exists = None
            if exists is not None:
                hits += 1
        return hits / len(terms)

    @staticmethod
    def _margin_ratio(scores: list[float]) -> float:
        if len(scores) < 2:
            return float("inf")
        best = scores[0]
        return (scores[1] - best) / max(abs(best), 1e-9)

    # -- row fetching ---------------------------------------------------------
    def _fetch_nodes(self, pks: list[int]) -> dict[int, sqlite3.Row]:
        if not pks:
            return {}
        placeholders = ",".join("?" for _ in pks)
        rows = self.db.conn.execute(
            "SELECT n.*, d.doc_id AS doc_id, d.source_type AS source_type,"
            " d.title AS doc_title FROM nodes n"
            " JOIN documents d ON d.doc_pk = n.doc_pk"
            f" WHERE n.id IN ({placeholders})",
            tuple(pks),
        ).fetchall()
        return {int(row["id"]): row for row in rows}

    @staticmethod
    def _row_to_hit(row: sqlite3.Row, score: float, sources: tuple[str, ...]) -> SearchHit:
        return SearchHit(
            node_pk=int(row["id"]),
            node_id=str(row["node_id"]),
            doc_pk=int(row["doc_pk"]),
            doc_id=str(row["doc_id"]),
            doc_title=str(row["doc_title"]),
            source_type=str(row["source_type"]),
            title=str(row["title"]),
            title_path=str(row["title_path"]),
            summary=str(row["summary"]),
            keys=str(row["keys"]),
            full_text=str(row["full_text"]),
            level=int(row["level"]),
            parent_id=int(row["parent_id"]) if row["parent_id"] is not None else None,
            prev_id=int(row["prev_id"]) if row["prev_id"] is not None else None,
            next_id=int(row["next_id"]) if row["next_id"] is not None else None,
            page_start=int(row["page_start"]) if row["page_start"] is not None else None,
            page_end=int(row["page_end"]) if row["page_end"] is not None else None,
            token_est=int(row["token_est"]),
            content_hash=str(row["content_hash"]),
            score=float(score),
            sources=sources,
        )

    # -- main search -----------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        token_budget: int | None = None,
        assemble: bool = True,
    ) -> QueryResult:
        started = time.perf_counter()
        cfg = self.config
        result_k = int(top_k or cfg.result_k)
        terms = _content_tokens(query)
        ids = extract_query_ids(query)
        result = QueryResult(query=query)
        timings: dict[str, float] = {}

        def mark(name: str, t0: float) -> float:
            elapsed = (time.perf_counter() - t0) * 1000.0
            timings[name] = elapsed
            return time.perf_counter()

        tier_now = time.perf_counter()
        exact_ranked = self._tier1_candidates(ids, limit=cfg.candidate_limit)
        tier_now = mark("tier1_exact_ms", tier_now)
        result.candidate_counts["exact"] = len(exact_ranked)

        tier1_pks = [pk for pk, _ in exact_ranked]
        coverage = 0.0
        confidence_label = "none"
        tier_reached = "exact" if tier1_pks else "empty"
        if len(tier1_pks) == 1 and ids and terms:
            coverage = self._coverage(tier1_pks[0], terms)

        sources: dict[str, list[int]] = {}
        if tier1_pks:
            sources["exact"] = tier1_pks

        meta_and: list[tuple[int, float]] = []
        meta_scores: list[float] = []
        if terms:
            meta_and = self._fts_ranked(
                "meta_fts", terms, operator="AND", limit=cfg.candidate_limit
            )
            meta_scores = [score for _, score in meta_and]
            if meta_and:
                sources["meta_and"] = [pk for pk, _ in meta_and]
                tier_reached = "meta"
        result.candidate_counts["meta_and"] = len(meta_and)

        formula_pks: list[int] = []
        if _has_math_tokens(query):
            formula_pks = self._formula_ranked(query, terms, limit=cfg.candidate_limit)
            if formula_pks:
                sources["formula"] = formula_pks
        result.candidate_counts["formula"] = len(formula_pks)

        if meta_and:
            coverage = self._coverage(meta_and[0][0], terms)
            margin = self._margin_ratio(meta_scores)
            if coverage >= cfg.high_coverage and (
                margin >= cfg.high_margin_ratio or coverage >= 0.99
            ):
                confidence_label = "high"
        else:
            margin = self._margin_ratio(meta_scores) if meta_scores else 0.0

        need_widen = confidence_label != "high"
        if need_widen:
            t_widen = time.perf_counter()
            expanded_terms = terms + self._spell_corrections(terms)
            if terms:
                meta_or = self._fts_ranked(
                    "meta_fts", expanded_terms, operator="OR", limit=cfg.candidate_limit
                )
                if meta_or:
                    sources["meta_or"] = [pk for pk, _ in meta_or]
                result.candidate_counts["meta_or"] = len(meta_or)

                body_and = self._fts_ranked(
                    "body_fts", terms, operator="AND", limit=cfg.candidate_limit
                )
                if not body_and:
                    body_and = self._fts_ranked(
                        "body_fts", expanded_terms, operator="OR", limit=cfg.candidate_limit
                    )
                if body_and:
                    sources["body"] = [pk for pk, _ in body_and]
                result.candidate_counts["body"] = len(body_and)

                # Fielded BM25 over title/keys/summary/body in one index:
                # length normalization across fields beats fusing separate
                # meta/body rankings, especially for paraphrase queries.
                field_or = self._fts_ranked(
                    "field_fts", expanded_terms, operator="OR", limit=cfg.candidate_limit
                )
                if field_or:
                    sources["field"] = [pk for pk, _ in field_or]
                result.candidate_counts["field"] = len(field_or)

                # Prefix expansion mainly helps when exact tokens matched
                # nothing (typos); skip its cost when AND/OR/body already hit.
                prefix_ranked: list[tuple[int, float]] = []
                if not meta_and and not body_and:
                    prefix_terms = [t for t in expanded_terms if len(t) >= 4][:8]
                    prefix_ranked = self._fts_ranked(
                        "meta_fts", prefix_terms, prefix=True, limit=cfg.candidate_limit
                    )
                if prefix_ranked:
                    sources["prefix"] = [pk for pk, _ in prefix_ranked]
                result.candidate_counts["prefix"] = len(prefix_ranked)

            tri_pks = self._trigram_candidates(terms, ids)
            if tri_pks:
                sources["trigram"] = tri_pks
            result.candidate_counts["trigram"] = len(tri_pks)

            if not formula_pks:
                widened_formula = self._formula_ranked(
                    query, terms, limit=cfg.candidate_limit
                )
                if widened_formula:
                    sources["formula"] = widened_formula
                result.candidate_counts["formula"] = len(widened_formula)

            if cfg.static_index is not None:
                pool: list[int] = []
                pooled: set[int] = set()
                for ranked in sources.values():
                    for pk in ranked:
                        if pk not in pooled:
                            pooled.add(pk)
                            pool.append(pk)
                query_vector = cfg.static_index.embedder.encode_one(query)
                if pool:
                    static_scores = cfg.static_index.scores(query_vector, pool)
                    ranked_static = [
                        pk
                        for pk, _ in sorted(
                            static_scores.items(), key=lambda item: (-item[1], item[0])
                        )
                    ]
                else:
                    ranked_static = cfg.static_index.top_all(
                        query_vector, limit=cfg.candidate_limit
                    )
                if ranked_static:
                    sources["static"] = ranked_static
                result.candidate_counts["static"] = len(ranked_static)

            if cfg.arctic_index is not None and len(terms) >= 3:
                arctic_pool: list[int] = []
                arctic_seen: set[int] = set()
                for ranked in sources.values():
                    for pk in ranked:
                        if pk not in arctic_seen:
                            arctic_seen.add(pk)
                            arctic_pool.append(pk)
                arctic_qvec = cfg.arctic_index.embedder.encode_one(query)
                if arctic_pool:
                    arctic_scores = cfg.arctic_index.scores(arctic_qvec, arctic_pool)
                    ranked_arctic = [
                        pk
                        for pk, _ in sorted(
                            arctic_scores.items(), key=lambda item: (-item[1], item[0])
                        )
                    ]
                else:
                    ranked_arctic = cfg.arctic_index.top_all(
                        arctic_qvec, limit=cfg.candidate_limit
                    )
                if ranked_arctic:
                    sources["arctic"] = ranked_arctic
                result.candidate_counts["arctic"] = len(ranked_arctic)
            if sources:
                tier_reached = "widened"
            timings["tier3_widen_ms"] = (time.perf_counter() - t_widen) * 1000.0

        # Gated semantic fallback (optional): only consulted when lexical
        # confidence is not high or coverage is weak. Never global fusion.
        ambiguous_exact = (
            cfg.semantic_gate_exact_ambiguous > 0
            and result.candidate_counts.get("exact", 0)
            >= cfg.semantic_gate_exact_ambiguous
        )
        if cfg.semantic_index is not None and (
            need_widen or coverage < cfg.semantic_gate_coverage or ambiguous_exact
        ):
            t_sem = time.perf_counter()
            pool: list[int] = []
            pooled: set[int] = set()
            for ranked in sources.values():
                for pk in ranked:
                    if pk not in pooled:
                        pooled.add(pk)
                        pool.append(pk)
            encode_queries = getattr(cfg.semantic_index.embedder, "encode_queries", None)
            if callable(encode_queries):
                query_vector = encode_queries([query])[0]
            else:
                query_vector = cfg.semantic_index.embedder.encode_one(query)
            if pool:
                semantic_scores = cfg.semantic_index.scores(query_vector, pool)
                ranked_semantic = [
                    pk
                    for pk, _ in sorted(
                        semantic_scores.items(), key=lambda item: (-item[1], item[0])
                    )
                ]
            else:
                ranked_semantic = cfg.semantic_index.top_all(
                    query_vector, limit=cfg.candidate_limit
                )
            if ranked_semantic:
                sources["semantic"] = ranked_semantic
            result.candidate_counts["semantic"] = len(ranked_semantic)
            timings["semantic_ms"] = (time.perf_counter() - t_sem) * 1000.0

        # Reciprocal Rank Fusion over ranked sources.
        t_fuse = time.perf_counter()
        weights = {
            "exact": 2.0,
            "meta_and": 1.0,
            "meta_or": 0.7,
            "body": 0.9,
            "field": cfg.field_weight,
            "prefix": 0.5,
            "trigram": 0.6,
            "fuzzy": 0.5,
            "formula": 1.2,
            "static": cfg.static_weight,
            "arctic": cfg.arctic_weight,
            "semantic": cfg.semantic_weight,
        }
        fused: dict[int, float] = {}
        source_sets: dict[int, set[str]] = {}
        union_pks: list[int] = []
        seen_union: set[int] = set()
        for name, ranked in sources.items():
            for rank, pk in enumerate(ranked, start=1):
                fused[pk] = fused.get(pk, 0.0) + weights.get(name, 1.0) * (1.0 / (60 + rank))
                source_sets.setdefault(pk, set()).add(name)
                if pk not in seen_union:
                    seen_union.add(pk)
                    union_pks.append(pk)

        rows_by_pk = self._fetch_nodes(union_pks)

        # Exact contiguous phrase source: candidates whose body contains the
        # query phrase verbatim (token-normalized) rank first. Runs when
        # widening, when the user quoted the phrase, or when the top meta
        # hits are ambiguous (small margin) so a verbatim match can break
        # the tie. Token definition matches the golden builder: letter-led
        # tokens of length >= 2 (single letters like "w.r." are skipped).
        phrase_tokens = [
            t for t in _query_tokens(query) if len(t) >= 2 and t[0].isalpha()
        ]
        ambiguous_meta = bool(meta_and) and margin < cfg.high_margin_ratio * 3
        if len(phrase_tokens) >= 3 and (need_widen or '"' in query or ambiguous_meta):
            phrase = " ".join(phrase_tokens)
            phrase_scored: list[tuple[int, int]] = []
            native_ok = False
            if _native_module is not None:
                try:
                    phrase_pks = list(rows_by_pk.keys())
                    phrase_counts = _native_module.count_phrase(
                        [str(rows_by_pk[pk]["full_text"]) for pk in phrase_pks],
                        phrase_tokens,
                    )
                    phrase_scored = [
                        (pk, int(count))
                        for pk, count in zip(phrase_pks, phrase_counts)
                        if count
                    ]
                    native_ok = True
                except Exception:
                    phrase_scored = []
            if not native_ok:
                for pk, row in rows_by_pk.items():
                    normalized_body = " ".join(
                        re.findall(r"[a-z][a-z0-9']+", str(row["full_text"]).lower())
                    )
                    count = normalized_body.count(phrase)
                    if count:
                        phrase_scored.append((pk, count))
            if phrase_scored:
                phrase_scored.sort(key=lambda item: (-item[1], item[0]))
                result.candidate_counts["phrase"] = len(phrase_scored)
                for rank, (pk, _) in enumerate(phrase_scored, start=1):
                    fused[pk] = fused.get(pk, 0.0) + 1.2 * (1.0 / (60 + rank))
                    source_sets.setdefault(pk, set()).add("phrase")

        if need_widen and _rapidfuzz_fuzz is not None and union_pks:
            fuzzy_scored: list[tuple[int, float]] = []
            for pk in union_pks[: cfg.candidate_limit]:
                row = rows_by_pk.get(pk)
                if row is None:
                    continue
                # Token-level fuzzy: whole-haystack ratio is dominated by
                # haystack length/summary wording and demotes true trigram
                # winners. Best token match against keys/title is the signal.
                candidate_tokens = _TOKEN_RE.findall(
                    f"{row['title_path']} {row['keys']}".lower()
                )
                best = 0.0
                if _rapidfuzz_process is not None and candidate_tokens and terms:
                    for term in terms:
                        match = _rapidfuzz_process.extractOne(
                            term, candidate_tokens, scorer=_rapidfuzz_fuzz.ratio
                        )
                        if match is not None:
                            best = max(best, float(match[1]))
                else:
                    haystack = f"{row['title_path']} {row['keys']} {row['summary']}"
                    best = float(_rapidfuzz_fuzz.ratio(query, haystack))
                fuzzy_scored.append((pk, best))
            fuzzy_scored.sort(key=lambda item: (-item[1], item[0]))
            if fuzzy_scored:
                result.candidate_counts["fuzzy"] = len(fuzzy_scored)
                for rank, (pk, _) in enumerate(fuzzy_scored, start=1):
                    fused[pk] = fused.get(pk, 0.0) + 0.5 * (1.0 / (60 + rank))
                    source_sets.setdefault(pk, set()).add("fuzzy")

        ranked_pks = sorted(fused, key=lambda pk: (-fused[pk], pk))
        if cfg.rerank and len(ranked_pks) > 1:
            ranked_pks = self._rerank(ranked_pks, fused, rows_by_pk, terms)
        selected: list[SearchHit] = []
        deferred: list[SearchHit] = []
        seen_hashes: set[str] = set()
        parent_counts: Counter[int | None] = Counter()
        for pk in ranked_pks:
            row = rows_by_pk.get(pk)
            if row is None:
                continue
            hit = self._row_to_hit(row, fused[pk], tuple(sorted(source_sets.get(pk, ()))))
            # Deferred hits keep their hash slot only once selected; dedup by hash.
            if hit.content_hash and hit.content_hash in seen_hashes:
                continue
            parent_key = hit.parent_id
            if parent_key is not None and parent_counts[parent_key] >= cfg.max_parent_hits:
                if hit.content_hash:
                    # Reserve hash so a later identical copy cannot sneak past the cap.
                    seen_hashes.add(hit.content_hash)
                deferred.append(hit)
                continue
            seen_hashes.add(hit.content_hash)
            parent_counts[parent_key] += 1
            selected.append(hit)
            if len(selected) >= result_k:
                break
        if len(selected) < result_k:
            for hit in deferred:
                if len(selected) >= result_k:
                    break
                selected.append(hit)

        timings["fusion_ms"] = (time.perf_counter() - t_fuse) * 1000.0
        result.hits = selected
        result.tier_reached = tier_reached
        result.coverage = float(coverage)

        if selected and confidence_label == "none":
            if coverage >= 0.5:
                confidence_label = "medium"
            elif selected:
                confidence_label = "low"
        if selected:
            result.confidence = max(0.0, min(1.0, 0.7 * coverage + 0.3 * min(1.0, fused.get(selected[0].node_pk, 0.0) * 10)))
        result.confidence_label = confidence_label if selected else "none"

        if assemble and selected:
            t_asm = time.perf_counter()
            result.packets = self.assemble_context(
                selected, query, token_budget=int(token_budget or cfg.token_budget)
            )
            timings["assembly_ms"] = (time.perf_counter() - t_asm) * 1000.0

        timings["total_ms"] = (time.perf_counter() - started) * 1000.0
        result.timings_ms = timings
        return result

    # -- reranking --------------------------------------------------------------
    @staticmethod
    def _proximity(terms: list[str], body_tokens: list[str]) -> float:
        """Window-based proximity: how tightly all present terms cluster."""
        positions: dict[str, list[int]] = {}
        for index, token in enumerate(body_tokens):
            if token in terms:
                positions.setdefault(token, []).append(index)
        if len(positions) < 2:
            return 0.0
        anchor = min(positions, key=lambda term: len(positions[term]))
        others = [term for term in positions if term != anchor]
        best = math.inf
        for start in positions[anchor]:
            end = start
            for term in others:
                spots = positions[term]
                at = bisect.bisect_left(spots, start)
                nearest = min(
                    (spots[i] for i in (at - 1, at) if 0 <= i < len(spots)),
                    key=lambda pos: abs(pos - start),
                )
                end = max(end, nearest)
            best = min(best, end - start + 1)
        if not math.isfinite(best) or best <= 0:
            return 0.0
        return min(1.0, len(positions) / best)

    def _rerank(
        self,
        ranked_pks: list[int],
        fused: dict[int, float],
        rows_by_pk: dict[int, sqlite3.Row],
        terms: list[str],
    ) -> list[int]:
        """Cheap top-k rerank: heading/body coverage, proximity, phrase.

        Only the fused head is rescored; the tail keeps its RRF order. All
        features are lexical and computed from already-fetched rows.
        """
        cfg = self.config
        pool = ranked_pks[: max(1, cfg.rerank_pool)]
        tail = ranked_pks[len(pool) :]
        unique_terms = list(dict.fromkeys(terms))[:16]
        if not unique_terms:
            return ranked_pks
        term_set = set(unique_terms)
        max_fused = max((fused.get(pk, 0.0) for pk in pool), default=0.0) or 1.0
        scored: list[tuple[float, int, int]] = []
        for order, pk in enumerate(pool):
            row = rows_by_pk.get(pk)
            if row is None:
                continue
            title_text = str(row["title_path"] or "")
            doc_title = str(row["doc_title"] or "")
            if doc_title and title_text.startswith(doc_title):
                title_text = title_text[len(doc_title) :]
            heading_tokens = set(_TOKEN_RE.findall(title_text.lower()))
            body_tokens = _TOKEN_RE.findall(str(row["full_text"] or "").lower())
            body_set = set(body_tokens)
            heading_cov = len(term_set & heading_tokens) / len(term_set)
            fuzzy_heading = 0.0
            if heading_tokens:
                for term in unique_terms:
                    if term in heading_tokens:
                        fuzzy_heading += 1.0
                        continue
                    term_grams = set(trigrams(term))
                    if not term_grams:
                        continue
                    fuzzy_heading += max(
                        (
                            len(term_grams & set(trigrams(token)))
                            / len(term_grams)
                            for token in heading_tokens
                            if abs(len(token) - len(term)) <= 2
                        ),
                        default=0.0,
                    )
                fuzzy_heading /= len(unique_terms)
            body_cov = len(term_set & body_set) / len(term_set)
            proximity = self._proximity(unique_terms, body_tokens)
            phrase = 1.0 if " ".join(unique_terms) in " ".join(body_tokens) else 0.0
            score = (
                fused.get(pk, 0.0) / max_fused
                + cfg.rerank_heading_weight * heading_cov
                + cfg.rerank_body_weight * body_cov
                + cfg.rerank_proximity_weight * proximity
                + cfg.rerank_phrase_weight * phrase
                + cfg.rerank_fuzzy_weight * fuzzy_heading
            )
            scored.append((-score, order, pk))
        scored.sort()
        return [pk for _, _, pk in scored] + tail

    # -- context assembly -------------------------------------------------------
    def assemble_context(
        self, hits: list[SearchHit], query: str, *, token_budget: int = 2500
    ) -> list[ContextPacket]:
        terms = _content_tokens(query)
        counter = self.config.token_counter or estimate_tokens
        packets: list[ContextPacket] = []
        used_tokens = 0
        used_parents: set[int] = set()
        parent_cache: dict[int, tuple[str, str]] = {}

        def parent_info(parent_id: int | None) -> tuple[str, str]:
            if parent_id is None:
                return "", ""
            if parent_id in parent_cache:
                return parent_cache[parent_id]
            row = self.db.conn.execute(
                "SELECT title, summary FROM nodes WHERE id = ?", (parent_id,)
            ).fetchone()
            info = (str(row["title"]), str(row["summary"])) if row is not None else ("", "")
            parent_cache[parent_id] = info
            return info

        for hit in hits:
            remaining = token_budget - used_tokens
            if remaining <= 0:
                break
            max_chars = min(900, max(200, remaining * 4))
            snippet = _snippet_around_terms(hit.full_text, terms, max_chars=max_chars)
            snippet = _fit_tokens(snippet, remaining, counter)
            snippet_tokens = counter(snippet)
            if not snippet or snippet_tokens <= 0:
                break

            parent_title, parent_summary = "", ""
            parent_cost = 0
            if hit.parent_id is not None and hit.parent_id not in used_parents:
                parent_title, parent_summary = parent_info(hit.parent_id)
                parent_cost = counter(parent_summary)
                if parent_summary and snippet_tokens + parent_cost > remaining:
                    parent_title, parent_summary, parent_cost = "", "", 0
                elif parent_summary:
                    used_parents.add(hit.parent_id)

            packets.append(
                ContextPacket(
                    node_id=hit.node_id,
                    doc_id=hit.doc_id,
                    doc_title=hit.doc_title,
                    source_type=hit.source_type,
                    title_path=hit.title_path,
                    page_start=hit.page_start,
                    page_end=hit.page_end,
                    snippet=snippet,
                    summary=hit.summary,
                    parent_summary=parent_summary,
                    parent_title=parent_title,
                    tokens=snippet_tokens + parent_cost,
                )
            )
            used_tokens += snippet_tokens + parent_cost
        return packets
