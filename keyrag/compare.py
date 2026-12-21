"""Compare KeyRAG against lexical, tuned, dense, and hybrid baselines.

Strategies evaluated on the same indexed leaf chunks:

- ``keyrag``: the tiered lexical waterfall (exact keys, metadata BM25, widening,
  RRF, context assembly skipped for timing parity).
- ``fts5``: raw SQLite FTS5 BM25 over ``title_path + full_text``.
- ``fts5_tuned``: fielded BM25 (title weight 3x), AND/OR/prefix/trigram
  candidate sources fused with RRF.
- ``grep``: single-shot grep-style baseline ranking chunks by distinct query
  terms matched and occurrence count (no multi-turn agent loop).
- ``dense`` (optional): cosine similarity from a small local embedder
  (potion static, Arctic XS int8, or BGE/E5 ONNX).
- ``hybrid`` (optional): RRF fusion of tuned FTS5 and dense.

Reports per-class and dev/holdout splits with bootstrap 95% confidence
intervals. Also evaluates budgeted context assembly and deterministic
extractive citation smoke metrics (valid citation rate, unsupported claim
rate via lexical support, tokens per answer).

Run::

    keyrag compare --db data/keyrag.db --queries golden/queries.json
    keyrag compare --corpus benchmarks/corpus --queries benchmarks/queries.json
    keyrag compare --corpus benchmarks/corpus --model-dir ~/.cache/keyrag/bge \\
        --dense-backend bge --out report.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Callable

from keyrag.bench_corpus import DEFAULT_MANIFEST, REPO_ROOT, build_corpus, file_sha256
from keyrag.db import KeyRAGDB, estimate_tokens
from keyrag.golden import GoldenQuery, load_golden_queries
from keyrag.llm_bridge import format_packets
from keyrag.query import QueryConfig, QueryEngine

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CIT_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.\-]*:\d{6})\]")
_SENTENCE_RE = re.compile(r"(?<=[.!?])(?!\s*\[)\s+|\n+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from how in into is it of on or that the to "
    "what when where which why with does do can could should would will".split()
)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(query):
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            terms.append(lowered)
    return terms


def _fts_query(query: str, mode: str = "or") -> str | None:
    terms = _terms(query)
    if not terms:
        return None
    op = " AND " if mode == "and" else " OR "
    return op.join(f'"{term}"' for term in terms)


def _bootstrap_interval(
    values: list[float],
    *,
    resamples: int = 1000,
    seed: int = 0,
) -> list[float]:
    if not values:
        return [0.0, 0.0]
    if resamples <= 0:
        mean = sum(values) / len(values)
        return [round(mean, 4), round(mean, 4)]
    rng = random.Random(seed)
    n = len(values)
    draws: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        draws.append(total / n)
    draws.sort()
    lo_index = max(0, int(0.025 * resamples))
    hi_index = min(resamples - 1, int(0.975 * resamples))
    return [round(draws[lo_index], 4), round(draws[hi_index], 4)]


class FTS5Baseline:
    """Plain SQLite FTS5 BM25 over the same leaf chunks (in-memory copy)."""

    def __init__(self, db: KeyRAGDB) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute(
            "CREATE VIRTUAL TABLE node_fts USING fts5("
            "node_id UNINDEXED, title_path, full_text, tokenize='unicode61')"
        )
        rows = db.conn.execute(
            "SELECT node_id, title_path, full_text FROM nodes"
            " WHERE searchable = 1 ORDER BY id"
        ).fetchall()
        self.conn.executemany(
            "INSERT INTO node_fts(node_id, title_path, full_text) VALUES (?, ?, ?)",
            [
                (row["node_id"], row["title_path"] or "", row["full_text"] or "")
                for row in rows
            ],
        )
        self.conn.commit()
        self.nodes = len(rows)

    def search(
        self, query: str, *, top_k: int = 5, mode: str = "or", limit: int | None = None
    ) -> list[str]:
        match = _fts_query(query, mode)
        if not match:
            return []
        rows = self.conn.execute(
            "SELECT node_id FROM node_fts WHERE node_fts MATCH ?"
            " ORDER BY bm25(node_fts) LIMIT ?",
            (match, int(limit or top_k)),
        ).fetchall()
        return [str(row[0]) for row in rows]

    def close(self) -> None:
        self.conn.close()


class TunedFTS5Baseline:
    """Fielded FTS5 baseline: 3x title weight, AND/OR + prefix + trigram RRF."""

    def __init__(self, db: KeyRAGDB, *, rrf_k: int = 60) -> None:
        self.conn = sqlite3.connect(":memory:")
        self.rrf_k = int(rrf_k)
        self.conn.execute(
            "CREATE VIRTUAL TABLE node_fts USING fts5("
            "title_path, full_text, tokenize='unicode61')"
        )
        rows = db.conn.execute(
            "SELECT node_id, title_path, full_text FROM nodes"
            " WHERE searchable = 1 ORDER BY id"
        ).fetchall()
        self._ids = [""] + [str(row["node_id"]) for row in rows]
        self.conn.executemany(
            "INSERT INTO node_fts(rowid, title_path, full_text) VALUES (?, ?, ?)",
            [
                (index, row["title_path"] or "", row["full_text"] or "")
                for index, row in enumerate(rows, start=1)
            ],
        )
        self._tri = False
        try:
            self.conn.execute(
                "CREATE VIRTUAL TABLE node_tri USING fts5("
                "title_path, full_text, tokenize='trigram')"
            )
            self.conn.executemany(
                "INSERT INTO node_tri(rowid, title_path, full_text) VALUES (?, ?, ?)",
                [
                    (index, row["title_path"] or "", row["full_text"] or "")
                    for index, row in enumerate(rows, start=1)
                ],
            )
            self._tri = True
        except sqlite3.OperationalError:  # pragma: no cover - old SQLite builds
            self._tri = False
        self.conn.commit()
        self.nodes = len(rows)

    def _weighted(self, table: str, match: str, limit: int) -> list[str]:
        try:
            rows = self.conn.execute(
                f"SELECT rowid FROM {table} WHERE {table} MATCH ?"
                f" ORDER BY bm25({table}, 3.0, 1.0) LIMIT ?",
                (match, int(limit)),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [self._ids[int(row[0])] for row in rows]

    def search(
        self, query: str, *, top_k: int = 5, mode: str = "or", limit: int | None = None
    ) -> list[str]:
        terms = _terms(query)
        if not terms:
            return []
        count = int(limit or top_k)
        pool = max(count * 4, 40)
        sources: list[tuple[str, list[str], float]] = []
        quoted = [f'"{term}"' for term in terms]
        sources.append(
            ("and", self._weighted("node_fts", " AND ".join(quoted), pool), 1.2)
        )
        sources.append(
            ("or", self._weighted("node_fts", " OR ".join(quoted), pool), 1.0)
        )
        prefix_terms = [term for term in terms if len(term) >= 3]
        if prefix_terms:
            prefix_match = " OR ".join(f"{term}*" for term in prefix_terms[:8])
            sources.append(("prefix", self._weighted("node_fts", prefix_match, pool), 0.7))
        if self._tri:
            tri_terms = [term for term in terms if len(term) >= 3][:8]
            if tri_terms:
                tri_match = " OR ".join(f'"{term}"' for term in tri_terms)
                sources.append(("trigram", self._weighted("node_tri", tri_match, pool), 0.6))
        fused: dict[str, float] = {}
        for name, ranked, weight in sources:
            for rank, node_id in enumerate(ranked, start=1):
                fused[node_id] = fused.get(node_id, 0.0) + weight / (self.rrf_k + rank)
        ranked_ids = sorted(fused, key=lambda node_id: (-fused[node_id], node_id))
        return ranked_ids[: int(limit or top_k)]

    def close(self) -> None:
        self.conn.close()


class GrepBaseline:
    """Single-shot grep-style baseline: literal terms, distinct-match ranking."""

    def __init__(self, db: KeyRAGDB) -> None:
        rows = db.conn.execute(
            "SELECT node_id, title_path, full_text FROM nodes"
            " WHERE searchable = 1 ORDER BY id"
        ).fetchall()
        self.rows = [
            (
                str(row["node_id"]),
                (f"{row['title_path'] or ''}\n{row['full_text'] or ''}").lower(),
            )
            for row in rows
        ]
        self.nodes = len(self.rows)

    def search(
        self, query: str, *, top_k: int = 5, mode: str = "or", limit: int | None = None
    ) -> list[str]:
        terms = [term for term in _terms(query) if term not in _STOPWORDS and len(term) >= 2]
        if not terms:
            terms = _terms(query)
        if not terms:
            return []
        count = int(limit or top_k)
        phrase = query.strip().lower()
        scored: list[tuple[int, int, int, str]] = []
        for node_id, text in self.rows:
            distinct = 0
            occurrences = 0
            for term in terms:
                hits = text.count(term)
                if hits:
                    distinct += 1
                    occurrences += min(hits, 20)
            if distinct == 0:
                continue
            phrase_hit = 1 if len(phrase) >= 3 and phrase in text else 0
            scored.append((distinct, phrase_hit, occurrences, node_id))
        scored.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
        return [node_id for _, _, _, node_id in scored[:count]]

    def close(self) -> None:
        pass


class DenseBaseline:
    """Cosine similarity over local embeddings of the same leaf chunks."""

    def __init__(
        self,
        db: KeyRAGDB,
        embedder: Any,
        *,
        max_chars: int = 2000,
    ) -> None:
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError(
                "numpy is required for dense baselines: pip install 'keyrag[static]'"
            ) from exc
        self._np = np
        self.embedder = embedder
        rows = db.conn.execute(
            "SELECT id, node_id, title_path, full_text FROM nodes"
            " WHERE searchable = 1 ORDER BY id"
        ).fetchall()
        self.node_ids = [str(row["node_id"]) for row in rows]
        self.node_pks = [int(row["id"]) for row in rows]
        texts = [
            f"{row['title_path'] or ''}\n{row['full_text'] or ''}"[:max_chars]
            for row in rows
        ]
        started = time.perf_counter()
        encode_passages = getattr(embedder, "encode_passages", None)
        if callable(encode_passages):
            self.matrix = np.asarray(encode_passages(texts), dtype=np.float32)
        else:
            self.matrix = np.asarray(embedder.encode(texts), dtype=np.float32)
        self.build_ms = round((time.perf_counter() - started) * 1000.0, 1)
        self.dim = int(getattr(embedder, "dim", self.matrix.shape[1] if self.matrix.size else 0))

    def search(
        self, query: str, *, top_k: int = 5, limit: int | None = None
    ) -> list[str]:
        if not self.node_ids:
            return []
        # Prefer encode_queries (query prefixes) and always include encoding time.
        encode_queries = getattr(self.embedder, "encode_queries", None)
        if callable(encode_queries):
            raw_vector = encode_queries([query])[0]
        else:
            raw_vector = self.embedder.encode([query])[0]
        query_vector = self._np.asarray(raw_vector, dtype=self._np.float32)
        scores = self.matrix @ query_vector
        count = int(limit or top_k)
        if count >= len(scores):
            order = self._np.argsort(-scores)
        else:
            order = self._np.argpartition(-scores, count)[:count]
            order = order[self._np.argsort(-scores[order])]
        return [self.node_ids[int(index)] for index in order[:count]]


class HybridBaseline:
    """RRF fusion of a lexical baseline and dense rankings."""

    def __init__(
        self,
        fts: Any,
        dense: DenseBaseline,
        *,
        rrf_k: int = 60,
        pool: int = 50,
        fts_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> None:
        self.fts = fts
        self.dense = dense
        self.rrf_k = int(rrf_k)
        self.pool = int(pool)
        self.fts_weight = float(fts_weight)
        self.dense_weight = float(dense_weight)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "or",
        limit: int | None = None,
    ) -> list[str]:
        count = int(limit or top_k)
        scores: dict[str, float] = {}
        for rank, node_id in enumerate(
            self.fts.search(query, top_k=count, mode=mode, limit=self.pool), 1
        ):
            scores[node_id] = scores.get(node_id, 0.0) + self.fts_weight / (
                self.rrf_k + rank
            )
        for rank, node_id in enumerate(
            self.dense.search(query, top_k=count, limit=self.pool), 1
        ):
            scores[node_id] = scores.get(node_id, 0.0) + self.dense_weight / (
                self.rrf_k + rank
            )
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [node_id for node_id, _ in ranked[:count]]


def _metric_block(
    records: list[dict[str, Any]],
    recall_key: str,
    *,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    n = len(records)
    recalls = [float(item["recall"]) for item in records]
    mrrs = [float(item["mrr"]) for item in records]
    walls = [float(item["wall_ms"]) for item in records]
    return {
        "n": n,
        recall_key: round(sum(recalls) / max(n, 1), 4),
        f"{recall_key}_ci95": _bootstrap_interval(recalls, resamples=bootstrap, seed=seed),
        "mrr": round(sum(mrrs) / max(n, 1), 4),
        "mrr_ci95": _bootstrap_interval(mrrs, resamples=bootstrap, seed=seed),
        "wall_p50_ms": round(_percentile(walls, 50), 2),
        "wall_p95_ms": round(_percentile(walls, 95), 2),
    }


def evaluate_search_callable(
    queries: list[GoldenQuery],
    search_fn: Callable[[str], list[str]],
    *,
    top_k: int = 5,
    warmup: bool = True,
    bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    if warmup:
        for query in queries:
            search_fn(query.query)
    recall_key = f"recall@{top_k}"
    records: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    total_start = time.perf_counter()
    for query in queries:
        start = time.perf_counter()
        hit_ids = search_fn(query.query)[:top_k]
        wall_ms = (time.perf_counter() - start) * 1000.0
        rank = next(
            (index + 1 for index, node_id in enumerate(hit_ids) if node_id in query.targets),
            None,
        )
        recall = 1.0 if rank else 0.0
        mrr = 1.0 / rank if rank else 0.0
        split = query.split or "all"
        records.append(
            {
                "class": query.query_class,
                "split": split,
                "recall": recall,
                "mrr": mrr,
                "wall_ms": wall_ms,
            }
        )
        details.append(
            {
                "id": query.qid,
                "class": query.query_class,
                "split": split,
                "doc_id": query.doc_id,
                "query": query.query,
                "hit": bool(rank),
                "rank": rank,
                "wall_ms": round(wall_ms, 2),
                "top_hits": hit_ids[:3],
            }
        )
    overall = _metric_block(records, recall_key, bootstrap=bootstrap, seed=seed)
    by_class = {}
    for name in sorted({str(item["class"]) for item in records}):
        subset = [item for item in records if item["class"] == name]
        by_class[name] = _metric_block(subset, recall_key, bootstrap=bootstrap, seed=seed)
    by_split = {}
    for name in sorted({str(item["split"]) for item in records}):
        subset = [item for item in records if item["split"] == name]
        by_split[name] = _metric_block(subset, recall_key, bootstrap=bootstrap, seed=seed)
    return {
        "queries": len(queries),
        "elapsed_ms_total": round((time.perf_counter() - total_start) * 1000.0, 1),
        "overall": overall,
        "by_class": by_class,
        "by_split": by_split,
        "details": details,
    }


def evaluate_keyrag(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    warmup: bool = True,
    config: QueryConfig | None = None,
    bootstrap: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    engine = QueryEngine(db, config)
    return evaluate_search_callable(
        queries,
        lambda query: [
            hit.node_id
            for hit in engine.search(query, top_k=top_k, assemble=False).hits
        ],
        top_k=top_k,
        warmup=warmup,
        bootstrap=bootstrap,
        seed=seed,
    )


def evaluate_fts5(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    mode: str = "or",
    warmup: bool = True,
    bootstrap: int = 1000,
    seed: int = 0,
) -> tuple[dict[str, Any], FTS5Baseline]:
    baseline = FTS5Baseline(db)
    report = evaluate_search_callable(
        queries,
        lambda query: baseline.search(query, top_k=top_k, mode=mode),
        top_k=top_k,
        warmup=warmup,
        bootstrap=bootstrap,
        seed=seed,
    )
    return report, baseline


def load_embedder(backend: str, model_dir: str | Path) -> Any:
    """Create a local embedder from a downloaded model directory."""
    resolved = backend
    base = Path(model_dir).expanduser()
    if resolved == "auto":
        if (base / "model.safetensors").is_file():
            resolved = "potion"
        elif (base / "onnx" / "model_int8.onnx").is_file():
            resolved = "arctic"
        else:
            from keyrag.onnx_embedder import detect_onnx_backend

            detected = detect_onnx_backend(base)
            if detected:
                resolved = detected
            else:
                raise RuntimeError(
                    f"Could not detect a keyrag embedder model in {base}; "
                    "expected model.safetensors (potion), onnx/model_int8.onnx "
                    "(arctic), or a bge/e5 ONNX export"
                )
    if resolved == "potion":
        from keyrag.static_vectors import StaticEmbedder

        return StaticEmbedder(model_dir)
    if resolved == "arctic":
        from keyrag.arctic_vectors import ArcticEmbedder

        return ArcticEmbedder(model_dir)
    if resolved in {"bge", "e5", "onnx"}:
        from keyrag.onnx_embedder import OnnxTextEmbedder

        return OnnxTextEmbedder(model_dir, backend=resolved)
    raise ValueError(f"Unknown dense backend: {backend}")


def download_embedder_model(backend: str, model_dir: str | Path) -> Path:
    if backend == "potion":
        from keyrag.static_vectors import download_static_model

        return download_static_model(model_dir)
    if backend == "arctic":
        from keyrag.arctic_vectors import download_arctic_model

        return download_arctic_model(model_dir)
    if backend in {"bge", "e5"}:
        from keyrag.onnx_embedder import download_onnx_model

        return download_onnx_model(backend, model_dir)
    raise ValueError(f"Unknown dense backend: {backend}")


def _content_word_tokens(text: str) -> list[str]:
    return [
        token.lower()
        for token in _TOKEN_RE.findall(text)
        if len(token) >= 3 and token.lower() not in _STOPWORDS
    ]


def extractive_answer(query: str, packets: list[Any]) -> str:
    """Deterministic grounded answer: quote the best sentence of a packet."""
    if not packets:
        return ""
    query_tokens = set(_content_word_tokens(query))
    best_score = (-1.0, -1)
    best_sentence = ""
    best_node_id = ""
    for packet_index, packet in enumerate(packets[:3]):
        text = " ".join(str(packet.snippet or "").split())
        sentences = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
        for sentence_index, sentence in enumerate(sentences):
            if len(_TOKEN_RE.findall(sentence)) < 4:
                continue
            words = set(_content_word_tokens(sentence))
            overlap = len(words & query_tokens) / max(len(query_tokens), 1)
            score = (overlap, -packet_index * 10 - sentence_index)
            if score > best_score:
                best_score = score
                best_sentence = sentence
                best_node_id = str(packet.node_id)
    if not best_sentence:
        best_sentence = " ".join(str(packets[0].snippet or "").split())
        best_node_id = str(packets[0].node_id)
    if not best_sentence:
        return ""
    if best_sentence[-1] in ".!?":
        return f"{best_sentence[:-1]} [{best_node_id}]{best_sentence[-1]}"
    return f"{best_sentence} [{best_node_id}]"


def score_answer(
    query: str,
    answer: str,
    packets: list[Any],
    *,
    token_counter: Callable[[str], int] | None = None,
) -> dict[str, Any]:
    """Score citation validity and lexical claim support for one answer."""
    count_tokens = token_counter or estimate_tokens
    packet_by_id = {str(packet.node_id): packet for packet in packets}
    citations = _CIT_RE.findall(answer)
    valid_citations = [cid for cid in citations if cid in packet_by_id]
    claims_total = 0
    claims_cited = 0
    claims_supported = 0
    for sentence in [part.strip() for part in _SENTENCE_RE.split(answer) if part.strip()]:
        claim_text = _CIT_RE.sub("", sentence).strip()
        claim_tokens = list(dict.fromkeys(_content_word_tokens(claim_text)))
        if len(claim_tokens) < 3:
            continue
        claims_total += 1
        sentence_citations = [
            cid for cid in _CIT_RE.findall(sentence) if cid in packet_by_id
        ]
        if sentence_citations:
            claims_cited += 1
            evidence_tokens: set[str] = set()
            for cid in sentence_citations:
                packet = packet_by_id[cid]
                evidence_tokens.update(
                    _content_word_tokens(
                        f"{packet.title_path} {packet.snippet} {packet.summary} "
                        f"{packet.parent_summary}"
                    )
                )
            supported = sum(1 for token in claim_tokens if token in evidence_tokens)
            if supported / len(claim_tokens) >= 0.5:
                claims_supported += 1
    return {
        "citations_total": len(citations),
        "valid_citations": len(valid_citations),
        "claims_total": claims_total,
        "claims_cited": claims_cited,
        "claims_supported": claims_supported,
        "answer_tokens": count_tokens(answer),
        "context_tokens": count_tokens(format_packets(packets)),
    }


def _answer_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    answered = sum(1 for item in records if item["answer"])
    citations_total = sum(item["citations_total"] for item in records)
    valid_citations = sum(item["valid_citations"] for item in records)
    claims_total = sum(item["claims_total"] for item in records)
    claims_cited = sum(item["claims_cited"] for item in records)
    claims_supported = sum(item["claims_supported"] for item in records)
    context_tokens = [item["context_tokens"] for item in records]
    answer_tokens = [item["answer_tokens"] for item in records if item["answer"]]
    return {
        "queries": n,
        "answered": answered,
        "no_answer_rate": round((n - answered) / max(n, 1), 4),
        "valid_citation_rate": round(valid_citations / citations_total, 4)
        if citations_total
        else 0.0,
        "citation_coverage": round(claims_cited / claims_total, 4)
        if claims_total
        else 0.0,
        "unsupported_claim_rate": round((claims_total - claims_supported) / claims_total, 4)
        if claims_total
        else 0.0,
        "claims_total": claims_total,
        "citations_total": citations_total,
        "context_tokens_mean": round(sum(context_tokens) / max(n, 1), 1),
        "context_tokens_p95": round(_percentile(context_tokens, 95), 1),
        "answer_tokens_mean": round(sum(answer_tokens) / max(len(answer_tokens), 1), 1),
    }


def evaluate_answers(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    token_budget: int = 2500,
    answer_fn: Callable[[str, list[Any]], str] | None = None,
    config: QueryConfig | None = None,
    token_counter: Callable[[str], int] | None = None,
    warmup: bool = True,
    include_details: bool = False,
) -> dict[str, Any]:
    """Evaluate budgeted context + answer/citation metrics.

    The default answer_fn is deterministic and extractive, so it is a pipeline
    smoke check (citations are valid and claims quote cited packets by
    construction), not a measure of LLM faithfulness. Pass a custom answer_fn
    to score a real model's answers on the same queries.
    """
    engine = QueryEngine(db, config)
    if warmup:
        for query in queries:
            engine.search(query.query, top_k=top_k, assemble=False)
    records: list[dict[str, Any]] = []
    for query in queries:
        result = engine.search(
            query.query, top_k=top_k, token_budget=token_budget, assemble=True
        )
        packets = result.packets
        answer = (answer_fn(query.query, packets) if answer_fn is not None else extractive_answer(query.query, packets))
        metrics = score_answer(
            query.query, answer, packets, token_counter=token_counter
        )
        split = query.split or "all"
        records.append(
            {
                "id": query.qid,
                "class": query.query_class,
                "split": split,
                "answer": answer,
                "packet_ids": [str(packet.node_id) for packet in packets],
                **metrics,
            }
        )
    overall = _answer_summary(records)
    by_split = {
        name: _answer_summary([item for item in records if item["split"] == name])
        for name in sorted({str(item["split"]) for item in records})
    }
    by_class = {
        name: _answer_summary([item for item in records if item["class"] == name])
        for name in sorted({str(item["class"]) for item in records})
    }
    report: dict[str, Any] = {
        "answerer": "custom" if answer_fn is not None else "extractive",
        "token_budget": int(token_budget),
        "overall": overall,
        "by_split": by_split,
        "by_class": by_class,
    }
    if include_details:
        report["details"] = records
    return report


def run_comparison(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    fts_mode: str = "or",
    warmup: bool = True,
    embedder: Any | None = None,
    dense_backend: str = "",
    bootstrap: int = 1000,
    seed: int = 0,
    include_answers: bool = True,
    answer_fn: Callable[[str, list[Any]], str] | None = None,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    results["keyrag"] = evaluate_keyrag(
        db,
        queries,
        top_k=top_k,
        warmup=warmup,
        bootstrap=bootstrap,
        seed=seed,
    )
    fts_report, fts_baseline = evaluate_fts5(
        db,
        queries,
        top_k=top_k,
        mode=fts_mode,
        warmup=warmup,
        bootstrap=bootstrap,
        seed=seed,
    )
    results["fts5"] = fts_report
    tuned = TunedFTS5Baseline(db)
    grep = GrepBaseline(db)
    dense: DenseBaseline | None = None
    dense_info: dict[str, Any] | None = None
    try:
        results["fts5_tuned"] = evaluate_search_callable(
            queries,
            lambda query: tuned.search(query, top_k=top_k, mode=fts_mode),
            top_k=top_k,
            warmup=warmup,
            bootstrap=bootstrap,
            seed=seed,
        )
        results["grep"] = evaluate_search_callable(
            queries,
            lambda query: grep.search(query, top_k=top_k, mode=fts_mode),
            top_k=top_k,
            warmup=warmup,
            bootstrap=bootstrap,
            seed=seed,
        )
        if embedder is not None:
            dense = DenseBaseline(db, embedder)
            results["dense"] = evaluate_search_callable(
                queries,
                lambda query: dense.search(query, top_k=top_k),
                top_k=top_k,
                warmup=warmup,
                bootstrap=bootstrap,
                seed=seed,
            )
            hybrid = HybridBaseline(tuned, dense)
            results["hybrid"] = evaluate_search_callable(
                queries,
                lambda query: hybrid.search(query, top_k=top_k, mode=fts_mode),
                top_k=top_k,
                warmup=warmup,
                bootstrap=bootstrap,
                seed=seed,
            )
            from keyrag.static_vectors import StaticVectorIndex

            semantic_index = StaticVectorIndex(
                embedder=embedder,
                vectors=dense.matrix,
                node_pks=dense.node_pks,
                manifest={},
            )
            results["keyrag_semantic"] = evaluate_keyrag(
                db,
                queries,
                top_k=top_k,
                warmup=warmup,
                config=QueryConfig(semantic_index=semantic_index),
                bootstrap=bootstrap,
                seed=seed,
            )
            dense_info = {
                "backend": dense_backend or type(embedder).__name__,
                "dim": dense.dim,
                "vectors": len(dense.node_ids),
                "build_ms": dense.build_ms,
                "index_mb": round(
                    len(dense.node_ids) * dense.dim * 4 / (1024 * 1024), 2
                ),
            }
    finally:
        fts_baseline.close()
        tuned.close()
        grep.close()
    report: dict[str, Any] = {
        "queries": len(queries),
        "top_k": top_k,
        "fts_mode": fts_mode,
        "nodes": fts_baseline.nodes,
        "bootstrap_resamples": int(bootstrap),
        "bootstrap_seed": int(seed),
        "results": results,
    }
    if dense_info is not None:
        report["dense_index"] = dense_info
    if include_answers:
        counter = getattr(embedder, "count_tokens", None) if embedder is not None else None
        report["answers"] = evaluate_answers(
            db,
            queries,
            top_k=top_k,
            warmup=warmup,
            answer_fn=answer_fn,
            config=QueryConfig(token_counter=counter) if counter else None,
            token_counter=counter,
        )
    return report


def _format_ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def check_regression(
    report: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tolerance: float = 0.02,
    class_tolerance: float = 0.10,
    min_class_n: int = 5,
) -> list[str]:
    """Compare recall@k against a committed report; return failure messages.

    Strategies or classes missing from either report are skipped, so a
    lexical-only CI run can be checked against a full dense report. Tiny
    classes (n < min_class_n) are skipped because one query moves them a lot.
    """
    recall_key = f"recall@{report['top_k']}"
    failures: list[str] = []
    for strategy, base in baseline.get("results", {}).items():
        current = report["results"].get(strategy)
        if current is None:
            continue
        current_overall = current["overall"][recall_key]
        base_overall = base["overall"][recall_key]
        if current_overall < base_overall - tolerance:
            failures.append(
                f"{strategy} overall {recall_key}: {current_overall:.4f}"
                f" < baseline {base_overall:.4f} - {tolerance:.3f}"
            )
        for query_class, base_class in base.get("by_class", {}).items():
            current_class = current.get("by_class", {}).get(query_class)
            if current_class is None or int(base_class.get("n", 0)) < min_class_n:
                continue
            current_value = current_class[recall_key]
            base_value = base_class[recall_key]
            if current_value < base_value - class_tolerance:
                failures.append(
                    f"{strategy}/{query_class} (n={base_class['n']}) {recall_key}:"
                    f" {current_value:.4f} < baseline {base_value:.4f}"
                    f" - {class_tolerance:.3f}"
                )
    return failures


def _print_summary(report: dict[str, Any]) -> None:
    top_k = report["top_k"]
    recall_key = f"recall@{top_k}"
    print(f"queries={report['queries']} nodes={report['nodes']} top_k={top_k}")
    corpus = report.get("corpus")
    if corpus:
        print(
            f"corpus db_sha256={corpus.get('db_sha256')} "
            f"documents={corpus.get('documents')} "
            f"db_matches_manifest={corpus.get('db_matches_manifest')}"
        )
    for strategy, result in report["results"].items():
        overall = result["overall"]
        ci_key = f"{recall_key}_ci95"
        print(
            f"\n[{strategy}] {recall_key}={overall[recall_key]:.4f} "
            f"CI={_format_ci(overall.get(ci_key, [0.0, 0.0]))} "
            f"mrr={overall['mrr']:.4f} "
            f"mrr_CI={_format_ci(overall.get('mrr_ci95', [0.0, 0.0]))} "
            f"p50={overall['wall_p50_ms']}ms p95={overall['wall_p95_ms']}ms"
        )
        for split, stats in result.get("by_split", {}).items():
            print(
                f"  split {split:<10} n={stats['n']:<3} "
                f"{recall_key}={stats[recall_key]:.4f} mrr={stats['mrr']:.4f}"
            )
        for name, stats in result["by_class"].items():
            print(
                f"  class {name:<12} n={stats['n']:<3} "
                f"{recall_key}={stats[recall_key]:.4f} mrr={stats['mrr']:.4f} "
                f"p95={stats['wall_p95_ms']}ms"
            )
    if "dense_index" in report:
        print(f"\ndense_index={json.dumps(report['dense_index'])}")
    answers = report.get("answers")
    if answers:
        overall = answers["overall"]
        print(
            f"\n[answers:{answers.get('answerer', 'custom')}] "
            f"valid_citation_rate={overall['valid_citation_rate']:.4f} "
            f"unsupported_claim_rate={overall['unsupported_claim_rate']:.4f} "
            f"citation_coverage={overall['citation_coverage']:.4f} "
            f"context_tokens_mean={overall['context_tokens_mean']} "
            f"answer_tokens_mean={overall['answer_tokens_mean']} "
            f"no_answer_rate={overall['no_answer_rate']:.4f}"
        )


def _resolve_corpus(args: argparse.Namespace) -> tuple[Path, Path, Path | None]:
    corpus_dir = Path(args.corpus).expanduser()
    if corpus_dir.is_file():
        corpus_dir = corpus_dir.parent
    db_path = corpus_dir / "keyrag.db"
    if not db_path.is_file():
        manifest_path = Path(args.manifest).expanduser()
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Corpus DB missing at {db_path} and manifest not found at {manifest_path}; "
                "run scripts/build_bench_corpus.py or pass --manifest"
            )
        print(
            f"building corpus at {corpus_dir} from {manifest_path}...",
            file=sys.stderr,
        )
        build_corpus(manifest_path, corpus_dir)
    if args.queries:
        queries_path = Path(args.queries).expanduser()
    else:
        candidates = [
            corpus_dir.parent / "queries.json",
            REPO_ROOT / "benchmarks" / "queries.json",
        ]
        queries_path = next((path for path in candidates if path.is_file()), candidates[0])
    build_manifest = corpus_dir / "build_manifest.json"
    return db_path, queries_path, build_manifest if build_manifest.is_file() else None


def _corpus_summary(build_manifest: Path, db_path: Path) -> dict[str, Any]:
    manifest = json.loads(build_manifest.read_text(encoding="utf-8"))
    actual_sha = file_sha256(db_path)
    docs = manifest.get("documents", [])
    return {
        "cache_dir": str(db_path.parent),
        "db_sha256": actual_sha,
        "manifest_db_sha256": manifest.get("db_sha256"),
        "db_matches_manifest": actual_sha == manifest.get("db_sha256"),
        "documents": len(docs),
        "dev_documents": sorted(
            str(doc["doc_id"]) for doc in docs if doc.get("split", "dev") == "dev"
        ),
        "holdout_documents": sorted(
            str(doc["doc_id"]) for doc in docs if doc.get("split") == "holdout"
        ),
        "stats": manifest.get("stats", {}),
        "sources": [
            {
                "doc_id": doc.get("doc_id"),
                "url": doc.get("url"),
                "sha256": doc.get("sha256"),
                "split": doc.get("split"),
            }
            for doc in docs
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare KeyRAG against raw/tuned FTS5, grep, and optional "
            "dense/hybrid baselines"
        )
    )
    parser.add_argument(
        "--corpus",
        help="Benchmark corpus directory; auto-builds keyrag.db if missing",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Corpus manifest used when --corpus needs building",
    )
    parser.add_argument("--db", default="data/keyrag.db")
    parser.add_argument("--queries", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--fts-mode", choices=["or", "and"], default="or")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--model-dir",
        help="Local embedder directory for dense/hybrid baselines "
        "(potion static, Arctic Embed XS, or BGE/E5 ONNX)",
    )
    parser.add_argument(
        "--dense-backend",
        choices=["auto", "potion", "arctic", "bge", "e5"],
        default="auto",
    )
    parser.add_argument(
        "--download-model",
        choices=["potion", "arctic", "bge", "e5"],
        help="Download the embedder model into --model-dir before benchmarking",
    )
    parser.add_argument("--no-answers", action="store_true", help="Skip answer/citation metrics")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed")
    parser.add_argument(
        "--baseline",
        help="Committed report to gate against; exits non-zero on recall regression",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="Allowed overall recall@k drop below --baseline (default 0.02)",
    )
    parser.add_argument(
        "--class-tolerance",
        type=float,
        default=0.10,
        help="Allowed per-class recall@k drop below --baseline (default 0.10)",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit per-query details from the JSON report",
    )
    parser.add_argument("--out", help="Optional JSON report path")
    args = parser.parse_args(argv)

    try:
        if args.corpus:
            db_path, queries_path, build_manifest = _resolve_corpus(args)
        else:
            db_path = Path(args.db)
            queries_path = Path(args.queries or "golden/queries.json")
            build_manifest = None
    except Exception as exc:
        parser.error(str(exc))

    embedder = None
    dense_backend = args.dense_backend
    if args.download_model and not args.model_dir:
        parser.error("--download-model requires --model-dir")
    if args.download_model:
        download_embedder_model(args.download_model, args.model_dir)
        dense_backend = args.download_model
    if args.model_dir:
        embedder = load_embedder(dense_backend, args.model_dir)
        dense_backend = dense_backend if dense_backend != "auto" else type(embedder).__name__

    db = KeyRAGDB(db_path)
    try:
        queries = load_golden_queries(queries_path, db)
        report = run_comparison(
            db,
            queries,
            top_k=args.top_k,
            fts_mode=args.fts_mode,
            warmup=not args.no_warmup,
            embedder=embedder,
            dense_backend=dense_backend,
            bootstrap=args.bootstrap,
            seed=args.seed,
            include_answers=not args.no_answers,
        )
    finally:
        db.close()
    if build_manifest is not None and Path(db_path).is_file():
        report["corpus"] = _corpus_summary(build_manifest, db_path)
    if args.summary_only:
        for result in report["results"].values():
            result.pop("details", None)
        report.get("answers", {}).pop("details", None)
    _print_summary(report)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.baseline:
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        failures = check_regression(
            report,
            baseline,
            tolerance=args.tolerance,
            class_tolerance=args.class_tolerance,
        )
        if failures:
            print("\n[regression] FAIL", file=sys.stderr)
            for failure in failures:
                print(f"  {failure}", file=sys.stderr)
            return 1
        print(
            f"\n[regression] PASS vs {args.baseline}"
            f" (tolerance {args.tolerance}, class {args.class_tolerance})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
