"""Compare KeyRAG against plain lexical and dense baselines on a golden set.

Strategies evaluated on the same indexed document chunks:

- ``keyrag``: the tiered lexical waterfall (exact keys, metadata BM25, widening,
  RRF, context assembly skipped for timing parity).
- ``fts5``: raw SQLite FTS5 BM25 over ``title_path + full_text`` of the same
  searchable leaf chunks (no keys, gating, or hierarchy).
- ``dense`` (optional): cosine similarity from a small local embedder
  (potion-retrieval-32M via pure NumPy, or Snowflake Arctic Embed XS via
  onnxruntime). Requires a downloaded model directory.
- ``hybrid`` (optional): Reciprocal Rank Fusion of raw FTS5 and dense.

Run::

    keyrag-compare --db data/keyrag.db --queries golden/queries.json
    keyrag-compare --db data/keyrag.db --queries golden/queries.json \\
        --model-dir ~/.cache/keyrag/arctic --dense-backend arctic
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenQuery, load_golden_queries
from keyrag.query import QueryConfig, QueryEngine

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def _fts_query(query: str, mode: str = "or") -> str | None:
    terms: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(query):
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            terms.append(lowered)
    if not terms:
        return None
    op = " AND " if mode == "and" else " OR "
    return op.join(f'"{term}"' for term in terms)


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
            "SELECT node_id, title_path, full_text FROM nodes"
            " WHERE searchable = 1 ORDER BY id"
        ).fetchall()
        self.node_ids = [str(row["node_id"]) for row in rows]
        texts = [
            f"{row['title_path'] or ''}\n{row['full_text'] or ''}"[:max_chars]
            for row in rows
        ]
        started = time.perf_counter()
        self.matrix = np.asarray(embedder.encode(texts), dtype=np.float32)
        self.build_ms = round((time.perf_counter() - started) * 1000.0, 1)
        self.dim = int(getattr(embedder, "dim", self.matrix.shape[1] if self.matrix.size else 0))

    def search(
        self, query: str, *, top_k: int = 5, limit: int | None = None
    ) -> list[str]:
        if not self.node_ids:
            return []
        # Call encode() rather than encode_one() so benchmark timing includes
        # actual query encoding (ArcticEmbedder caches encode_one queries).
        query_vector = self._np.asarray(
            self.embedder.encode([query])[0], dtype=self._np.float32
        )
        scores = self.matrix @ query_vector
        count = int(limit or top_k)
        if count >= len(scores):
            order = self._np.argsort(-scores)
        else:
            order = self._np.argpartition(-scores, count)[:count]
            order = order[self._np.argsort(-scores[order])]
        return [self.node_ids[int(index)] for index in order[:count]]


class HybridBaseline:
    """RRF fusion of raw FTS5 and dense rankings."""

    def __init__(
        self,
        fts: FTS5Baseline,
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


def evaluate_search_callable(
    queries: list[GoldenQuery],
    search_fn: Callable[[str], list[str]],
    *,
    top_k: int = 5,
    warmup: bool = True,
) -> dict[str, Any]:
    if warmup:
        for query in queries:
            search_fn(query.query)
    per_class: dict[str, dict[str, Any]] = {}
    all_wall: list[float] = []
    details: list[dict[str, Any]] = []
    total_start = time.perf_counter()
    for query in queries:
        start = time.perf_counter()
        hit_ids = search_fn(query.query)[:top_k]
        wall_ms = (time.perf_counter() - start) * 1000.0
        all_wall.append(wall_ms)
        recall = 1.0 if any(node_id in query.targets for node_id in hit_ids) else 0.0
        rank = next(
            (index + 1 for index, node_id in enumerate(hit_ids) if node_id in query.targets),
            None,
        )
        bucket = per_class.setdefault(
            query.query_class,
            {"n": 0, "recall_sum": 0.0, "mrr_sum": 0.0, "wall_ms": []},
        )
        bucket["n"] += 1
        bucket["recall_sum"] += recall
        bucket["mrr_sum"] += 1.0 / rank if rank else 0.0
        bucket["wall_ms"].append(wall_ms)
        details.append(
            {
                "id": query.qid,
                "class": query.query_class,
                "doc_id": query.doc_id,
                "query": query.query,
                "hit": bool(rank),
                "rank": rank,
                "wall_ms": round(wall_ms, 2),
                "top_hits": hit_ids[:3],
            }
        )
    recall_key = f"recall@{top_k}"
    by_class = {
        name: {
            "n": bucket["n"],
            recall_key: round(bucket["recall_sum"] / max(bucket["n"], 1), 4),
            "mrr": round(bucket["mrr_sum"] / max(bucket["n"], 1), 4),
            "wall_p50_ms": round(_percentile(bucket["wall_ms"], 50), 2),
            "wall_p95_ms": round(_percentile(bucket["wall_ms"], 95), 2),
        }
        for name, bucket in sorted(per_class.items())
    }
    total_n = sum(bucket["n"] for bucket in per_class.values())
    overall = {
        "n": total_n,
        recall_key: round(
            sum(bucket["recall_sum"] for bucket in per_class.values())
            / max(total_n, 1),
            4,
        ),
        "mrr": round(
            sum(bucket["mrr_sum"] for bucket in per_class.values()) / max(total_n, 1),
            4,
        ),
        "wall_p50_ms": round(_percentile(all_wall, 50), 2),
        "wall_p95_ms": round(_percentile(all_wall, 95), 2),
    }
    return {
        "queries": len(queries),
        "elapsed_ms_total": round((time.perf_counter() - total_start) * 1000.0, 1),
        "overall": overall,
        "by_class": by_class,
        "details": details,
    }


def evaluate_keyrag(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    warmup: bool = True,
    config: QueryConfig | None = None,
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
    )


def evaluate_fts5(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    mode: str = "or",
    warmup: bool = True,
) -> tuple[dict[str, Any], FTS5Baseline]:
    baseline = FTS5Baseline(db)
    report = evaluate_search_callable(
        queries,
        lambda query: baseline.search(query, top_k=top_k, mode=mode),
        top_k=top_k,
        warmup=warmup,
    )
    return report, baseline


def load_embedder(backend: str, model_dir: str | Path) -> Any:
    """Create a local embedder from a downloaded model directory."""
    resolved = backend
    if resolved == "auto":
        base = Path(model_dir).expanduser()
        if (base / "model.safetensors").is_file():
            resolved = "potion"
        elif (base / "onnx" / "model_int8.onnx").is_file():
            resolved = "arctic"
        else:
            raise RuntimeError(
                f"Could not detect a keyrag embedder model in {base}; "
                "expected model.safetensors (potion) or onnx/model_int8.onnx (arctic)"
            )
    if resolved == "potion":
        from keyrag.static_vectors import StaticEmbedder

        return StaticEmbedder(model_dir)
    if resolved == "arctic":
        from keyrag.arctic_vectors import ArcticEmbedder

        return ArcticEmbedder(model_dir)
    raise ValueError(f"Unknown dense backend: {backend}")


def download_embedder_model(backend: str, model_dir: str | Path) -> Path:
    if backend == "potion":
        from keyrag.static_vectors import download_static_model

        return download_static_model(model_dir)
    if backend == "arctic":
        from keyrag.arctic_vectors import download_arctic_model

        return download_arctic_model(model_dir)
    raise ValueError(f"Unknown dense backend: {backend}")


def run_comparison(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    fts_mode: str = "or",
    warmup: bool = True,
    embedder: Any | None = None,
    dense_backend: str = "",
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    results["keyrag"] = evaluate_keyrag(db, queries, top_k=top_k, warmup=warmup)
    fts_report, fts_baseline = evaluate_fts5(
        db, queries, top_k=top_k, mode=fts_mode, warmup=warmup
    )
    results["fts5"] = fts_report
    dense_info: dict[str, Any] | None = None
    try:
        if embedder is not None:
            dense = DenseBaseline(db, embedder)
            results["dense"] = evaluate_search_callable(
                queries,
                lambda query: dense.search(query, top_k=top_k),
                top_k=top_k,
                warmup=warmup,
            )
            hybrid = HybridBaseline(fts_baseline, dense)
            results["hybrid"] = evaluate_search_callable(
                queries,
                lambda query: hybrid.search(
                    query, top_k=top_k, mode=fts_mode
                ),
                top_k=top_k,
                warmup=warmup,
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
    report: dict[str, Any] = {
        "queries": len(queries),
        "top_k": top_k,
        "fts_mode": fts_mode,
        "nodes": fts_baseline.nodes,
        "results": results,
    }
    if dense_info is not None:
        report["dense_index"] = dense_info
    return report


def _print_summary(report: dict[str, Any]) -> None:
    top_k = report["top_k"]
    recall_key = f"recall@{top_k}"
    print(f"queries={report['queries']} nodes={report['nodes']} top_k={top_k}")
    for strategy, result in report["results"].items():
        overall = result["overall"]
        print(
            f"\n[{strategy}] {recall_key}={overall[recall_key]} "
            f"mrr={overall['mrr']} p50={overall['wall_p50_ms']}ms "
            f"p95={overall['wall_p95_ms']}ms"
        )
        for name, stats in result["by_class"].items():
            print(
                f"  {name:<12} {recall_key}={stats[recall_key]:<6} "
                f"mrr={stats['mrr']:<6} p95={stats['wall_p95_ms']}ms"
            )
    if "dense_index" in report:
        print(f"\ndense_index={json.dumps(report['dense_index'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare KeyRAG against raw SQLite FTS5 and optional dense/hybrid baselines"
    )
    parser.add_argument("--db", default="data/keyrag.db")
    parser.add_argument("--queries", default="golden/queries.json")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--fts-mode", choices=["or", "and"], default="or")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--model-dir",
        help="Local embedder directory for dense/hybrid baselines "
        "(potion static or Arctic Embed XS int8)",
    )
    parser.add_argument(
        "--dense-backend",
        choices=["auto", "potion", "arctic"],
        default="auto",
    )
    parser.add_argument(
        "--download-model",
        choices=["potion", "arctic"],
        help="Download the embedder model into --model-dir before benchmarking",
    )
    parser.add_argument("--out", help="Optional JSON report path")
    args = parser.parse_args(argv)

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

    db = KeyRAGDB(args.db)
    try:
        queries = load_golden_queries(args.queries)
        report = run_comparison(
            db,
            queries,
            top_k=args.top_k,
            fts_mode=args.fts_mode,
            warmup=not args.no_warmup,
            embedder=embedder,
            dense_backend=dense_backend,
        )
    finally:
        db.close()
    _print_summary(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
