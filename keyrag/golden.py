"""Real-corpus golden set: build queries from a KeyRAG DB and evaluate recall.

Targets are computed from the indexed corpus itself (section membership via
title_path, exact-key membership via node_keys, body membership via FTS), so
the golden set stays valid as long as section titles are stable. Handwritten
rephrase queries map a section to a paraphrase a user might actually type.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from keyrag.db import KeyRAGDB
from keyrag.query import QueryConfig, QueryEngine

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9']+")


@dataclass
class GoldenSpec:
    doc_id: str
    section: str  # substring matched against nodes.title_path
    rephrase: str


DEFAULT_SPECS: list[GoldenSpec] = [
    GoldenSpec("bash_scripting", "Bash Variables", "how to store values and assign data in shell scripts"),
    GoldenSpec("bash_scripting", "Bash Loops", "using for and while to repeat commands in bash"),
    GoldenSpec("bash_scripting", "Bash Hello World", "writing your first bash program and printing output"),
    GoldenSpec("quantum_parallelism", "5.1 Quantum Fourier Transform", "quantum algorithm using the discrete Fourier transform on qubits"),
    GoldenSpec("quantum_parallelism", "6.1 Reconsidering Amdahl's Law for Quantum Computing", "classical limit on speedup from parallel processing"),
    GoldenSpec("quantum_parallelism", "2 The Concept of Quantum Parallelism", "multiple computational paths explored simultaneously by quantum systems"),
    GoldenSpec("maths_textbook", "1.2 Leibnitz's Theorem", "formula for the nth derivative of a product of two functions"),
    GoldenSpec("maths_textbook", "1.4 Partial Differential Coefficients", "successive partial derivatives of a function of two variables"),
    GoldenSpec("maths_textbook", "1.1 nth Derivative of Some Elementary Functions", "repeated differentiation of elementary functions like polynomials and exponentials"),
]


@dataclass
class GoldenQuery:
    qid: str
    doc_id: str
    query_class: str
    query: str
    targets: list[str]
    section: str = ""
    notes: str = ""
    split: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.qid,
            "doc_id": self.doc_id,
            "class": self.query_class,
            "query": self.query,
            "targets": self.targets,
            "section": self.section,
            "notes": self.notes,
            "split": self.split,
        }


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")
    return slug[:60] or "section"


def _section_nodes(db: KeyRAGDB, doc_id: str, section: str) -> list[dict[str, Any]]:
    rows = db.conn.execute(
        "SELECT n.id, n.node_id, n.title_path, n.full_text FROM nodes n"
        " JOIN documents d ON d.doc_pk = n.doc_pk"
        " WHERE d.doc_id = ? AND n.searchable = 1 AND n.title_path LIKE ?"
        " ORDER BY n.order_index",
        (doc_id, f"%{section}%"),
    ).fetchall()
    return [dict(row) for row in rows]


def _body_phrase(text: str, db: KeyRAGDB | None = None) -> str | None:
    """Pick the rarest 4-word window in the node's body.

    Rarity is scored by body_fts document frequency (build-time only), so
    the phrase is a genuinely distinctive body query rather than generic
    English that matches everywhere.
    """
    import math

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
        if len(s.split()) >= 8
    ]
    if not sentences:
        return None
    candidates: list[str] = []
    for sentence in sentences:
        words = _WORD_RE.findall(sentence)
        for start in range(0, max(0, len(words) - 3)):
            window = words[start : start + 4]
            if sum(1 for w in window if len(w) >= 4) >= 3:
                candidates.append(" ".join(window))
    if not candidates:
        return None
    if db is None:
        return candidates[len(candidates) // 2]

    total = max(
        int(db.conn.execute("SELECT COUNT(*) FROM nodes WHERE searchable = 1").fetchone()[0]),
        1,
    )
    df_cache: dict[str, int] = {}

    def rarity(phrase: str) -> float:
        score = 0.0
        for word in set(phrase.casefold().split()):
            if word not in df_cache:
                try:
                    df_cache[word] = int(
                        db.conn.execute(
                            "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH ?",
                            (f'"{word}"',),
                        ).fetchone()[0]
                    )
                except Exception:
                    df_cache[word] = total
            score += math.log((total + 1) / (df_cache[word] + 1))
        return score

    return max(candidates, key=rarity)


def _rare_key_query(db: KeyRAGDB, doc_id: str, section: str) -> tuple[str, list[str]] | None:
    row = db.conn.execute(
        "SELECT k.key_display, k.key_raw_lower, COUNT(DISTINCT k.node_pk) AS df"
        " FROM node_keys k JOIN nodes n ON n.id = k.node_pk"
        " JOIN documents d ON d.doc_pk = n.doc_pk"
        " WHERE d.doc_id = ? AND n.searchable = 1 AND n.title_path LIKE ?"
        " GROUP BY k.key_raw_lower ORDER BY df ASC, MAX(k.weight) DESC LIMIT 1",
        (doc_id, f"%{section}%"),
    ).fetchone()
    if row is None:
        return None
    display, raw_lower = str(row[0]), str(row[1])
    targets = [
        str(r[0])
        for r in db.conn.execute(
            "SELECT DISTINCT n.node_id FROM node_keys k JOIN nodes n ON n.id = k.node_pk"
            " JOIN documents d ON d.doc_pk = n.doc_pk"
            " WHERE d.doc_id = ? AND k.key_raw_lower = ? ORDER BY n.node_id",
            (doc_id, raw_lower),
        ).fetchall()
    ]
    return display, targets


def _typo_query(db: KeyRAGDB, doc_id: str, node: dict[str, Any]) -> tuple[str, list[str]] | None:
    words = {w.lower() for w in _WORD_RE.findall(node["full_text"]) if len(w) >= 8 and w.isalpha()}
    if not words:
        return None
    best: tuple[int, str] | None = None
    for word in sorted(words)[:40]:
        try:
            df = int(
                db.conn.execute(
                    "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH ?", (f'"{word}"',)
                ).fetchone()[0]
            )
        except Exception:
            df = 10**9
        candidate = (df, -(len(word)), word)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None
    _, _, word = best[0], best[1], best[2]
    midpoint = len(word) // 2
    mutated = word[:midpoint] + word[midpoint + 1 :]
    targets = [
        str(r[0])
        for r in db.conn.execute(
            "SELECT n.node_id FROM body_fts JOIN nodes n ON n.id = body_fts.rowid"
            " JOIN documents d ON d.doc_pk = n.doc_pk"
            " WHERE body_fts MATCH ? AND d.doc_id = ? ORDER BY n.node_id",
            (f'"{word}"', doc_id),
        ).fetchall()
    ]
    if not targets:
        targets = [str(node["node_id"])]
    return mutated, targets


def build_golden_queries(
    db: KeyRAGDB, specs: list[GoldenSpec] | None = None
) -> tuple[list[GoldenQuery], list[str]]:
    queries: list[GoldenQuery] = []
    skipped: list[str] = []
    for spec in specs or DEFAULT_SPECS:
        nodes = _section_nodes(db, spec.doc_id, spec.section)
        if not nodes:
            skipped.append(f"{spec.doc_id}:{spec.section} (no searchable nodes)")
            continue
        slug = _slug(spec.section)
        section_targets = sorted(str(n["node_id"]) for n in nodes)

        def add(query_class: str, text: str, targets: list[str], notes: str = "") -> None:
            if text and targets:
                queries.append(
                    GoldenQuery(
                        qid=f"{spec.doc_id}:{slug}:{query_class}",
                        doc_id=spec.doc_id,
                        query_class=query_class,
                        query=text,
                        targets=sorted(targets),
                        section=spec.section,
                        notes=notes,
                    )
                )

        add("heading", spec.section, section_targets)
        add("rephrase", spec.rephrase, section_targets, notes="handwritten paraphrase")

        rare = _rare_key_query(db, spec.doc_id, spec.section)
        if rare:
            add("exact_id", rare[0], rare[1], notes="rarest indexed key in section")

        long_nodes = [n for n in nodes if len(n["full_text"] or "") >= 400]
        phrase_node = long_nodes[len(long_nodes) // 2] if long_nodes else nodes[0]
        phrase = _body_phrase(str(phrase_node["full_text"] or ""), db)
        if phrase and phrase.casefold() not in str(phrase_node["title_path"]).casefold():
            add("body_phrase", phrase, [str(phrase_node["node_id"])], notes="mid-body phrase, not in title")

        typo = _typo_query(db, spec.doc_id, phrase_node)
        if typo:
            add("typo", typo[0], typo[1], notes="one-letter deletion of rare long word")
    return queries, skipped


def _resolve_section_targets(
    db: KeyRAGDB, doc_id: str, sections: list[str]
) -> list[str]:
    targets: set[str] = set()
    for section in sections:
        escaped = section.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = db.conn.execute(
            "SELECT n.node_id FROM nodes n JOIN documents d ON d.doc_pk = n.doc_pk"
            " WHERE d.doc_id = ? AND n.searchable = 1"
            " AND n.title_path LIKE ? ESCAPE '\\'"
            " ORDER BY n.order_index",
            (doc_id, f"%{escaped}%"),
        ).fetchall()
        targets.update(str(row[0]) for row in rows)
    return sorted(targets)


def load_golden_queries(
    path: str | Path, db: KeyRAGDB | None = None
) -> list[GoldenQuery]:
    """Load golden/benchmark queries from JSON.

    Accepts either a bare list (legacy golden format) or an object with a
    ``queries`` list. Benchmark queries may specify ``target_section`` /
    ``target_sections`` anchors instead of explicit node IDs; those require
    ``db`` so targets can be resolved against the indexed corpus.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("queries", []) if isinstance(data, dict) else data
    queries: list[GoldenQuery] = []
    for item in items:
        targets = [str(t) for t in item.get("targets", [])]
        section = str(item.get("section", ""))
        if not targets:
            sections: list[str] = []
            if item.get("target_section"):
                sections.append(str(item["target_section"]))
            sections.extend(str(s) for s in item.get("target_sections", []) or [])
            if not sections:
                raise ValueError(f"Query {item.get('id')!r} has no targets or target_section")
            if db is None:
                raise ValueError(
                    f"Query {item.get('id')!r} uses target_section and needs a database"
                )
            doc_id = str(item.get("doc_id", ""))
            targets = _resolve_section_targets(db, doc_id, sections)
            if not targets:
                raise ValueError(
                    f"Query {item.get('id')!r}: target_section {sections!r} matched"
                    f" no searchable nodes in doc {doc_id!r}"
                )
            section = section or sections[0]
        queries.append(
            GoldenQuery(
                qid=str(item["id"]),
                doc_id=str(item.get("doc_id", "")),
                query_class=str(item["class"]),
                query=str(item["query"]),
                targets=targets,
                section=section,
                notes=str(item.get("notes", "")),
                split=str(item.get("split", "")),
            )
        )
    return queries


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def run_golden(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    top_k: int = 5,
    warmup: bool = True,
    engine_config: QueryConfig | None = None,
) -> dict[str, Any]:
    engine = QueryEngine(db, engine_config)
    if warmup:
        for query in queries:
            engine.search(query.query, top_k=top_k, assemble=False)
    per_class: dict[str, dict[str, Any]] = {}
    details: list[dict[str, Any]] = []
    total_start = time.perf_counter()
    for query in queries:
        start = time.perf_counter()
        result = engine.search(query.query, top_k=top_k, assemble=False)
        wall_ms = (time.perf_counter() - start) * 1000.0
        hit_ids = [hit.node_id for hit in result.hits]
        recall = 1.0 if any(node_id in query.targets for node_id in hit_ids) else 0.0
        rank = next(
            (i + 1 for i, node_id in enumerate(hit_ids) if node_id in query.targets),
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
                "tier": result.tier_reached,
                "top_hits": hit_ids[:3],
            }
        )
    by_class = {
        name: {
            "n": bucket["n"],
            "recall@5": round(bucket["recall_sum"] / max(bucket["n"], 1), 4),
            "mrr": round(bucket["mrr_sum"] / max(bucket["n"], 1), 4),
            "wall_p50_ms": round(_percentile(bucket["wall_ms"], 50), 2),
            "wall_p95_ms": round(_percentile(bucket["wall_ms"], 95), 2),
        }
        for name, bucket in sorted(per_class.items())
    }
    all_wall = [ms for bucket in per_class.values() for ms in bucket["wall_ms"]]
    return {
        "queries": len(queries),
        "elapsed_ms_total": round((time.perf_counter() - total_start) * 1000.0, 1),
        "overall": {
            "wall_p50_ms": round(_percentile(all_wall, 50), 2),
            "wall_p95_ms": round(_percentile(all_wall, 95), 2),
        },
        "by_class": by_class,
        "details": details,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KeyRAG real-corpus golden set")
    parser.add_argument("--db", default="data/keyrag.db")
    parser.add_argument("--queries", default="golden/queries.json")
    parser.add_argument("--build", action="store_true", help="Build queries.json from the DB")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--static-model-dir",
        help="Potion static model dir; enables static-vector widening source",
    )
    parser.add_argument("--rebuild-static", action="store_true", help="Force static index rebuild")
    parser.add_argument(
        "--arctic-model-dir",
        help="Arctic Embed XS model dir; enables contextual widening source",
    )
    parser.add_argument("--arctic-weight", type=float, default=0.5)
    parser.add_argument("--rebuild-arctic", action="store_true", help="Force Arctic index rebuild")
    parser.add_argument("--out", help="Optional JSON report path")
    args = parser.parse_args(argv)

    db = KeyRAGDB(args.db)
    try:
        if args.build:
            queries, skipped = build_golden_queries(db)
            out_path = Path(args.queries)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps([q.to_dict() for q in queries], indent=2), encoding="utf-8"
            )
            print(f"built {len(queries)} queries -> {out_path}")
            for item in skipped:
                print(f"skipped: {item}")
            report: dict[str, Any] = {"built": len(queries), "skipped": skipped}
        else:
            queries = load_golden_queries(args.queries, db)
            config_kwargs: dict[str, Any] = {}
            static_info = None
            if args.static_model_dir:
                from keyrag.static_vectors import StaticEmbedder, StaticVectorIndex

                embedder = StaticEmbedder(args.static_model_dir)
                index = StaticVectorIndex.load_or_build(
                    db, embedder, args.db, force=args.rebuild_static
                )
                config_kwargs["static_index"] = index
                static_info = {"vectors": len(index.node_pks), "dim": embedder.dim}
            if args.arctic_model_dir:
                from keyrag.arctic_vectors import ArcticEmbedder
                from keyrag.static_vectors import StaticVectorIndex

                arctic_embedder = ArcticEmbedder(args.arctic_model_dir)
                arctic_index = StaticVectorIndex.load_or_build(
                    db,
                    arctic_embedder,
                    args.db,
                    force=args.rebuild_arctic,
                    kind="arctic",
                )
                config_kwargs["arctic_index"] = arctic_index
                config_kwargs["arctic_weight"] = float(args.arctic_weight)
                static_info = {
                    **(static_info or {}),
                    "arctic_vectors": len(arctic_index.node_pks),
                    "arctic_dim": arctic_embedder.dim,
                    "arctic_weight": float(args.arctic_weight),
                }
            engine_config = QueryConfig(**config_kwargs) if config_kwargs else None
            report = run_golden(
                db,
                queries,
                top_k=args.top_k,
                warmup=not args.no_warmup,
                engine_config=engine_config,
            )
            if static_info is not None:
                report["static"] = static_info
            print(json.dumps({k: report[k] for k in ('queries', 'overall', 'by_class')}, indent=2))
            failures = [d for d in report["details"] if not d["hit"]]
            if failures:
                print(f"\n{len(failures)} misses:")
                for failure in failures:
                    print(f"  [{failure['class']}] {failure['query']!r} top={failure['top_hits']}")
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
