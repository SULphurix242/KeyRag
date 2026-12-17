"""Synthetic-corpus benchmark: recall per query class + latency/CPU/Index size.

Run:  python -m keyrag.bench --db bench.db --docs 20 --nodes-per-doc 50
The synthetic generator labels targets exactly, so recall@5 is meaningful.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from keyrag.db import DocumentInput, ExactKeyInput, KeyRAGDB, NodeInput, make_node_id
from keyrag.query import QueryEngine

_TOPICS: dict[str, dict[str, Any]] = {
    "operating systems": {
        "terms": ["scheduling", "process", "memory", "kernel", "thread", "deadlock", "paging"],
        "entity_prefix": "CVE-2024",
        "rephrase": "how the OS decides which task runs next",
    },
    "databases": {
        "terms": ["transaction", "index", "query", "replication", "sharding", "isolation", "checkpoint"],
        "entity_prefix": "CVE-2023",
        "rephrase": "how data stays consistent across copies",
    },
    "computer networks": {
        "terms": ["routing", "packet", "congestion", "handshake", "bandwidth", "latency", "protocol"],
        "entity_prefix": "CVE-2022",
        "rephrase": "how messages find their way across the internet",
    },
    "information security": {
        "terms": ["exploit", "injection", "authentication", "malware", "sandbox", "fingerprint", "mitigation"],
        "entity_prefix": "CVE-2021",
        "rephrase": "ways attackers break into systems and how to stop them",
    },
}
_TOPIC_NAMES = list(_TOPICS)


@dataclass
class BenchQuery:
    query_class: str
    text: str
    targets: set[str]


@dataclass
class LeafSpec:
    doc_idx: int
    leaf_idx: int
    topic: str
    entity: str
    body_phrase: str
    node_id: str


def _synthetic_document(
    db: KeyRAGDB,
    doc_idx: int,
    nodes_per_doc: int,
    rng: random.Random,
    manifest: list[LeafSpec],
) -> None:
    topic = _TOPIC_NAMES[doc_idx % len(_TOPIC_NAMES)]
    spec = _TOPICS[topic]
    terms: list[str] = spec["terms"]
    doc_id = f"bench_{doc_idx:04d}"
    title = f"Synthetic {topic.title()} Volume {doc_idx}"
    nodes: list[NodeInput] = [
        NodeInput(
            temp_id="root",
            level=0,
            order_index=0,
            title=title,
            title_path=title,
            summary=f"Synthetic reference on {topic}.",
            searchable=False,
        )
    ]
    for leaf_idx in range(nodes_per_doc):
        global_index = doc_idx * nodes_per_doc + leaf_idx
        entity = f"{spec['entity_prefix']}-{1000 + global_index}"
        body_phrase = f"zebra{global_index}xquasar"
        heading = f"Part {leaf_idx + 1}"
        title_path = f"{title} > {topic.title()} > {heading}"
        sentence_terms = " ".join(rng.sample(terms, k=min(4, len(terms))))
        body = (
            f"This section of {topic} covers {sentence_terms} in practical detail. "
            f"The worked example references {entity} and the marker {body_phrase} "
            f"while discussing {terms[leaf_idx % len(terms)]} behaviour under load. "
            f"Operators should note the interaction between {terms[(leaf_idx + 1) % len(terms)]} "
            f"and {terms[(leaf_idx + 2) % len(terms)]} before applying changes in production. "
            f"Further analysis connects these mechanisms to reliability and failure handling."
        )
        nodes.append(
            NodeInput(
                temp_id=f"leaf{leaf_idx}",
                parent_temp_id="root",
                prev_temp_id=f"leaf{leaf_idx - 1}" if leaf_idx > 0 else None,
                next_temp_id=f"leaf{leaf_idx + 1}" if leaf_idx + 1 < nodes_per_doc else None,
                level=1,
                order_index=leaf_idx + 1,
                title=heading,
                title_path=title_path,
                summary=body.split(". ")[0] + ".",
                keys=[*terms, entity, body_phrase],
                full_text=body,
                page_start=leaf_idx + 1,
                page_end=leaf_idx + 1,
                searchable=True,
                exact_keys=[
                    ExactKeyInput(entity, "entity", 1.0),
                    ExactKeyInput(heading, "heading", 0.9),
                    ExactKeyInput(body_phrase, "term", 0.6),
                    *[ExactKeyInput(term, "term", 0.55) for term in terms],
                ],
            )
        )
        manifest.append(
            LeafSpec(
                doc_idx=doc_idx,
                leaf_idx=leaf_idx,
                topic=topic,
                entity=entity,
                body_phrase=body_phrase,
                node_id=make_node_id(doc_id, leaf_idx + 1),
            )
        )
    db.replace_document(
        DocumentInput(doc_id=doc_id, source_type="book", title=title, nodes=nodes)
    )


def build_synthetic_corpus(
    db: KeyRAGDB, *, docs: int, nodes_per_doc: int, seed: int = 42
) -> list[LeafSpec]:
    rng = random.Random(seed)
    db.clear_documents_with_prefix("bench_")
    manifest: list[LeafSpec] = []
    for doc_idx in range(docs):
        _synthetic_document(db, doc_idx, nodes_per_doc, rng, manifest)
    return manifest


def generate_queries(manifest: list[LeafSpec], *, per_class: int = 20) -> list[BenchQuery]:
    if not manifest:
        return []
    count = min(per_class, len(manifest))
    sampled = [manifest[(i * 37) % len(manifest)] for i in range(count)]
    queries: list[BenchQuery] = []
    for spec in sampled:
        queries.append(BenchQuery("exact_id", spec.entity, {spec.node_id}))
        queries.append(
            BenchQuery(
                "heading",
                f"Synthetic {spec.topic} Volume {spec.doc_idx} Part {spec.leaf_idx + 1}",
                {spec.node_id},
            )
        )
        queries.append(BenchQuery("body_phrase", spec.body_phrase, {spec.node_id}))
    # Typo: delete one letter from the unique body token (word-typo territory).
    for spec in sampled:
        mutated = spec.body_phrase[:1] + spec.body_phrase[2:]
        queries.append(BenchQuery("typo", mutated, {spec.node_id}))
    # Rephrase: one per topic present in the sample, targets = sample leaves of that topic.
    seen_topics: set[str] = set()
    for spec in sampled:
        if spec.topic in seen_topics:
            continue
        seen_topics.add(spec.topic)
        targets = {item.node_id for item in manifest if item.topic == spec.topic}
        queries.append(BenchQuery("rephrase", str(_TOPICS[spec.topic]["rephrase"]), targets))
    return queries


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[index]


def run_bench(
    db_path: str | Path,
    *,
    docs: int = 20,
    nodes_per_doc: int = 50,
    seed: int = 42,
    per_class: int = 20,
    warm: bool = True,
    cold: bool = False,
    top_k: int = 5,
    fresh: bool = False,
) -> dict[str, Any]:
    if fresh:
        # Rebuilding a large synthetic corpus by deleting rows through FTS
        # triggers is far slower than unlinking the bench file. Guarded to
        # filenames containing "bench" so a real corpus DB can't be wiped.
        if "bench" not in Path(db_path).name.casefold():
            raise ValueError("--fresh requires a bench-named DB file")
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    db = KeyRAGDB(db_path)
    try:
        manifest = build_synthetic_corpus(db, docs=docs, nodes_per_doc=nodes_per_doc, seed=seed)
        queries = generate_queries(manifest, per_class=per_class)
        engine = QueryEngine(db)
        if warm and not cold:
            for query in queries:
                engine.search(query.text, top_k=top_k, assemble=False)
        classes: dict[str, dict[str, Any]] = {}
        total_cpu = 0.0
        for bench_query in queries:
            active_engine = QueryEngine(KeyRAGDB(db_path)) if cold else engine
            cpu_start = time.process_time()
            wall_start = time.perf_counter()
            result = active_engine.search(bench_query.text, top_k=top_k, assemble=False)
            wall_ms = (time.perf_counter() - wall_start) * 1000.0
            cpu_ms = (time.process_time() - cpu_start) * 1000.0
            total_cpu += cpu_ms
            hit_ids = [hit.node_id for hit in result.hits]
            recall = 1.0 if any(node_id in bench_query.targets for node_id in hit_ids) else 0.0
            mrr = 0.0
            for rank, node_id in enumerate(hit_ids, start=1):
                if node_id in bench_query.targets:
                    mrr = 1.0 / rank
                    break
            bucket = classes.setdefault(
                bench_query.query_class,
                {"n": 0, "recall_sum": 0.0, "mrr_sum": 0.0, "wall_ms": [], "cpu_ms": []},
            )
            bucket["n"] += 1
            bucket["recall_sum"] += recall
            bucket["mrr_sum"] += mrr
            bucket["wall_ms"].append(wall_ms)
            bucket["cpu_ms"].append(cpu_ms)
            if cold:
                active_engine.db.close()
        summary: dict[str, Any] = {}
        for name, bucket in sorted(classes.items()):
            summary[name] = {
                "n": bucket["n"],
                "recall@5": round(bucket["recall_sum"] / max(bucket["n"], 1), 4),
                "mrr": round(bucket["mrr_sum"] / max(bucket["n"], 1), 4),
                "wall_p50_ms": round(_percentile(bucket["wall_ms"], 50), 3),
                "wall_p95_ms": round(_percentile(bucket["wall_ms"], 95), 3),
                "cpu_p50_ms": round(_percentile(bucket["cpu_ms"], 50), 3),
                "cpu_p95_ms": round(_percentile(bucket["cpu_ms"], 95), 3),
            }
        all_wall = [ms for bucket in classes.values() for ms in bucket["wall_ms"]]
        return {
            "config": {
                "docs": docs,
                "nodes_per_doc": nodes_per_doc,
                "target_nodes": docs * nodes_per_doc,
                "seed": seed,
                "warm": warm,
                "cold_connection_per_query": cold,
                "top_k": top_k,
            },
            "db_stats": db.stats(),
            "overall": {
                "queries": len(queries),
                "wall_p50_ms": round(_percentile(all_wall, 50), 3),
                "wall_p95_ms": round(_percentile(all_wall, 95), 3),
                "cpu_total_ms": round(total_cpu, 1),
                "cpu_mean_ms_per_query": round(total_cpu / max(len(queries), 1), 3),
                "wall_mean_ms": round(statistics.mean(all_wall), 3) if all_wall else 0.0,
            },
            "by_class": summary,
        }
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KeyRAG synthetic benchmark")
    parser.add_argument("--db", default="bench.db", help="SQLite path (created if missing)")
    parser.add_argument("--docs", type=int, default=20)
    parser.add_argument("--nodes-per-doc", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cold", action="store_true", help="Fresh DB connection per query")
    parser.add_argument("--fresh", action="store_true", help="Unlink existing bench DB file first")
    parser.add_argument("--no-warm", action="store_true", help="Skip warmup pass")
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args(argv)

    report = run_bench(
        args.db,
        docs=args.docs,
        nodes_per_doc=args.nodes_per_doc,
        seed=args.seed,
        per_class=args.per_class,
        warm=not args.no_warm,
        cold=args.cold,
        top_k=args.top_k,
        fresh=args.fresh,
    )
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
