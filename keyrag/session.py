"""Reading-session CPU measurement (investigation #1).

Simulates a user reading between queries: think-time sleeps are idle wall
time with the DB open and engine loaded. CPU is measured with
``time.process_time()`` (all threads in this process), reported both as
core-equivalents (100% = one core busy) and as a share of total system
capacity (Task Manager style: 100% = every logical CPU busy).

The LLM itself is excluded by design — on the target setup generation is
GPU-hosted/BYOK, so local CPU is retrieval only.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenQuery, load_golden_queries
from keyrag.query import QueryConfig, QueryEngine


def measure_reading_session(
    db: KeyRAGDB,
    queries: list[GoldenQuery],
    *,
    think_seconds: float = 2.0,
    rounds: int = 1,
    top_k: int = 5,
    token_budget: int = 2500,
    idle_probe_seconds: float = 5.0,
    engine_config: QueryConfig | None = None,
) -> dict[str, Any]:
    engine = QueryEngine(db, engine_config)
    cores = os.cpu_count() or 1

    # Warm caches (first-touch page faults are not steady-state session cost).
    if queries:
        engine.search(queries[0].query, top_k=top_k, token_budget=token_budget, assemble=True)

    idle_cpu_start = time.process_time()
    idle_wall_start = time.perf_counter()
    time.sleep(max(idle_probe_seconds, 0.0))
    idle_cpu = time.process_time() - idle_cpu_start
    idle_wall = time.perf_counter() - idle_wall_start

    total_queries = 0
    hits_found = 0
    query_wall_ms: list[float] = []
    query_cpu_ms: list[float] = []
    wall_start = time.perf_counter()
    cpu_start = time.process_time()
    for _ in range(max(rounds, 1)):
        for query in queries:
            if think_seconds > 0:
                time.sleep(think_seconds)
            q_cpu_start = time.process_time()
            q_wall_start = time.perf_counter()
            result = engine.search(
                query.query, top_k=top_k, token_budget=token_budget, assemble=True
            )
            query_wall_ms.append((time.perf_counter() - q_wall_start) * 1000.0)
            query_cpu_ms.append((time.process_time() - q_cpu_start) * 1000.0)
            total_queries += 1
            if result.hits:
                hits_found += 1
    wall = time.perf_counter() - wall_start
    cpu = time.process_time() - cpu_start

    def pct_of_system(cpu_seconds: float, wall_seconds: float) -> float:
        if wall_seconds <= 0:
            return 0.0
        return 100.0 * cpu_seconds / (wall_seconds * cores)

    return {
        "queries": total_queries,
        "queries_with_hits": hits_found,
        "think_seconds_per_query": think_seconds,
        "rounds": rounds,
        "wall_seconds": round(wall, 3),
        "cpu_seconds": round(cpu, 4),
        "cpu_percent_of_system": round(pct_of_system(cpu, wall), 4),
        "cpu_percent_one_core_equivalent": round(100.0 * cpu / wall, 3) if wall > 0 else 0.0,
        "logical_cpus": cores,
        "idle_probe": {
            "wall_seconds": round(idle_wall, 3),
            "cpu_seconds": round(idle_cpu, 4),
            "cpu_percent_of_system": round(pct_of_system(idle_cpu, idle_wall), 4),
        },
        "per_query_wall_ms_mean": round(sum(query_wall_ms) / max(len(query_wall_ms), 1), 2),
        "per_query_cpu_ms_mean": round(sum(query_cpu_ms) / max(len(query_cpu_ms), 1), 2),
        "per_query_cpu_ms_max": round(max(query_cpu_ms), 2) if query_cpu_ms else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KeyRAG reading-session CPU measurement")
    parser.add_argument("--db", default="data/keyrag.db")
    parser.add_argument("--queries", default="golden/queries.json")
    parser.add_argument("--think-seconds", type=float, default=2.0)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--idle-probe-seconds", type=float, default=5.0)
    parser.add_argument("--out", help="Optional JSON output path")
    args = parser.parse_args(argv)

    db = KeyRAGDB(args.db)
    try:
        queries = load_golden_queries(args.queries, db)
        report = measure_reading_session(
            db,
            queries,
            think_seconds=args.think_seconds,
            rounds=args.rounds,
            top_k=args.top_k,
            idle_probe_seconds=args.idle_probe_seconds,
        )
    finally:
        db.close()
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
