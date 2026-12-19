#!/usr/bin/env python3
"""Download, verify, and ingest the pinned public KeyRAG benchmark corpus.

Usage::

    python scripts/build_bench_corpus.py
    python scripts/build_bench_corpus.py --cache-dir /tmp/keyrag-bench
    python scripts/build_bench_corpus.py --skip-pdf  # core install only

PDF ingestion needs the optional extra: ``pip install "keyrag[pdf]"``.
Raw downloads, keyrag.db, and build_manifest.json are cache artifacts; the
committed benchmarks/corpus_manifest.json + benchmarks/queries.json reproduce
the benchmark from a clean checkout.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from keyrag.bench_corpus import DEFAULT_MANIFEST, build_corpus  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--cache-dir",
        default=str(REPO_ROOT / "benchmarks" / "corpus"),
        help="Directory for raw downloads, keyrag.db, and build_manifest.json",
    )
    parser.add_argument("--refresh", action="store_true", help="Re-download sources")
    parser.add_argument(
        "--skip-pdf",
        action="store_true",
        help="Skip PDF sources (useful without the optional pdf extra)",
    )
    parser.add_argument("--no-keep-raw", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = build_corpus(
            Path(args.manifest),
            Path(args.cache_dir),
            refresh=args.refresh,
            skip_pdf=args.skip_pdf,
            keep_raw=not args.no_keep_raw,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"db: {report['db_path']}")
    print(f"db_sha256: {report['db_sha256']}")
    print(
        f"documents={report['stats']['documents']} "
        f"nodes={report['stats']['nodes']} "
        f"searchable={report['stats']['searchable_nodes']}"
    )
    for doc in report["documents"]:
        print(
            f"  {doc['split']:<7} {doc['doc_id']:<12} "
            f"nodes={doc['nodes']:<4} searchable={doc['searchable_nodes']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
