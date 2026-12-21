"""Incremental directory sync CLI (`keyrag sync`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from keyrag.db import KeyRAGDB
from keyrag.ingest import sync_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="keyrag sync",
        description="Synchronize a directory of documents into a KeyRAG database.",
    )
    parser.add_argument("--db", default="data/keyrag.db", help="SQLite database path")
    parser.add_argument("root", nargs="?", help="Directory to synchronize")
    parser.add_argument("--root", dest="root_option", help="Directory to synchronize")
    parser.add_argument("--no-delete", action="store_true", help="Keep documents whose files disappeared")
    parser.add_argument("--no-recursive", action="store_true", help="Only synchronize files directly under ROOT")
    parser.add_argument("--dry-run", action="store_true", help="Report actions without changing the database")
    parser.add_argument("--no-formulae", action="store_true", help="Disable PDF formula-crop detection")
    parser.add_argument(
        "--ocr",
        default="off",
        choices=["off", "auto", "tesseract", "rapidocr"],
        help="OCR provider for PDF pages without a usable text layer",
    )
    args = parser.parse_args(argv)
    root = args.root_option or args.root
    if not root:
        parser.error("ROOT is required")
    try:
        with KeyRAGDB(args.db) as db:
            result = sync_dir(
                db,
                Path(root),
                recursive=not args.no_recursive,
                delete_removed=not args.no_delete,
                dry_run=args.dry_run,
                detect_formulae=not args.no_formulae,
                ocr_provider=None if args.ocr == "off" else args.ocr,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
