"""Build the pinned public benchmark corpus (also exposed as a script)."""
from __future__ import annotations

import hashlib
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "benchmarks" / "corpus_manifest.json"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, target: Path, *, timeout: int = 60) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "keyrag-benchmark-builder/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp.replace(target)


def _ensure_source(doc: dict[str, Any], raw_dir: Path, *, refresh: bool = False) -> Path:
    target = raw_dir / doc["filename"]
    expected = str(doc["sha256"]).lower()
    if refresh or not target.is_file() or file_sha256(target) != expected:
        _download(str(doc["url"]), target)
    actual = file_sha256(target)
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {doc['filename']}: expected {expected}, got {actual}. "
            "The upstream file may have changed; pin a new URL/hash explicitly."
        )
    return target


def build_corpus(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    cache_dir: str | Path = REPO_ROOT / "benchmarks" / "corpus",
    *,
    refresh: bool = False,
    skip_pdf: bool = False,
    keep_raw: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cache_dir = Path(cache_dir).expanduser().resolve()
    raw_dir = cache_dir / "raw"
    db_path = cache_dir / "keyrag.db"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    for suffix in ("-wal", "-shm"):
        side = Path(str(db_path) + suffix)
        if side.exists():
            side.unlink()

    docs_out: list[dict[str, Any]] = []
    with KeyRAGDB(db_path) as db:
        for doc in manifest["documents"]:
            if skip_pdf and str(doc["filename"]).lower().endswith(".pdf"):
                continue
            try:
                source = _ensure_source(doc, raw_dir, refresh=refresh)
            except Exception as exc:
                raise RuntimeError(
                    f"{doc['doc_id']}: {exc}"
                ) from exc
            result = ingest_file(
                db,
                source,
                doc_id=doc["doc_id"],
                source_type=doc.get("source_type"),
                title=doc["title"],
                detect_formulae=False,
            )
            # Normalize machine-specific path and wall-clock timestamps so a
            # clean rebuild from the pinned sources has a stable database hash.
            db.conn.execute(
                "UPDATE documents SET source_ref = ?, source_mtime = 0,"
                " created_at = ?, updated_at = ?"
                " WHERE doc_id = ?",
                (
                    doc["url"],
                    "2026-01-01T00:00:00Z",
                    "2026-01-01T00:00:00Z",
                    doc["doc_id"],
                ),
            )
            db.conn.commit()
            node_count = int(
                db.conn.execute(
                    "SELECT COUNT(*) FROM nodes n JOIN documents d ON d.doc_pk = n.doc_pk"
                    " WHERE d.doc_id = ?",
                    (doc["doc_id"],),
                ).fetchone()[0]
            )
            searchable = int(
                db.conn.execute(
                    "SELECT COUNT(*) FROM nodes n JOIN documents d ON d.doc_pk = n.doc_pk"
                    " WHERE d.doc_id = ? AND n.searchable = 1",
                    (doc["doc_id"],),
                ).fetchone()[0]
            )
            docs_out.append(
                {
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "url": doc["url"],
                    "filename": doc["filename"],
                    "sha256": doc["sha256"],
                    "split": doc.get("split", "dev"),
                    "license": doc.get("license", ""),
                    "source_path": str(source),
                    "nodes": node_count,
                    "searchable_nodes": searchable,
                    "result": {
                        k: result[k]
                        for k in ("doc_id", "title", "nodes", "searchable_nodes")
                        if k in result
                    },
                }
            )
        stats = db.stats()
        db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    output = {
        "corpus_version": manifest.get("version", 1),
        "manifest": str(manifest_path),
        "db_path": str(db_path),
        "db_sha256": file_sha256(db_path),
        "stats": stats,
        "documents": docs_out,
    }
    (cache_dir / "build_manifest.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    if not keep_raw:
        shutil.rmtree(raw_dir, ignore_errors=True)
    return output
