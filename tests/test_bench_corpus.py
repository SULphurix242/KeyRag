import json

import pytest

from keyrag.bench_corpus import build_corpus, file_sha256


def _write_manifest(tmp_path, source, sha=None):
    manifest = {
        "version": 1,
        "documents": [
            {
                "doc_id": "demo",
                "title": "Demo",
                "source_type": "web",
                "url": source.as_uri(),
                "filename": source.name,
                "sha256": sha or file_sha256(source),
                "split": "dev",
                "license": "test",
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_build_corpus_is_deterministic(tmp_path):
    source = tmp_path / "demo.txt"
    source.write_text(
        "Scheduling\n\nThe MLFQ scheduler uses quantum timers and bursts.\n",
        encoding="utf-8",
    )
    manifest = _write_manifest(tmp_path, source)

    first = build_corpus(manifest, tmp_path / "one")
    second = build_corpus(manifest, tmp_path / "two")

    assert first["db_sha256"] == second["db_sha256"]
    assert first["stats"]["documents"] == 1
    assert first["documents"][0]["split"] == "dev"
    saved = json.loads(
        (tmp_path / "one" / "build_manifest.json").read_text(encoding="utf-8")
    )
    assert saved["db_sha256"] == first["db_sha256"]


def test_build_corpus_rejects_hash_mismatch(tmp_path):
    source = tmp_path / "demo.txt"
    source.write_text("hello world\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path, source, sha="0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        build_corpus(manifest, tmp_path / "cache")
