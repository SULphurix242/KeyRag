from keyrag.db import DocumentInput, ExactKeyInput, KeyRAGDB, NodeInput


def _doc(doc_id: str, body: str, *, summary: str = "Scheduling summary.") -> DocumentInput:
    return DocumentInput(
        doc_id=doc_id,
        source_type="book",
        title="Operating Systems",
        nodes=[
            NodeInput(
                temp_id="root",
                level=0,
                order_index=0,
                title="Operating Systems",
                title_path="Operating Systems",
                summary="Operating Systems",
                searchable=False,
            ),
            NodeInput(
                temp_id="leaf0",
                parent_temp_id="root",
                level=1,
                order_index=1,
                title="Scheduling",
                title_path="Operating Systems > Scheduling",
                summary=summary,
                keys=["scheduling", "mlfq"],
                full_text=body,
                page_start=42,
                page_end=42,
                searchable=True,
                exact_keys=[ExactKeyInput("CVE-2024-1234", "entity", 1.0)],
            ),
        ],
    )


def test_schema_and_fts_sync(tmp_path):
    db = KeyRAGDB(tmp_path / "test.db")
    try:
        assert db.conn.execute("PRAGMA user_version").fetchone()[0] == 4
        db.replace_document(_doc("osbook", "MLFQ scheduling references CVE-2024-1234 in detail."))
        meta_hits = db.conn.execute(
            "SELECT COUNT(*) FROM meta_fts WHERE meta_fts MATCH ?", ('"scheduling"',)
        ).fetchone()[0]
        body_hits = db.conn.execute(
            "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH ?", ('"mlfq"',)
        ).fetchone()[0]
        field_hits = db.conn.execute(
            "SELECT COUNT(*) FROM field_fts WHERE field_fts MATCH ?", ('"scheduling"',)
        ).fetchone()[0]
        assert meta_hits == 1
        assert body_hits == 1
        assert field_hits == 1
        assert db.integrity_check()["meta_fts"] == "ok"
        assert db.integrity_check()["body_fts"] == "ok"
        assert db.integrity_check()["field_fts"] == "ok"
        stats = db.stats()
        assert stats["documents"] == 1
        assert stats["searchable_nodes"] == 1
        assert stats["node_keys"] >= 2  # auto node_id + CVE
    finally:
        db.close()


def test_replace_document_removes_stale_nodes(tmp_path):
    db = KeyRAGDB(tmp_path / "replace.db")
    try:
        db.replace_document(_doc("osbook", "Oldtextonly appears here."))
        db.replace_document(_doc("osbook", "Newtextonly appears here."))
        old = db.conn.execute(
            "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH ?", ('"oldtextonly"',)
        ).fetchone()[0]
        new = db.conn.execute(
            "SELECT COUNT(*) FROM body_fts WHERE body_fts MATCH ?", ('"newtextonly"',)
        ).fetchone()[0]
        assert old == 0
        assert new == 1
        assert db.stats()["searchable_nodes"] == 1
        version = db.conn.execute(
            "SELECT version FROM documents WHERE doc_id = 'osbook'"
        ).fetchone()[0]
        assert version == 2
    finally:
        db.close()


def test_migrate_v2_to_v4_rebuilds_field_fts_and_vocab(tmp_path):
    path = tmp_path / "old.db"
    db = KeyRAGDB(path)
    db.replace_document(
        _doc("osbook", "MLFQ scheduling references CVE-2024-1234 in detail.")
    )
    for name in (
        "nodes_field_ai",
        "nodes_field_ad",
        "nodes_field_au",
        "nodes_field_au_to_searchable",
        "nodes_field_au_from_searchable",
    ):
        db.conn.execute(f"DROP TRIGGER IF EXISTS {name}")
    db.conn.execute("DROP TABLE IF EXISTS meta_vocab")
    db.conn.execute("DROP TABLE IF EXISTS field_fts")
    for column in ("source_mtime", "source_size", "source_hash", "extraction_flags"):
        db.conn.execute(f"ALTER TABLE documents DROP COLUMN {column}")
    db.conn.execute("ALTER TABLE nodes DROP COLUMN extraction_flags")
    db.conn.execute("PRAGMA user_version = 2")
    db.conn.commit()
    db.close()

    migrated = KeyRAGDB(path)
    try:
        assert migrated.conn.execute("PRAGMA user_version").fetchone()[0] == 4
        field_hits = migrated.conn.execute(
            "SELECT COUNT(*) FROM field_fts WHERE field_fts MATCH ?",
            ('"scheduling"',),
        ).fetchone()[0]
        assert field_hits == 1
        vocab_terms = {
            row[0] for row in migrated.conn.execute("SELECT term FROM meta_vocab")
        }
        assert "schedul" in vocab_terms
        assert migrated.integrity_check()["field_fts"] == "ok"
    finally:
        migrated.close()


def test_parent_not_searchable(tmp_path):
    db = KeyRAGDB(tmp_path / "parent.db")
    try:
        db.replace_document(_doc("osbook", "Leaf body about scheduling."))
        searchable = db.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE searchable = 1"
        ).fetchone()[0]
        parents = db.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE searchable = 0"
        ).fetchone()[0]
        assert searchable == 1
        assert parents == 1
    finally:
        db.close()


def test_source_metadata_and_extraction_flags_persist(tmp_path):
    db = KeyRAGDB(tmp_path / "flags.db")
    try:
        doc = _doc("osbook", "MLFQ scheduling details.")
        doc.source_ref = "notes/os.txt"
        doc.source_mtime = 123.5
        doc.source_size = 456
        doc.source_hash = "abc123"
        doc.nodes[1].extraction_flags = ["ocr", "low_quality"]
        db.replace_document(doc)
        metadata = db.document_metadata("osbook")
        assert metadata is not None
        assert metadata["source_mtime"] == 123.5
        assert metadata["source_size"] == 456
        assert metadata["source_hash"] == "abc123"
        assert metadata["extraction_flags"] == ["low_quality", "ocr"]
        node_flags = db.conn.execute(
            "SELECT extraction_flags FROM nodes WHERE node_id = 'osbook:000001'"
        ).fetchone()[0]
        assert node_flags == "low_quality,ocr"
        assert db.stats()["flagged_documents"] == 1
    finally:
        db.close()


def test_read_only_database_rejects_writes(tmp_path):
    import pytest

    path = tmp_path / "readonly.db"
    db = KeyRAGDB(path)
    db.replace_document(_doc("osbook", "MLFQ scheduling details."))
    db.close()

    read_only = KeyRAGDB(path, read_only=True)
    try:
        assert read_only.document_metadata("osbook") is not None
        with pytest.raises(RuntimeError, match="read-only"):
            read_only.replace_document(_doc("other", "Other body."))
        with pytest.raises(RuntimeError, match="read-only"):
            read_only.delete_document("osbook")
    finally:
        read_only.close()
