import json

import pytest

from keyrag import KeyRAG
from keyrag.db import KeyRAGDB
from keyrag.ingest import (
    RapidOCROCRProvider,
    TesseractOCRProvider,
    decode_text_bytes,
    ingest_file,
    split_text_into_chunks,
    sync_dir,
)
from keyrag.query import QueryEngine
from keyrag.sync import main as sync_main


class FakeOCRProvider:
    name = "fake-ocr"
    model_version = "test-1"
    available = True

    def __init__(self, text: str = "# Scanned Notes\n\nLuminescent archival text recovered by OCR."):
        self.text = text
        self.calls = 0

    def ocr_page(self, page_image: bytes) -> str:
        self.calls += 1
        assert page_image.startswith(b"\x89PNG")
        return self.text


def test_decode_text_bytes_utf16_and_declared_charset():
    text, flags = decode_text_bytes("café fermé".encode("utf-16"))
    assert text == "café fermé"
    assert "encoding_bom" in flags

    declared = '<meta charset="iso-8859-1"><p>café</p>'.encode("latin1")
    text, flags = decode_text_bytes(declared)
    assert "café" in text


def test_html_boilerplate_removed_and_structure_preserved(tmp_path):
    html = """<html><head><title>metadata junk</title></head><body>
    <header>boilerplate headerword</header>
    <nav>boilerplate navword</nav>
    <div class="cookie-banner">boilerplate cookieword</div>
    <article>
      <h1>Quarterly Report</h1>
      <p>Operational findings and recommendations for the maintenance window.</p>
      <table><tr><th>Metric</th><th>Value</th></tr><tr><td>Uptime</td><td>99.95</td></tr></table>
      <pre>def check_uptime():\n    return 99.95</pre>
      <blockquote>Sidebar maintenance reminder.</blockquote>
    </article>
    <footer>boilerplate footerword</footer>
    </body></html>"""
    path = tmp_path / "report.html"
    path.write_text(html, encoding="utf-8")
    db = KeyRAGDB(tmp_path / "html.db")
    try:
        ingest_file(db, path, doc_id="report", source_type="web")
        q = QueryEngine(db)
        for junk in ("headerword", "navword", "cookieword", "footerword", "metadata"):
            assert not q.search(junk, top_k=5, assemble=False).hits
        table_hits = q.search("Uptime 99.95", top_k=5)
        assert table_hits.hits
        assert any("Uptime | 99.95" in hit.full_text for hit in table_hits.hits)
        code_hits = q.search("check_uptime 99.95", top_k=5)
        assert any("def check_uptime" in hit.full_text for hit in code_hits.hits)
        metadata = db.document_metadata("report")
        assert metadata is not None
        assert "table" in metadata["extraction_flags"]
        assert "code_block" in metadata["extraction_flags"]
        assert "sidebar" in metadata["extraction_flags"]
    finally:
        db.close()


def test_chunking_preserves_code_table_and_sidebar_blocks():
    code = "```python\nalpha = beta()\ngamma = delta()\n```"
    table = "| Name | Value |\n| --- | --- |\n| Alpha | 42 |\n| Beta | 43 |"
    sidebar = "> Maintenance window reminder\n> Check the fallback path"
    text = (
        ("Introductory prose explains the deployment process in careful detail. " * 20)
        + "\n\n"
        + code
        + "\n\n"
        + ("Middle prose describes validation, rollback, and monitoring responsibilities. " * 20)
        + "\n\n"
        + table
        + "\n\n"
        + sidebar
        + "\n\n"
        + ("Closing prose summarizes the operational handoff for the next shift. " * 20)
    )
    chunks = split_text_into_chunks(text)
    assert any(code in chunk for chunk in chunks)
    assert any(table in chunk for chunk in chunks)
    assert any(sidebar in chunk for chunk in chunks)


def test_non_english_utf16_text_is_searchable(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_bytes(
        "Le café fermé ouvre selon des horaires précis pour les visiteurs du marché.".encode("utf-16")
    )
    db = KeyRAGDB(tmp_path / "utf16.db")
    try:
        ingest_file(db, path, doc_id="notes")
        result = QueryEngine(db).search("café horaires marché", top_k=3)
        assert result.hits
        metadata = db.document_metadata("notes")
        assert metadata is not None
        assert "encoding_bom" in metadata["extraction_flags"]
    finally:
        db.close()


def test_scanned_pdf_uses_ocr_provider_and_records_flag(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "scan.pdf"
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    doc.save(str(pdf_path))
    doc.close()

    db = KeyRAGDB(tmp_path / "scan.db")
    try:
        provider = FakeOCRProvider()
        ingest_file(db, pdf_path, doc_id="scan", ocr_provider=provider)
        result = QueryEngine(db).search("Luminescent archival OCR", top_k=3)
        assert result.hits
        assert provider.calls >= 1
        metadata = db.document_metadata("scan")
        assert metadata is not None
        assert "ocr" in metadata["extraction_flags"]
    finally:
        db.close()


def test_scanned_pdf_without_ocr_records_no_text_layer(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "blank.pdf"
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    doc.save(str(pdf_path))
    doc.close()

    db = KeyRAGDB(tmp_path / "blank.db")
    try:
        ingest_file(db, pdf_path, doc_id="blank")
        metadata = db.document_metadata("blank")
        assert metadata is not None
        assert "no_text_layer" in metadata["extraction_flags"]
        assert "extraction_degraded" in metadata["extraction_flags"]
    finally:
        db.close()


def test_malformed_pdf_raises_clear_error(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf")
    db = KeyRAGDB(tmp_path / "broken.db")
    try:
        with pytest.raises(ValueError, match="Malformed or unreadable PDF"):
            ingest_file(db, path, doc_id="broken")
    finally:
        db.close()


def test_huge_file_guard(tmp_path, monkeypatch):
    import keyrag.ingest as ingest_module

    monkeypatch.setattr(ingest_module, "MAX_FILE_BYTES", 10)
    path = tmp_path / "huge.txt"
    path.write_text("x" * 100, encoding="utf-8")
    db = KeyRAGDB(tmp_path / "huge.db")
    try:
        with pytest.raises(ValueError, match="MB guard"):
            ingest_file(db, path, doc_id="huge")
    finally:
        db.close()


def test_tesseract_provider_requires_executable():
    with pytest.raises(RuntimeError, match="not found"):
        TesseractOCRProvider("/definitely/missing/tesseract")


def test_rapidocr_provider_sorts_lines():
    def fake_engine(_path):
        return [
            ([[0, 40], [50, 40], [50, 55], [0, 55]], "second line", 0.9),
            ([[0, 5], [50, 5], [50, 20], [0, 20]], "first line", 0.8),
        ]

    provider = RapidOCROCRProvider(engine=fake_engine)
    assert provider.ocr_page(b"\x89PNGfake") == "first line\nsecond line"


def test_sync_dir_add_skip_update_remove_and_dry_run(tmp_path):
    root = tmp_path / "docs"
    (root / "sub").mkdir(parents=True)
    (root / "a.md").write_text("# Alpha\n\nAlpha body one.", encoding="utf-8")
    (root / "sub" / "b.txt").write_text("Beta body two.", encoding="utf-8")
    (root / "ignored.bin").write_bytes(b"ignored")

    db = KeyRAGDB(tmp_path / "sync.db")
    try:
        planned = sync_dir(db, root, dry_run=True)
        assert planned["added"] == ["a", "sub-b"]
        assert db.stats()["documents"] == 0

        first = sync_dir(db, root)
        assert first["added"] == ["a", "sub-b"]
        assert first["failed"] == []

        second = sync_dir(db, root)
        assert second["skipped"] == ["a", "sub-b"]

        (root / "a.md").write_text("# Alpha\n\nAlpha body changed.", encoding="utf-8")
        updated = sync_dir(db, root)
        assert updated["updated"] == ["a"]
        assert updated["skipped"] == ["sub-b"]

        (root / "sub" / "b.txt").unlink()
        removed = sync_dir(db, root)
        assert removed["removed"] == ["sub-b"]
        assert [doc["doc_id"] for doc in db.list_documents()] == ["a"]
    finally:
        db.close()


def test_sync_dir_reports_failures_without_aborting(tmp_path):
    root = tmp_path / "mixed"
    root.mkdir()
    (root / "good.md").write_text("# Good\n\nRecoverable content.", encoding="utf-8")
    (root / "bad.pdf").write_bytes(b"not a pdf")

    db = KeyRAGDB(tmp_path / "mixed.db")
    try:
        result = sync_dir(db, root)
        assert result["added"] == ["good"]
        assert [failure["doc_id"] for failure in result["failed"]] == ["bad"]
        assert QueryEngine(db).search("Recoverable content", top_k=2).hits
    finally:
        db.close()


def test_keyrag_sync_dir_and_cli(tmp_path, capsys):
    root = tmp_path / "api-docs"
    root.mkdir()
    (root / "note.txt").write_text("Incremental sync note.", encoding="utf-8")

    with KeyRAG(tmp_path / "api.db") as rag:
        result = rag.sync_dir(root)
        assert result["added"] == ["note"]
        assert rag.retrieve("Incremental sync note").packets

    db_path = tmp_path / "cli.db"
    exit_code = sync_main(["--db", str(db_path), str(root)])
    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert payload["added"] == ["note"]
