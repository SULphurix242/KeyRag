import pytest

from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_file, ingest_text
from keyrag.query import QueryConfig, QueryEngine

MARKDOWN = """# Operating Systems

Intro paragraph about kernels.

## Scheduling

The MLFQ scheduler handles bursts. CVE-2024-1234 affected the
quantum timer in one implementation. Zebraquasar7788 is a unique
body phrase marker used for testing deep body lookup.

## Memory

Paging and virtual memory basics live here.
"""


@pytest.fixture()
def engine(tmp_path):
    db = KeyRAGDB(tmp_path / "ingest.db")
    ingest_text(
        db,
        doc_id="osbook",
        title="Operating Systems",
        text=MARKDOWN,
        source_type="book",
    )
    query_engine = QueryEngine(db)
    yield db, query_engine
    db.close()


def test_exact_id_query(engine):
    _, q = engine
    result = q.search("CVE-2024-1234", top_k=5)
    assert result.hits
    assert result.hits[0].title_path.endswith("Scheduling")
    assert result.packets


def test_heading_query(engine):
    _, q = engine
    result = q.search("Scheduling", top_k=5)
    assert result.hits
    assert any(hit.title_path.endswith("Scheduling") for hit in result.hits[:3])


def test_body_phrase_query(engine):
    _, q = engine
    result = q.search("zebraquasar7788", top_k=5)
    assert result.hits
    assert any("zebraquasar7788" in hit.full_text.lower() for hit in result.hits)


def test_node_id_exact_query(engine):
    _, q = engine
    first = q.search("Scheduling", top_k=1)
    assert first.hits
    node_id = first.hits[0].node_id
    by_id = q.search(node_id, top_k=5)
    assert by_id.hits
    assert by_id.hits[0].node_id == node_id


def test_context_token_budget(engine):
    _, q = engine
    result = q.search("scheduler quantum timer", top_k=5, token_budget=300)
    assert result.packets
    assert sum(packet.token_est for packet in result.packets) <= 300 + 50


def test_context_token_budget_with_exact_counter(engine):
    db, _ = engine
    counter = lambda text: len(text.split())
    q = QueryEngine(db, QueryConfig(token_counter=counter))
    result = q.search("scheduler quantum timer", top_k=5, token_budget=60)
    assert result.packets
    assert all(packet.tokens for packet in result.packets)
    assert sum(packet.token_est for packet in result.packets) <= 60


def test_fielded_source_and_spell_correction(engine):
    _, q = engine
    result = q.search("zebra quasar memory paging", top_k=5)
    assert result.candidate_counts.get("field", 0) > 0
    corrections = q._spell_corrections(["schedular"])
    assert corrections and corrections[0].startswith("schedul")


def test_proximity_prefers_tight_windows():
    assert QueryEngine._proximity(["alpha", "beta"], ["alpha", "beta"]) == 1.0
    tight = QueryEngine._proximity(["alpha", "beta"], ["alpha", "x", "beta"])
    loose = QueryEngine._proximity(
        ["alpha", "beta"], ["alpha", "x", "x", "x", "x", "beta"]
    )
    assert tight > loose > 0


class _FakeEmbedder:
    def encode_one(self, text):
        return [1.0, 0.0]


class _FakeSemanticIndex:
    def __init__(self):
        self.embedder = _FakeEmbedder()
        self.calls = 0

    def scores(self, query_vector, candidate_pks):
        self.calls += 1
        return {pk: 1.0 / (rank + 1) for rank, pk in enumerate(candidate_pks)}

    def top_all(self, query_vector, limit=50):
        self.calls += 1
        return []


def test_semantic_fallback_is_gated(engine):
    db, _ = engine
    index = _FakeSemanticIndex()
    q = QueryEngine(db, QueryConfig(semantic_index=index))
    widened = q.search("zebra quasar memory paging", top_k=5, assemble=False)
    assert widened.candidate_counts.get("semantic", 0) > 0
    assert index.calls > 0

    confident = q.search("Scheduling", top_k=5, assemble=False)
    assert confident.confidence_label == "high"
    assert "semantic" not in confident.candidate_counts


def test_no_hits(engine):
    _, q = engine
    result = q.search("nonexistenttermqqqq", top_k=5)
    assert result.confidence_label == "none"


def test_ingest_html_and_text(tmp_path):
    db = KeyRAGDB(tmp_path / "html.db")
    html_path = tmp_path / "page.html"
    html_path.write_text(
        "<html><body><h1>Security Notes</h1><p>Buffer overflow CVE-2023-9999 details.</p>"
        "<h2>Mitigation</h2><p>Enable ASLR and stack canaries.</p></body></html>",
        encoding="utf-8",
    )
    try:
        ingest_file(db, html_path, doc_id="secnotes", source_type="web")
        q = QueryEngine(db)
        result = q.search("CVE-2023-9999", top_k=5)
        assert result.hits
    finally:
        db.close()


def test_pdf_toc_drives_structure(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "toc.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Alpha body about quantum widgets and flux capacitors.")
    page = doc.new_page()
    page.insert_text((72, 72), "Beta body about classical sprockets and torque.")
    doc.set_toc([[1, "Alpha Section", 1], [1, "Beta Section", 2]])
    doc.save(str(pdf_path))
    doc.close()

    db = KeyRAGDB(tmp_path / "toc.db")
    try:
        ingest_file(db, pdf_path, doc_id="tocpaper", source_type="paper", title="TOC Paper")
        q = QueryEngine(db)
        result = q.search("quantum widgets flux", top_k=3)
        assert result.hits
        assert any("Alpha Section" in hit.title_path for hit in result.hits)
        assert result.hits[0].page_start == 1
    finally:
        db.close()


def test_pdf_ingest_roundtrip(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "paper.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction\nThis paper studies scheduling systems.")
    page.insert_text((72, 140), "Results\nCVE-2024-7777 appears in the results section.")
    doc.set_metadata({"title": "Scheduling Paper"})
    doc.save(str(pdf_path))
    doc.close()

    db = KeyRAGDB(tmp_path / "pdf.db")
    try:
        stats = ingest_file(db, pdf_path, doc_id="paper1", source_type="paper")
        assert stats["searchable"] >= 1
        q = QueryEngine(db)
        result = q.search("CVE-2024-7777", top_k=5)
        assert result.hits
    finally:
        db.close()
