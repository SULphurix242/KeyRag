import pytest

from keyrag.db import KeyRAGDB
import json
import math
import sys

from keyrag.formulae import (
    FormulaResult,
    RapidLaTeXSidecarProvider,
    detect_candidates_in_pdf,
    export_pending_crops,
    import_formula_results,
    latex_to_plain,
    process_pending_formulae,
)
from keyrag.ingest import ingest_file
from keyrag.query import QueryEngine


class FakeFormulaProvider:
    name = "fake-math-ocr"
    model_version = "test-1"

    def __init__(self) -> None:
        self.calls = 0

    def recognize(self, crop_png: bytes) -> FormulaResult:
        self.calls += 1
        assert crop_png.startswith(b"\x89PNG")
        return FormulaResult(r"\sum_{i=1}^{n} x_i = \int_{0}^{1} f(x)\,dx", confidence=0.93)


def _make_pdf(tmp_path):
    fitz = pytest.importorskip("fitz")
    pdf_path = tmp_path / "math.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction to summation and integrals in prose form.")
    page = doc.new_page()
    page.insert_text((72, 72), "a+b+c+d=e+f+g+h+i+j+k+l+m")
    doc.set_toc([[1, "Intro", 1], [1, "Formulae", 2]])
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_detector_finds_symbol_block(tmp_path):
    pdf_path = _make_pdf(tmp_path)
    candidates = detect_candidates_in_pdf(pdf_path)
    assert candidates
    assert any(c.page_no == 2 for c in candidates)


def test_latex_to_plain():
    plain = latex_to_plain(r"\sum_{i=1}^{n} x_i = \int f(x)\,dx \alpha")
    assert "sum" in plain
    assert "∑" in plain
    assert "integral" in plain
    assert "∫" in plain
    assert "alpha" in plain


def test_formula_pipeline_recognize_then_search(tmp_path):
    pdf_path = _make_pdf(tmp_path)
    db = KeyRAGDB(tmp_path / "formulae.db")
    try:
        ingest_file(db, pdf_path, doc_id="mathdoc", source_type="book", title="Math Doc")
        stats = db.stats()
        assert stats["formulae"] >= 1
        assert stats["formulae_recognized"] == 0

        provider = FakeFormulaProvider()
        outcome = process_pending_formulae(db, provider, doc_id="mathdoc")
        assert outcome["recognized"] >= 1
        assert provider.calls >= 1
        assert db.stats()["formulae_recognized"] >= 1
        assert db.integrity_check()["formula_fts"] == "ok"

        # Second run: nothing pending, provider must not be called again.
        calls_after_first = provider.calls
        outcome2 = process_pending_formulae(db, provider, doc_id="mathdoc")
        assert outcome2["considered"] == 0
        assert provider.calls == calls_after_first

        engine = QueryEngine(db)
        by_symbol = engine.search("∑ integral", top_k=5)
        assert by_symbol.hits
        assert by_symbol.candidate_counts.get("formula", 0) >= 1
        assert any(hit.page_start == 2 for hit in by_symbol.hits)
    finally:
        db.close()


FAKE_RUNNER = """
import json
import sys

for line in sys.stdin:
    req = json.loads(line)
    out = {"id": req["id"], "latex": r"\\int x dx", "score": 0.5}
    sys.stdout.write(json.dumps(out) + "\\n")
    sys.stdout.flush()
"""


def test_sidecar_provider_with_fake_runner(tmp_path):
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER, encoding="utf-8")
    provider = RapidLaTeXSidecarProvider(
        sys.executable, runner_path=runner, cpuset="", timeout_seconds=30
    )
    try:
        result = provider.recognize(b"\x89PNG fake")
        assert result.latex == r"\int x dx"
        assert result.confidence == pytest.approx(math.exp(-0.5))
        # Second call reuses the persistent process.
        again = provider.recognize(b"\x89PNG fake2")
        assert again.latex == r"\int x dx"
    finally:
        provider.close()


def test_sidecar_missing_executable_raises():
    with pytest.raises(RuntimeError):
        RapidLaTeXSidecarProvider("/nonexistent/python-xyz")


def test_agent_export_import_roundtrip(tmp_path):
    pdf_path = _make_pdf(tmp_path)
    db = KeyRAGDB(tmp_path / "agent.db")
    try:
        ingest_file(db, pdf_path, doc_id="mathdoc", source_type="book", title="Math Doc")
        out_dir = tmp_path / "crops"
        manifest = export_pending_crops(db, out_dir, doc_id="mathdoc", page_no=2, limit=5)
        assert manifest
        assert (out_dir / manifest[0]["file"]).exists()

        results = {
            str(manifest[0]["formula_pk"]): {
                "latex": r"\int_{0}^{1} x^2 dx = \frac{1}{3}",
                "confidence": 0.98,
            }
        }
        results_path = tmp_path / "results.json"
        results_path.write_text(json.dumps(results), encoding="utf-8")
        stats = import_formula_results(db, results_path)
        assert stats["imported"] == 1
        assert db.stats()["formulae_recognized"] == 1

        engine = QueryEngine(db)
        found = engine.search("∫ frac", top_k=5)
        assert found.hits
        assert found.candidate_counts.get("formula", 0) >= 1
    finally:
        db.close()


class _LowConfidenceProvider:
    name = "fake-low"
    model_version = "test-1"

    def recognize(self, crop_png: bytes) -> FormulaResult:
        return FormulaResult(r"\int x dx", confidence=0.3)


def test_min_confidence_gate_leaves_pending(tmp_path):
    pdf_path = _make_pdf(tmp_path)
    db = KeyRAGDB(tmp_path / "gate.db")
    try:
        ingest_file(db, pdf_path, doc_id="mathdoc", source_type="book", title="Math Doc")
        outcome = process_pending_formulae(
            db, _LowConfidenceProvider(), doc_id="mathdoc", min_confidence=0.6
        )
        assert outcome["recognized"] == 0
        assert outcome["low_confidence"] >= 1
        assert db.stats()["formulae_recognized"] == 0
        # Without the gate the same provider result is accepted.
        outcome2 = process_pending_formulae(db, _LowConfidenceProvider(), doc_id="mathdoc")
        assert outcome2["recognized"] >= 1
    finally:
        db.close()
