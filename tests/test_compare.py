import pytest

from keyrag.compare import (
    FTS5Baseline,
    evaluate_fts5,
    evaluate_keyrag,
    run_comparison,
)
from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenQuery
from keyrag.ingest import ingest_text


@pytest.fixture()
def sample_db():
    db = KeyRAGDB(":memory:")
    ingest_text(
        db,
        doc_id="demo",
        title="Demo",
        text="# Scheduling\n\nMLFQ scheduler handles bursts with quantum timers.",
    )
    ingest_text(
        db,
        doc_id="net",
        title="Networking",
        text="# Routing\n\nOSPF routers exchange link state advertisements.",
    )
    yield db
    db.close()


def _queries():
    return [
        GoldenQuery(
            qid="demo:q",
            doc_id="demo",
            query_class="body_phrase",
            query="MLFQ scheduler quantum timers",
            targets=["demo:000001"],
        ),
        GoldenQuery(
            qid="net:q",
            doc_id="net",
            query_class="body_phrase",
            query="OSPF link state advertisements",
            targets=["net:000001"],
        ),
    ]


def test_raw_fts5_baseline(sample_db):
    baseline = FTS5Baseline(sample_db)
    try:
        assert baseline.nodes == 2
        hits = baseline.search("MLFQ scheduler", top_k=2)
        assert "demo:000001" in hits
        # AND mode requires every token to occur in the same node.
        assert baseline.search("MLFQ OSPF", top_k=2, mode="and") == []
        report, _ = evaluate_fts5(sample_db, _queries(), top_k=2, mode="or")
        assert report["queries"] == 2
        assert report["overall"]["recall@2"] == 1.0
    finally:
        baseline.close()


def test_keyrag_evaluator(sample_db):
    report = evaluate_keyrag(sample_db, _queries(), top_k=2)
    assert report["overall"]["recall@2"] == 1.0
    assert report["overall"]["mrr"] == 1.0


def test_compare_without_embedder(sample_db):
    report = run_comparison(sample_db, _queries(), top_k=2)
    assert set(report["results"]) == {"keyrag", "fts5"}
    assert "dense_index" not in report


def test_compare_with_dense_and_hybrid(sample_db):
    np = pytest.importorskip("numpy")

    class FakeEmbedder:
        dim = 2

        def encode(self, texts):
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

        def encode_one(self, text):
            return np.array([1.0, 0.0], dtype=np.float32)

    report = run_comparison(
        sample_db, _queries(), top_k=2, embedder=FakeEmbedder(), dense_backend="fake"
    )
    assert set(report["results"]) == {"keyrag", "fts5", "dense", "hybrid"}
    assert report["dense_index"]["backend"] == "fake"
    assert report["dense_index"]["vectors"] == 2
    assert report["dense_index"]["dim"] == 2
