import pytest

import json

from keyrag.compare import (
    FTS5Baseline,
    GrepBaseline,
    TunedFTS5Baseline,
    _bootstrap_interval,
    check_regression,
    evaluate_answers,
    evaluate_fts5,
    evaluate_keyrag,
    run_comparison,
    score_answer,
)
from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenQuery, load_golden_queries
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
    assert set(report["results"]) == {"keyrag", "fts5", "fts5_tuned", "grep"}
    assert "dense_index" not in report
    assert report["answers"]["answerer"] == "extractive"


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
    assert set(report["results"]) == {
        "keyrag",
        "fts5",
        "fts5_tuned",
        "grep",
        "dense",
        "hybrid",
        "keyrag_semantic",
    }
    assert report["dense_index"]["backend"] == "fake"
    assert report["dense_index"]["vectors"] == 2
    assert report["dense_index"]["dim"] == 2


def test_tuned_fts5_and_grep(sample_db):
    tuned = TunedFTS5Baseline(sample_db)
    grep = GrepBaseline(sample_db)
    try:
        assert tuned.nodes == 2
        assert "demo:000001" in tuned.search("MLFQ scheduler", top_k=2)
        assert "demo:000001" in tuned.search("schedul*", top_k=2)
        assert "net:000001" in grep.search("OSPF link state", top_k=2)
    finally:
        tuned.close()
        grep.close()


def test_bootstrap_interval_and_split_metrics(sample_db):
    interval = _bootstrap_interval([0.0, 1.0, 1.0, 0.0], resamples=200, seed=7)
    assert 0.0 <= interval[0] <= interval[1] <= 1.0
    split_queries = [
        GoldenQuery(
            qid="a",
            doc_id="demo",
            query_class="body_phrase",
            query="MLFQ scheduler quantum timers",
            targets=["demo:000001"],
            split="dev",
        ),
        GoldenQuery(
            qid="b",
            doc_id="net",
            query_class="body_phrase",
            query="OSPF link state advertisements",
            targets=["net:000001"],
            split="holdout",
        ),
    ]
    report = evaluate_keyrag(sample_db, split_queries, top_k=2, bootstrap=100)
    assert report["by_split"]["dev"]["n"] == 1
    assert report["by_split"]["holdout"]["n"] == 1
    assert "recall@2_ci95" in report["overall"]


def test_check_regression_gate():
    baseline = {
        "top_k": 5,
        "results": {
            "keyrag": {
                "overall": {"recall@5": 0.86},
                "by_class": {
                    "natural": {"n": 89, "recall@5": 0.83},
                    "phrase": {"n": 2, "recall@5": 0.50},
                },
            },
            "dense": {"overall": {"recall@5": 0.90}},
        },
    }

    def report(keyrag_overall, natural, phrase=0.50):
        return {
            "top_k": 5,
            "results": {
                "keyrag": {
                    "overall": {"recall@5": keyrag_overall},
                    "by_class": {
                        "natural": {"n": 89, "recall@5": natural},
                        "phrase": {"n": 2, "recall@5": phrase},
                    },
                }
            },
        }

    assert check_regression(report(0.85, 0.82), baseline) == []
    failures = check_regression(report(0.80, 0.70), baseline)
    assert any("keyrag overall" in failure for failure in failures)
    assert any("keyrag/natural" in failure for failure in failures)
    # Tiny classes are skipped; strategies absent from the run are skipped.
    assert check_regression(report(0.86, 0.83, phrase=0.0), baseline) == []


def test_load_queries_with_target_section(sample_db, tmp_path):
    path = tmp_path / "queries.json"
    path.write_text(
        json.dumps(
            {
                "queries": [
                    {
                        "id": "q1",
                        "doc_id": "demo",
                        "class": "natural",
                        "query": "scheduler bursts",
                        "target_section": "Scheduling",
                        "split": "dev",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    queries = load_golden_queries(path, sample_db)
    assert queries[0].targets == ["demo:000001"]
    assert queries[0].split == "dev"


def test_answer_citation_metrics(sample_db):
    class Packet:
        node_id = "demo:000001"
        title_path = "Scheduling"
        snippet = "MLFQ scheduler uses quantum timers and bursts."
        summary = ""
        parent_summary = ""
        doc_title = "Demo"
        source_type = "web"
        page_start = None
        page_end = None

    metrics = score_answer(
        "scheduler",
        "The MLFQ scheduler uses quantum timers.. [demo:000001].",
        [Packet()],
    )
    assert metrics["valid_citations"] == 1
    assert metrics["claims_total"] == 1
    assert metrics["claims_cited"] == 1
    assert metrics["claims_supported"] == 1

    good = evaluate_answers(sample_db, _queries(), top_k=2)
    assert good["answerer"] == "extractive"
    assert good["overall"]["valid_citation_rate"] == 1.0
    assert good["overall"]["unsupported_claim_rate"] == 0.0
    assert good["overall"]["context_tokens_mean"] > 0

    def fabricated_answer(query, packets):
        return "Penguins have unexpectedly replaced the scheduler in this deployment [demo:999999]."

    bad = evaluate_answers(sample_db, _queries(), top_k=2, answer_fn=fabricated_answer)
    assert bad["answerer"] == "custom"
    assert bad["overall"]["valid_citation_rate"] == 0.0
    assert bad["overall"]["unsupported_claim_rate"] == 1.0
    assert bad["overall"]["citation_coverage"] == 0.0
