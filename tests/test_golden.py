from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenSpec, build_golden_queries, run_golden
from keyrag.ingest import ingest_text

TEXT = """# Operating Systems

Intro about kernels and processes in general terms here.

## Scheduling

The MLFQ scheduler handles bursts using quantum timers and priority
boosts periodically. Zebraquasar7788 appears in this paragraph about
starvation avoidance and interactive response times in detail.

## Memory

Paging and virtual memory basics live here for testing purposes.
"""


def test_build_and_run_golden(tmp_path):
    db = KeyRAGDB(tmp_path / "golden.db")
    try:
        ingest_text(
            db, doc_id="testdoc", title="Operating Systems", text=TEXT, source_type="book"
        )
        specs = [
            GoldenSpec(
                "testdoc",
                "Scheduling",
                "how jobs are ordered by the scheduler",
            )
        ]
        queries, skipped = build_golden_queries(db, specs)
        assert not skipped
        classes = {q.query_class for q in queries}
        assert {"heading", "rephrase", "body_phrase", "typo"} <= classes
        for query in queries:
            assert query.targets

        report = run_golden(db, queries, top_k=5)
        assert report["queries"] == len(queries)
        assert report["by_class"]["heading"]["recall@5"] == 1.0
        assert report["by_class"]["body_phrase"]["recall@5"] == 1.0
    finally:
        db.close()
