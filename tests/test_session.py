from keyrag.db import KeyRAGDB
from keyrag.golden import GoldenSpec, build_golden_queries
from keyrag.ingest import ingest_text
from keyrag.session import measure_reading_session

TEXT = """# Operating Systems

Intro about kernels and processes in general terms here.

## Scheduling

The MLFQ scheduler handles bursts using quantum timers and priority boosts.
"""


def test_measure_reading_session(tmp_path):
    db = KeyRAGDB(tmp_path / "session.db")
    try:
        ingest_text(
            db, doc_id="testdoc", title="Operating Systems", text=TEXT, source_type="book"
        )
        queries, _ = build_golden_queries(
            db, [GoldenSpec("testdoc", "Scheduling", "how jobs are ordered")]
        )
        report = measure_reading_session(
            db,
            queries,
            think_seconds=0.01,
            rounds=1,
            idle_probe_seconds=0.05,
        )
        assert report["queries"] == len(queries)
        assert report["wall_seconds"] >= 0
        assert report["cpu_percent_of_system"] >= 0
        assert report["idle_probe"]["wall_seconds"] >= 0.05
    finally:
        db.close()
