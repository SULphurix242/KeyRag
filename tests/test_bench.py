import pytest

from keyrag.bench import run_bench


def test_bench_fresh_rebuild(tmp_path):
    db_path = tmp_path / "bench-fresh.db"
    first = run_bench(db_path, docs=2, nodes_per_doc=5, per_class=3)
    assert first["db_stats"]["searchable_nodes"] == 10
    # Re-running with fresh=True unlinks and rebuilds instead of paying
    # per-row FTS-trigger deletes on the existing corpus.
    second = run_bench(db_path, docs=2, nodes_per_doc=5, per_class=3, fresh=True)
    assert second["db_stats"]["searchable_nodes"] == 10
    with pytest.raises(ValueError):
        run_bench(tmp_path / "important.db", docs=1, nodes_per_doc=1, fresh=True)
