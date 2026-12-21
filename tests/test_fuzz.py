"""Seeded fuzz/property tests: hostile input must never crash the engine.

Uses a fixed seed so failures are reproducible; no hypothesis dependency.
"""
import random
import string

from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_html, ingest_text, sync_dir
from keyrag.query import QueryEngine

ALPHABET = (
    string.ascii_letters
    + string.digits
    + " \"'()[]{}*:^~-_.\\/!?@#$%&+=<>|,;\t\n"
    + "éüßñ中文日本語한국어αβγПривет"
)
FTS_OPERATORS = ("AND", "OR", "NOT", "NEAR", "near(", "*", '"', "(", ")", "^", ":", "-")


def _random_query(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.3:
        return " ".join(rng.choice(FTS_OPERATORS) for _ in range(rng.randint(1, 6)))
    if kind < 0.5:
        return rng.choice(FTS_OPERATORS) + rng.choice(ALPHABET.replace("\t", " ").split())
    length = rng.choice([0, 1, 2, 5, 20, 100, 400])
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def _random_document(rng: random.Random) -> str:
    lines = [f"# Section {rng.randint(1, 9)}"]
    for _ in range(rng.randint(1, 8)):
        kind = rng.random()
        if kind < 0.2:
            lines.append("```python\n" + "".join(rng.choice(ALPHABET) for _ in range(60)) + "\n```")
        elif kind < 0.4:
            lines.append("| a | b |\n| --- | --- |\n| 1 | 2 |")
        elif kind < 0.6:
            lines.append("> " + "".join(rng.choice(ALPHABET) for _ in range(40)))
        else:
            lines.append("".join(rng.choice(ALPHABET) for _ in range(rng.randint(10, 300))))
    return "\n\n".join(lines)


def test_fuzz_queries_never_raise():
    rng = random.Random(1234)
    db = KeyRAGDB(":memory:")
    try:
        ingest_text(
            db,
            doc_id="doc",
            title="Doc",
            text="# Scheduling\n\nThe MLFQ scheduler uses quantum timers.\n\n"
            "## Blobs\n\nBinary data via sqlite3.Blob.\n",
        )
        engine = QueryEngine(db)
        for _ in range(120):
            query = _random_query(rng)
            result = engine.search(query, top_k=3)
            assert 0.0 <= result.coverage <= 1.0
            assert result.confidence_label in {"high", "medium", "low", "none"}
    finally:
        db.close()


def test_fuzz_ingest_roundtrip_invariants():
    rng = random.Random(99)
    db = KeyRAGDB(":memory:")
    try:
        for index in range(25):
            doc_id = f"doc{index}"
            text = _random_document(rng)
            first = ingest_text(db, doc_id=doc_id, title=f"Doc {index}", text=text)
            node_count = db.conn.execute(
                "SELECT COUNT(*) FROM nodes n JOIN documents d ON d.doc_pk = n.doc_pk"
                " WHERE d.doc_id = ?",
                (doc_id,),
            ).fetchone()[0]
            second = ingest_text(db, doc_id=doc_id, title=f"Doc {index}", text=text)
            assert first["nodes"] == second["nodes"] == node_count
            assert second["searchable"] <= second["nodes"]
        # Integrity survives arbitrary content.
        check = db.integrity_check()
        assert check["pragma"] == "ok"
        assert check["field_fts"] == "ok"
        assert check["meta_fts"] == "ok"
        html = "<html><body>" + "".join(rng.choice(ALPHABET) for _ in range(500)) + "</body></html>"
        ingest_html(db, doc_id="html-doc", title="HTML", html=html)
        assert db.stats()["documents"] == 26
    finally:
        db.close()


def test_fuzz_sync_converges_to_directory(tmp_path):
    rng = random.Random(7)
    root = tmp_path / "docs"
    root.mkdir()
    db = KeyRAGDB(tmp_path / "sync.db")
    try:
        for step in range(6):
            for path in list(root.glob("*.txt")):
                if rng.random() < 0.5:
                    path.unlink()
            for _ in range(rng.randint(0, 3)):
                name = f"file{rng.randint(0, 4)}.txt"
                (root / name).write_text(
                    "".join(rng.choice(ALPHABET) for _ in range(rng.randint(20, 200))),
                    encoding="utf-8",
                )
            result = sync_dir(db, root)
            assert not result["failed"]
            expected = {path.stem for path in root.glob("*.txt")}
            actual = {doc["doc_id"] for doc in db.list_documents()}
            assert actual == expected
    finally:
        db.close()
