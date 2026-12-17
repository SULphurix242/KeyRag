import json
import struct

import pytest

np = pytest.importorskip("numpy")

from keyrag.db import KeyRAGDB  # noqa: E402
from keyrag.ingest import ingest_text  # noqa: E402
from keyrag.query import QueryConfig, QueryEngine  # noqa: E402
from keyrag.static_vectors import StaticEmbedder, StaticVectorIndex  # noqa: E402

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "bash", "script", "quantum", "integral"]


def _write_tiny_model(tmp_path):
    model_dir = tmp_path / "tiny-model"
    model_dir.mkdir()
    (model_dir / "vocab.txt").write_text("\n".join(VOCAB) + "\n", encoding="utf-8")
    rng = np.random.RandomState(0)
    matrix = rng.randn(len(VOCAB), 4).astype("<f4")
    header = {
        "embeddings": {
            "dtype": "F32",
            "shape": [len(VOCAB), 4],
            "data_offsets": [0, int(matrix.nbytes)],
        }
    }
    header_bytes = json.dumps(header).encode("utf-8")
    header_bytes += b" " * ((8 - len(header_bytes) % 8) % 8)
    with (model_dir / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(matrix.tobytes())
    return model_dir


def test_embedder_tokenize_and_encode(tmp_path):
    embedder = StaticEmbedder(_write_tiny_model(tmp_path))
    assert embedder.dim == 4
    assert embedder.tokenize("Hello world") == [VOCAB.index("hello"), VOCAB.index("world")]
    vector = embedder.encode_one("hello world")
    assert vector.shape == (4,)
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5
    # Unknown words fall back to [UNK] without crashing.
    assert embedder.tokenize("zebra") == [VOCAB.index("[UNK]")]


def test_static_index_build_and_query(tmp_path):
    db_path = tmp_path / "static.db"
    db = KeyRAGDB(db_path)
    try:
        ingest_text(
            db,
            doc_id="greet",
            title="Greetings",
            text="# Greeting\n\nSay hello to the world from bash script examples.\n\n# Physics\n\nQuantum integral calculus notes here.",
            source_type="book",
        )
        embedder = StaticEmbedder(_write_tiny_model(tmp_path))
        index = StaticVectorIndex.load_or_build(db, embedder, db_path)
        assert len(index.node_pks) >= 2
        assert index.is_current(db)

        engine = QueryEngine(db, QueryConfig(static_index=index))
        result = engine.search("hello world", top_k=5)
        assert result.hits
        widened = engine.search("greetings earth", top_k=5)
        assert widened.candidate_counts.get("static", 0) >= 1
    finally:
        db.close()
