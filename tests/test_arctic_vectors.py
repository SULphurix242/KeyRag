import json
import struct
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")

from keyrag.arctic_vectors import ArcticEmbedder  # noqa: E402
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
    return model_dir, matrix


class _FakeSession:
    def __init__(self, matrix):
        self._matrix = matrix

    def get_inputs(self):
        return [
            SimpleNamespace(name="input_ids"),
            SimpleNamespace(name="attention_mask"),
            SimpleNamespace(name="token_type_ids"),
        ]

    def get_outputs(self):
        return [SimpleNamespace(shape=[None, 4])]

    def run(self, _outputs, feeds):
        return [self._matrix[feeds["input_ids"]]]


def test_arctic_embedder_with_fake_session(tmp_path):
    _model_dir, matrix = _write_tiny_model(tmp_path)
    embedder = object.__new__(ArcticEmbedder)
    embedder.model_dir = str(_model_dir)
    embedder.dim = 4
    embedder._max_len = 256
    embedder._batch_size = 32
    embedder._vocab = {token: i for i, token in enumerate(VOCAB)}
    embedder._cls_id = VOCAB.index("[CLS]")
    embedder._sep_id = VOCAB.index("[SEP]")
    embedder._unk_id = VOCAB.index("[UNK]")
    embedder._session = _FakeSession(matrix)
    embedder._query_cache = {}

    ids = embedder.tokenize("Hello world")
    assert ids[0] == embedder._cls_id and ids[-1] == embedder._sep_id
    vector = embedder.encode_one("hello world")
    assert vector.shape == (4,)
    assert abs(float(np.linalg.norm(vector)) - 1.0) < 1e-5


def test_arctic_source_runs_in_widening(tmp_path):
    db_path = tmp_path / "arctic.db"
    db = KeyRAGDB(db_path)
    try:
        ingest_text(
            db,
            doc_id="greet",
            title="Greetings",
            text="# Greeting\n\nSay hello to the world from bash script examples today.",
            source_type="book",
        )
        second = tmp_path / "second"
        second.mkdir()
        model_dir, _matrix = _write_tiny_model(second)
        embedder = StaticEmbedder(model_dir)
        index = StaticVectorIndex.load_or_build(db, embedder, db_path)
        engine = QueryEngine(db, QueryConfig(arctic_index=index, arctic_weight=0.5))
        result = engine.search("greetings earth people", top_k=5)
        assert result.candidate_counts.get("arctic", 0) >= 1
    finally:
        db.close()
