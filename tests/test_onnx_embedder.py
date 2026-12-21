from keyrag.bench_corpus import file_sha256
from keyrag.onnx_embedder import MODEL_REGISTRY, detect_onnx_backend, download_onnx_model


def test_detect_onnx_backend(tmp_path):
    assert detect_onnx_backend(tmp_path) is None
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model_quantized.onnx").write_bytes(b"x")
    (tmp_path / "config.json").write_text('{"_name_or_path": "BAAI/bge-small-en-v1.5"}')
    assert detect_onnx_backend(tmp_path) == "bge"
    (tmp_path / "config.json").write_text('{"_name_or_path": "intfloat/e5-small-v2"}')
    assert detect_onnx_backend(tmp_path) == "e5"
    (tmp_path / "config.json").write_text('{"_name_or_path": "unknown/model"}')
    assert detect_onnx_backend(tmp_path) is None


def test_model_registry_prefixes():
    assert MODEL_REGISTRY["bge"]["pooling"] == "cls"
    assert MODEL_REGISTRY["e5"]["query_prefix"] == "query: "
    assert MODEL_REGISTRY["e5"]["passage_prefix"] == "passage: "
    try:
        download_onnx_model("nope", "/tmp/unused")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown backend should raise")


def test_wordpiece_fallback():
    from keyrag.onnx_embedder import OnnxTextEmbedder

    embedder = object.__new__(OnnxTextEmbedder)
    embedder._vocab = {"hello": 1, "##world": 2, "[UNK]": 0}
    embedder._unk_id = 0
    assert embedder._wordpiece("hello") == [1]
    assert embedder._wordpiece("helloworld") == [1, 2]
    assert embedder._wordpiece("nope") == [0]


def test_count_tokens_includes_special_tokens():
    from keyrag.onnx_embedder import OnnxTextEmbedder

    embedder = object.__new__(OnnxTextEmbedder)
    embedder._body_ids_batch = lambda texts: [[1, 2, 3, 4, 5, 6] for _ in texts]
    assert embedder.count_tokens("anything") == 8


def test_file_sha256(tmp_path):
    target = tmp_path / "x.txt"
    target.write_text("abc")
    assert file_sha256(target) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
