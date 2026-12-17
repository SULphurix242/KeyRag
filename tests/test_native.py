import pytest

try:
    from keyrag import _native
except Exception:  # pragma: no cover - exercised when .so not built
    _native = None  # type: ignore[assignment]

pytestmark = pytest.mark.skipif(_native is None, reason="native _native module not built")


def test_basic_tokens():
    assert _native.basic_tokens("Hello, WORLD!") == ["hello", ",", "world", "!"]


def test_term_counts():
    counts = _native.term_counts(["Hello hello world, bash123 script"], {"world"})
    assert counts == [{"hello": 2, "bash123": 1, "script": 1}]


def test_count_phrase():
    texts = ["again differentiating partially to x", "again again", "to partially differentiating again"]
    counts = _native.count_phrase(texts, ["again", "differentiating", "partially", "to"])
    assert counts == [1, 0, 0]


def test_wordpiece_tokenizer():
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "world": 5, "##s": 6}
    factory = getattr(_native, "make_wordpiece_tokenizer", None)
    tokenizer = factory(vocab) if factory is not None else _native.WordPieceTokenizer(vocab)
    assert tokenizer.tokenize("Hello worlds") == [4, 5, 6]
    assert tokenizer.tokenize("zebra") == [1]
    assert tokenizer.tokenize_batch(["hello world", "hello"]) == [[4, 5], [4]]


def test_ingest_parity_with_fallback(monkeypatch):
    import keyrag.ingest as ingest_mod

    texts = [
        "The scheduler handles bursts and quantum timers periodically.",
        "Quantum timers and bursts handle the scheduler... again quantum.",
    ]
    native_result = ingest_mod.distinctive_terms(texts, max_keys=5)
    monkeypatch.setattr(ingest_mod, "_native_module", None)
    python_result = ingest_mod.distinctive_terms(texts, max_keys=5)
    assert native_result == python_result
