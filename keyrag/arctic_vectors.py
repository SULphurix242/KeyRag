"""Snowflake Arctic Embed XS (int8 ONNX) contextual embedder.

WordPiece tokenization is implemented directly over ``vocab.txt`` (same
greedy longest-match logic verified for the static loader), so the core
needs only ``onnxruntime`` + ``numpy`` — no ``tokenizers`` dependency.
Mean pooling includes [CLS]/[SEP], matching sentence-transformers pooling.
Encoding is capped at 256 tokens; query embeddings are cached in-process.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

from keyrag.static_vectors import _basic_tokens

try:  # optional C++ WordPiece kernel; pure-Python tokenizer is the fallback
    from keyrag import _native as _native_module
except Exception:  # pragma: no cover
    _native_module = None  # type: ignore[assignment]

HF_MODEL_ID = "Snowflake/snowflake-arctic-embed-xs"
HF_BASE_URL = f"https://huggingface.co/{HF_MODEL_ID}/resolve/main"
MODEL_FILES = ("onnx/model_int8.onnx", "vocab.txt", "tokenizer_config.json", "config.json")


def _require_deps() -> Any:
    if np is None:
        raise RuntimeError("numpy is required for Arctic vectors: pip install 'keyrag[arctic]'")
    try:
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for Arctic vectors: pip install 'keyrag[arctic]'"
        ) from exc
    return np


def download_arctic_model(dest_dir: str | Path) -> Path:
    dest = Path(dest_dir).expanduser()
    (dest / "onnx").mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILES:
        target = dest / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        urllib.request.urlretrieve(f"{HF_BASE_URL}/{filename}", target)
    return dest


class ArcticEmbedder:
    """Duck-compatible with StaticEmbedder: dim, model_dir, encode, encode_one."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        max_len: int = 256,
        batch_size: int = 32,
    ) -> None:
        _require_deps()
        import onnxruntime as ort

        base = Path(model_dir).expanduser()
        vocab_path = base / "vocab.txt"
        onnx_path = base / "onnx" / "model_int8.onnx"
        if not vocab_path.is_file() or not onnx_path.is_file():
            raise RuntimeError(
                f"Arctic model files not found in {base}; use download_arctic_model()"
            )
        self.model_dir = str(base)
        self._max_len = int(max_len)
        self._batch_size = int(batch_size)
        self._vocab: dict[str, int] = {}
        with vocab_path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                self._vocab[line.rstrip("\n")] = index
        self._cls_id = self._vocab.get("[CLS]", 101)
        self._sep_id = self._vocab.get("[SEP]", 102)
        self._unk_id = self._vocab.get("[UNK]", 100)
        self._native_tokenizer = None
        if _native_module is not None:
            try:
                factory = getattr(
                    _native_module, "make_wordpiece_tokenizer", None
                )
                if factory is not None:
                    self._native_tokenizer = factory(dict(self._vocab))
                else:
                    self._native_tokenizer = _native_module.WordPieceTokenizer(
                        dict(self._vocab)
                    )
            except Exception:
                self._native_tokenizer = None
        providers = ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(onnx_path), providers=providers)
        output_shape = self._session.get_outputs()[0].shape
        # Pooling output dim is the last output dimension (384 for XS).
        self.dim = int(output_shape[-1]) if isinstance(output_shape[-1], int) else 384
        self._query_cache: dict[str, Any] = {}

    def _wordpiece(self, token: str) -> list[int]:
        vocab = self._vocab
        if token in vocab:
            return [vocab[token]]
        ids: list[int] = []
        start = 0
        while start < len(token):
            end = len(token)
            found: int | None = None
            while start < end:
                piece = token[start:end] if start == 0 else "##" + token[start:end]
                if piece in vocab:
                    found = vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self._unk_id]
            ids.append(found)
            start = end
        return ids

    def _body_ids_batch(self, texts: list[str]) -> list[list[int]]:
        native_tokenizer = getattr(self, "_native_tokenizer", None)
        if native_tokenizer is not None:
            return [list(ids) for ids in native_tokenizer.tokenize_batch(texts)]
        batches: list[list[int]] = []
        for text in texts:
            ids: list[int] = []
            for token in _basic_tokens(text):
                ids.extend(self._wordpiece(token))
            batches.append(ids)
        return batches

    def tokenize(self, text: str) -> list[int]:
        ids = self._body_ids_batch([text])[0]
        # [CLS] ... [SEP], truncated to max_len keeping the final [SEP].
        ids = ids[: max(0, self._max_len - 2)]
        return [self._cls_id, *ids, self._sep_id]

    def encode(self, texts: list[str]) -> Any:
        _require_numpy = np  # validated in __init__
        if _require_numpy is None:  # pragma: no cover
            raise RuntimeError("numpy required")
        outputs: list[Any] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = texts[start : start + self._batch_size]
            bodies = self._body_ids_batch(chunk)
            seqs = [
                [self._cls_id, *body[: max(0, self._max_len - 2)], self._sep_id]
                for body in bodies
            ]
            maxlen = max((len(s) for s in seqs), default=0)
            if maxlen == 0:
                outputs.append(np.zeros((len(chunk), self.dim), dtype=np.float32))
                continue
            input_ids = np.zeros((len(seqs), maxlen), dtype=np.int64)
            attention = np.zeros_like(input_ids)
            token_type = np.zeros_like(input_ids)
            for row, seq in enumerate(seqs):
                input_ids[row, : len(seq)] = seq
                attention[row, : len(seq)] = 1
            feeds: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention,
                "token_type_ids": token_type,
            }
            expected = {spec.name for spec in self._session.get_inputs()}
            feeds = {k: v for k, v in feeds.items() if k in expected}
            hidden = self._session.run(None, feeds)[0]
            mask = attention[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            outputs.append((pooled / norms).astype(np.float32))
        if not outputs:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(outputs)

    def encode_one(self, text: str) -> Any:
        cached = self._query_cache.get(text)
        if cached is not None:
            return cached
        vector = self.encode([text])[0]
        if len(self._query_cache) >= 5000:
            self._query_cache.clear()
        self._query_cache[text] = vector
        return vector
