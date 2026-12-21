"""Small local ONNX text embedders for optional dense baselines.

Supports two widely used retrieval models via quantized ONNX exports:

- ``bge``: BAAI/bge-small-en-v1.5 (384-dim, CLS pooling, query instruction)
- ``e5``: intfloat/e5-small-v2 (384-dim, mean pooling, ``query:``/``passage:``)

The tokenizer is the same dependency-free WordPiece implementation used by the
existing static/Arctic embedders. Requires ``numpy`` and ``onnxruntime``.
"""
from __future__ import annotations

import json
import time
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

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "bge": {
        "repo": "Xenova/bge-small-en-v1.5",
        "files": (
            "onnx/model_quantized.onnx",
            "vocab.txt",
            "tokenizer_config.json",
            "config.json",
        ),
        "pooling": "cls",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "passage_prefix": "",
        "dim": 384,
    },
    "e5": {
        "repo": "Xenova/e5-small-v2",
        "files": (
            "onnx/model_quantized.onnx",
            "vocab.txt",
            "tokenizer_config.json",
            "config.json",
        ),
        "pooling": "mean",
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "dim": 384,
    },
}


def _require_deps() -> Any:
    if np is None:
        raise RuntimeError("numpy is required for ONNX embedders: pip install 'keyrag[arctic]'")
    try:
        import onnxruntime  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for ONNX embedders: pip install 'keyrag[arctic]'"
        ) from exc
    return np


def _download(url: str, target: Path, *, attempts: int = 4) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "keyrag-benchmark-builder/1.0"}
            )
            with urllib.request.urlopen(request, timeout=120) as response, tmp.open("wb") as handle:
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    handle.write(block)
            tmp.replace(target)
            return
        except Exception as exc:  # pragma: no cover - network retry path
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(1.5 * (attempt + 1))
    if tmp.exists():
        tmp.unlink()
    raise RuntimeError(f"Failed to download {url}: {last_error}")


def download_onnx_model(backend: str, dest_dir: str | Path) -> Path:
    spec = MODEL_REGISTRY.get(backend)
    if spec is None:
        raise ValueError(f"Unknown ONNX embedder backend: {backend}")
    dest = Path(dest_dir).expanduser()
    base = f"https://huggingface.co/{spec['repo']}/resolve/main"
    for filename in spec["files"]:
        target = dest / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        _download(f"{base}/{filename}", target)
    return dest


def detect_onnx_backend(model_dir: str | Path) -> str | None:
    base = Path(model_dir).expanduser()
    candidates = [
        base / "onnx" / "model_quantized.onnx",
        base / "onnx" / "model_int8.onnx",
        base / "onnx" / "model.onnx",
    ]
    if not any(path.is_file() for path in candidates):
        return None
    config_path = base / "config.json"
    name = ""
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            name = str(config.get("_name_or_path", "")).lower()
        except Exception:
            name = ""
    if "bge" in name:
        return "bge"
    if "e5" in name:
        return "e5"
    return None


class OnnxTextEmbedder:
    """Duck-compatible local ONNX embedder with query/passage prefixes."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        backend: str = "auto",
        max_len: int = 256,
        batch_size: int = 32,
    ) -> None:
        _require_deps()
        import onnxruntime as ort

        base = Path(model_dir).expanduser()
        resolved = backend
        if resolved == "auto":
            detected = detect_onnx_backend(base)
            if detected is None:
                raise RuntimeError(
                    f"Could not detect bge/e5 ONNX model in {base}; pass backend explicitly"
                )
            resolved = detected
        spec = MODEL_REGISTRY.get(resolved)
        if spec is None:
            raise ValueError(f"Unknown ONNX embedder backend: {backend}")
        onnx_candidates = [
            base / "onnx" / "model_quantized.onnx",
            base / "onnx" / "model_int8.onnx",
            base / "onnx" / "model.onnx",
        ]
        onnx_path = next((path for path in onnx_candidates if path.is_file()), None)
        vocab_path = base / "vocab.txt"
        if onnx_path is None or not vocab_path.is_file():
            raise RuntimeError(
                f"Model files for {resolved} not found in {base}; "
                f"use download_onnx_model('{resolved}', '{base}')"
            )
        self.backend = resolved
        self.model_dir = str(base)
        self._max_len = int(max_len)
        self._batch_size = int(batch_size)
        self._pooling = str(spec["pooling"])
        self._query_prefix = str(spec["query_prefix"])
        self._passage_prefix = str(spec["passage_prefix"])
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
                factory = getattr(_native_module, "make_wordpiece_tokenizer", None)
                if factory is not None:
                    self._native_tokenizer = factory(dict(self._vocab))
                else:
                    self._native_tokenizer = _native_module.WordPieceTokenizer(dict(self._vocab))
            except Exception:
                self._native_tokenizer = None
        self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        output_shape = self._session.get_outputs()[0].shape
        last = output_shape[-1] if output_shape else None
        self.dim = int(last) if isinstance(last, int) else int(spec["dim"])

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

    def _encode_prefixed(self, texts: list[str], prefix: str) -> Any:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        outputs: list[Any] = []
        for start in range(0, len(texts), self._batch_size):
            chunk = [prefix + text for text in texts[start : start + self._batch_size]]
            bodies = self._body_ids_batch(chunk)
            seqs = [
                [self._cls_id, *body[: max(0, self._max_len - 2)], self._sep_id]
                for body in bodies
            ]
            maxlen = max((len(seq) for seq in seqs), default=0)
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
            feeds = {key: value for key, value in feeds.items() if key in expected}
            hidden = self._session.run(None, feeds)[0]
            if self._pooling == "cls":
                pooled = hidden[:, 0, :].astype(np.float32)
            else:
                mask = attention[..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1.0)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            outputs.append((pooled / norms).astype(np.float32))
        return np.vstack(outputs)

    def encode(self, texts: list[str]) -> Any:
        return self._encode_prefixed(texts, "")

    def encode_one(self, text: str) -> Any:
        return self.encode([text])[0]

    def count_tokens(self, text: str) -> int:
        """Exact WordPiece token count (with CLS/SEP, not truncated)."""
        return len(self._body_ids_batch([text])[0]) + 2

    def encode_queries(self, queries: list[str]) -> Any:
        return self._encode_prefixed(queries, self._query_prefix)

    def encode_passages(self, passages: list[str]) -> Any:
        return self._encode_prefixed(passages, self._passage_prefix)
