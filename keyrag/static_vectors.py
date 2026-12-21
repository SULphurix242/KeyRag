"""Static (lookup-table) embeddings: potion-retrieval-32M via pure NumPy.

The embedding matrix is a token->vector table (63091 x 512 fp32). Encoding
is WordPiece tokenization + mean pooling + L2 normalization — verified to
match the reference ONNX EmbeddingBag graph exactly (cosine 1.0). No
transformer inference runs anywhere; per-text cost is tokenization plus a
mean over embedding rows.

Vectors are stored in a sidecar memmap (``<db>.static.npy`` + JSON manifest
keyed by node_pk/content_hash), built lazily and validated against the DB
on load. Scoring happens only in the query widening stage over the
already-narrowed candidate pool (or globally when the pool is empty).
"""
from __future__ import annotations

import json
import struct
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only without extra installed
    np = None  # type: ignore[assignment]

try:  # optional C++ WordPiece kernel; pure-Python tokenizer is the fallback
    from keyrag import _native as _native_module
except Exception:  # pragma: no cover
    _native_module = None  # type: ignore[assignment]

HF_MODEL_ID = "minishlab/potion-retrieval-32M"
HF_BASE_URL = f"https://huggingface.co/{HF_MODEL_ID}/resolve/main"
MODEL_FILES = ("model.safetensors", "vocab.txt", "config.json")


def _require_numpy() -> Any:
    if np is None:
        raise RuntimeError(
            "numpy is required for static vectors: pip install 'keyrag[static]'"
        )
    return np


def download_static_model(dest_dir: str | Path) -> Path:
    """Download model files once (network); afterwards fully offline."""
    dest = Path(dest_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for filename in MODEL_FILES:
        target = dest / filename
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"{HF_BASE_URL}/{filename}"
        urllib.request.urlretrieve(url, target)
    return dest


def _basic_tokens(text: str) -> list[str]:
    out: list[str] = []
    for chunk in text.lower().split():
        current = ""
        for ch in chunk:
            if unicodedata.category(ch).startswith("P"):
                if current:
                    out.append(current)
                    current = ""
                out.append(ch)
            else:
                current += ch
        if current:
            out.append(current)
    return out


class StaticEmbedder:
    """WordPiece + mean-pooled static embeddings over a safetensors table."""

    def __init__(self, model_dir: str | Path) -> None:
        _require_numpy()
        base = Path(model_dir).expanduser()
        vocab_path = base / "vocab.txt"
        weights_path = base / "model.safetensors"
        if not vocab_path.is_file() or not weights_path.is_file():
            raise RuntimeError(
                f"Static model files not found in {base}; use download_static_model()"
            )
        self._vocab: dict[str, int] = {}
        with vocab_path.open(encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                self._vocab[line.rstrip("\n")] = index
        with weights_path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(header_len))
            data_start = 8 + header_len
            info = header["embeddings"]
            shape = info["shape"]
            offsets = info["data_offsets"]
            dtype = info["dtype"]
        if dtype != "F32" or len(shape) != 2:
            raise RuntimeError(f"Unsupported embeddings tensor: {dtype} {shape}")
        rows, dim = int(shape[0]), int(shape[1])
        if rows != len(self._vocab):
            raise RuntimeError(
                f"Vocab/matrix mismatch: vocab {len(self._vocab)} vs matrix rows {rows}"
            )
        self.dim = dim
        self.model_dir = str(base)
        self._embeddings = np.memmap(
            weights_path,
            dtype="<f4",
            mode="r",
            offset=data_start + int(offsets[0]),
            shape=(rows, dim),
        )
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

    def tokenize(self, text: str) -> list[int]:
        if self._native_tokenizer is not None:
            return list(self._native_tokenizer.tokenize(text))
        ids: list[int] = []
        unk = self._vocab.get("[UNK]", 1)
        for token in _basic_tokens(text):
            ids.extend(self._wordpiece(token, unk))
        return ids

    def tokenize_batch(self, texts: list[str]) -> list[list[int]]:
        if self._native_tokenizer is not None:
            return [list(ids) for ids in self._native_tokenizer.tokenize_batch(texts)]
        return [self.tokenize(text) for text in texts]

    def _wordpiece(self, token: str, unk: int) -> list[int]:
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
                return [unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, texts: list[str]) -> Any:
        _require_numpy()
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, ids in enumerate(self.tokenize_batch(texts)):
            if ids:
                vectors[row] = self._embeddings[ids].mean(axis=0)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def encode_one(self, text: str) -> Any:
        return self.encode([text])[0]


@dataclass
class StaticVectorIndex:
    embedder: StaticEmbedder
    vectors: Any  # np.memmap / ndarray, shape (n_nodes, dim), L2-normalized rows
    node_pks: list[int]
    manifest: dict[str, Any]
    _row_by_pk: dict[int, int] | None = None

    @property
    def row_by_pk(self) -> dict[int, int]:
        if self._row_by_pk is None:
            self._row_by_pk = {pk: i for i, pk in enumerate(self.node_pks)}
        return self._row_by_pk

    @classmethod
    def sidecar_paths(
        cls, db_path: str | Path, kind: str = "static"
    ) -> tuple[Path, Path]:
        suffix = ".static" if kind == "static" else f".static-{kind}"
        base = Path(str(db_path) + suffix)
        return Path(str(base) + ".npy"), Path(str(base) + ".json")

    def is_current(self, db: Any) -> bool:
        rows = db.conn.execute(
            "SELECT n.id, n.content_hash FROM nodes n WHERE n.searchable = 1 ORDER BY n.id"
        ).fetchall()
        current_pks = [int(r[0]) for r in rows]
        current_hashes = {int(r[0]): str(r[1]) for r in rows}
        if current_pks != self.node_pks:
            return False
        stored = self.manifest.get("content_hashes", {})
        return all(stored.get(str(pk)) == current_hashes[pk] for pk in current_pks)

    @classmethod
    def load(
        cls,
        embedder: Any,
        db_path: str | Path,
        *,
        kind: str = "static",
    ) -> "StaticVectorIndex":
        _require_numpy()
        npy_path, manifest_path = cls.sidecar_paths(db_path, kind)
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        vectors = np.load(str(npy_path), mmap_mode="r")
        return cls(
            embedder=embedder,
            vectors=vectors,
            node_pks=[int(pk) for pk in manifest["node_pks"]],
            manifest=manifest,
        )

    @classmethod
    def build(
        cls,
        db: Any,
        embedder: Any,
        db_path: str | Path,
        *,
        kind: str = "static",
    ) -> "StaticVectorIndex":
        _require_numpy()
        rows = db.conn.execute(
            "SELECT n.id, n.content_hash, n.title_path, n.full_text FROM nodes n"
            " WHERE n.searchable = 1 ORDER BY n.id"
        ).fetchall()
        texts = [
            f"{row['title_path']}. {row['full_text']}" for row in rows
        ]
        if texts:
            encode_passages = getattr(embedder, "encode_passages", None)
            encode = encode_passages if callable(encode_passages) else embedder.encode
            vectors = encode(texts)
        else:
            vectors = np.zeros((0, embedder.dim), dtype=np.float32)
        npy_path, manifest_path = cls.sidecar_paths(db_path, kind)
        npy_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(npy_path), vectors.astype("<f4"))
        manifest = {
            "kind": kind,
            "model_dir": embedder.model_dir,
            "dim": embedder.dim,
            "count": len(rows),
            "node_pks": [int(r["id"]) for r in rows],
            "content_hashes": {str(r["id"]): str(r["content_hash"]) for r in rows},
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return cls(
            embedder=embedder,
            vectors=vectors,
            node_pks=manifest["node_pks"],
            manifest=manifest,
        )

    @classmethod
    def load_or_build(
        cls,
        db: Any,
        embedder: Any,
        db_path: str | Path,
        *,
        force: bool = False,
        kind: str = "static",
    ) -> "StaticVectorIndex":
        npy_path, manifest_path = cls.sidecar_paths(db_path, kind)
        if not force and npy_path.is_file() and manifest_path.is_file():
            index = cls.load(embedder, db_path, kind=kind)
            if index.is_current(db):
                return index
        return cls.build(db, embedder, db_path, kind=kind)

    def scores(
        self, query_vector: Any, candidate_pks: list[int]
    ) -> dict[int, float]:
        _require_numpy()
        rows = [self.row_by_pk[pk] for pk in candidate_pks if pk in self.row_by_pk]
        picked_pks = [pk for pk in candidate_pks if pk in self.row_by_pk]
        if not rows:
            return {}
        matrix = np.asarray(self.vectors[rows], dtype=np.float32)
        scores = matrix @ np.asarray(query_vector, dtype=np.float32)
        return {pk: float(score) for pk, score in zip(picked_pks, scores)}

    def top_all(self, query_vector: Any, limit: int = 50) -> list[int]:
        _require_numpy()
        if len(self.node_pks) == 0:
            return []
        scores = np.asarray(self.vectors, dtype=np.float32) @ np.asarray(
            query_vector, dtype=np.float32
        )
        if limit >= len(scores):
            order = np.argsort(-scores)
        else:
            order = np.argpartition(-scores, limit)[:limit]
            order = order[np.argsort(-scores[order])]
        return [self.node_pks[int(i)] for i in order]
