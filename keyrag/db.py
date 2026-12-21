"""SQLite storage layer for KeyRAG v1.1.

Design invariants:
- Searchable rows are bounded leaf chunks. Structural parents carry
  titles/summaries/pointers but no duplicated leaf prose.
- ``meta_fts`` indexes only keys/title_path/summary; ``body_fts`` indexes
  leaf full_text. Both are external-content FTS5 tables kept in sync by
  triggers, but only for ``searchable = 1`` rows.
- ``node_keys`` is the exact-match side table (identifiers, acronyms,
  aliases, formulas, distinctive terms) immune to porter stemming.
- Re-ingesting a document replaces its nodes atomically.
"""
from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 4
SOURCE_TYPES = frozenset({"book", "paper", "web"})
# Key types eligible for trigram explosion (bounded row growth).
TRIGRAM_KEY_TYPES = frozenset({"acronym", "entity", "code", "formula", "alias", "heading"})

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (no local tokenizer dependency)."""
    if not text:
        return 0
    symbols = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    divisor = 3.0 if symbols / max(len(text), 1) > 0.15 else 4.0
    return max(1, int(math.ceil(len(text) / divisor)))


def compact_key(value: str) -> str:
    """Lowercase alphanumeric-only form, e.g. CVE-2023-1234 -> cve20231234."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return _NON_ALNUM_RE.sub("", normalized)


def trigrams(value: str) -> list[str]:
    compact = compact_key(value)
    if len(compact) < 3:
        return []
    return [compact[i : i + 3] for i in range(len(compact) - 2)]


def make_node_id(doc_id: str, order_index: int) -> str:
    return f"{doc_id}:{order_index:06d}"


def content_hash(text: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", text).split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class ExactKeyInput:
    display: str
    key_type: str = "term"  # term|entity|acronym|alias|code|formula|heading
    weight: float = 1.0


@dataclass
class NodeInput:
    temp_id: str
    parent_temp_id: str | None = None
    prev_temp_id: str | None = None
    next_temp_id: str | None = None
    level: int = 1
    order_index: int = 0
    title: str = ""
    title_path: str = ""
    summary: str = ""
    keys: list[str] = field(default_factory=list)
    full_text: str = ""
    page_start: int | None = None
    page_end: int | None = None
    extraction_quality: float = 1.0
    extraction_flags: list[str] = field(default_factory=list)
    searchable: bool = True
    exact_keys: list[ExactKeyInput] = field(default_factory=list)
    node_content_hash: str | None = None
    token_est: int | None = None


@dataclass
class DocumentInput:
    doc_id: str
    source_type: str
    title: str
    nodes: list[NodeInput]
    source_ref: str = ""
    doc_content_hash: str | None = None
    source_mtime: float = 0.0
    source_size: int = 0
    source_hash: str = ""
    extraction_flags: list[str] = field(default_factory=list)


def _normalize_flags(flags: Iterable[str]) -> str:
    cleaned = sorted({str(flag).strip() for flag in flags if str(flag).strip()})
    return ",".join(cleaned)


_BASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT NOT NULL UNIQUE,
    source_type TEXT NOT NULL CHECK (source_type IN ('book','paper','web')),
    title TEXT NOT NULL DEFAULT '',
    source_ref TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    source_mtime REAL NOT NULL DEFAULT 0,
    source_size INTEGER NOT NULL DEFAULT 0,
    source_hash TEXT NOT NULL DEFAULT '',
    extraction_flags TEXT NOT NULL DEFAULT '',
    version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS nodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_id TEXT NOT NULL UNIQUE,
    doc_pk INTEGER NOT NULL REFERENCES documents(doc_pk) ON DELETE CASCADE,
    parent_id INTEGER,
    prev_id INTEGER,
    next_id INTEGER,
    level INTEGER NOT NULL DEFAULT 1,
    order_index INTEGER NOT NULL DEFAULT 0,
    title TEXT NOT NULL DEFAULT '',
    title_path TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    keys TEXT NOT NULL DEFAULT '',
    full_text TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    token_est INTEGER NOT NULL DEFAULT 0,
    page_start INTEGER,
    page_end INTEGER,
    extraction_quality REAL NOT NULL DEFAULT 1.0,
    extraction_flags TEXT NOT NULL DEFAULT '',
    searchable INTEGER NOT NULL DEFAULT 1 CHECK (searchable IN (0,1))
);
CREATE INDEX IF NOT EXISTS idx_nodes_doc_order ON nodes(doc_pk, order_index);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id, order_index);
CREATE INDEX IF NOT EXISTS idx_nodes_hash ON nodes(content_hash);

CREATE TABLE IF NOT EXISTS node_keys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    node_pk INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    key_display TEXT NOT NULL,
    key_raw_lower TEXT NOT NULL,
    key_alnum_compact TEXT NOT NULL,
    key_type TEXT NOT NULL DEFAULT 'term',
    weight REAL NOT NULL DEFAULT 1.0,
    UNIQUE (node_pk, key_raw_lower, key_type)
);
CREATE INDEX IF NOT EXISTS idx_node_keys_raw ON node_keys(key_raw_lower);
CREATE INDEX IF NOT EXISTS idx_node_keys_compact ON node_keys(key_alnum_compact);
CREATE INDEX IF NOT EXISTS idx_node_keys_node ON node_keys(node_pk);

CREATE TABLE IF NOT EXISTS key_trigrams (
    trigram TEXT NOT NULL,
    node_pk INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    UNIQUE (trigram, node_pk)
);
CREATE INDEX IF NOT EXISTS idx_key_trigrams ON key_trigrams(trigram);

CREATE VIRTUAL TABLE IF NOT EXISTS meta_fts USING fts5(
    keys, title_path, summary,
    content='nodes', content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);
CREATE VIRTUAL TABLE IF NOT EXISTS body_fts USING fts5(
    full_text,
    content='nodes', content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes WHEN NEW.searchable = 1 BEGIN
    INSERT INTO meta_fts(rowid, keys, title_path, summary)
        VALUES (NEW.id, NEW.keys, NEW.title_path, NEW.summary);
    INSERT INTO body_fts(rowid, full_text) VALUES (NEW.id, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes WHEN OLD.searchable = 1 BEGIN
    INSERT INTO meta_fts(meta_fts, rowid, keys, title_path, summary)
        VALUES ('delete', OLD.id, OLD.keys, OLD.title_path, OLD.summary);
    INSERT INTO body_fts(body_fts, rowid, full_text)
        VALUES ('delete', OLD.id, OLD.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_au_both AFTER UPDATE ON nodes
WHEN OLD.searchable = 1 AND NEW.searchable = 1 AND (
    OLD.keys IS NOT NEW.keys OR OLD.title_path IS NOT NEW.title_path
    OR OLD.summary IS NOT NEW.summary OR OLD.full_text IS NOT NEW.full_text)
BEGIN
    INSERT INTO meta_fts(meta_fts, rowid, keys, title_path, summary)
        VALUES ('delete', OLD.id, OLD.keys, OLD.title_path, OLD.summary);
    INSERT INTO meta_fts(rowid, keys, title_path, summary)
        VALUES (NEW.id, NEW.keys, NEW.title_path, NEW.summary);
    INSERT INTO body_fts(body_fts, rowid, full_text)
        VALUES ('delete', OLD.id, OLD.full_text);
    INSERT INTO body_fts(rowid, full_text) VALUES (NEW.id, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_au_to_searchable AFTER UPDATE ON nodes
WHEN OLD.searchable = 0 AND NEW.searchable = 1
BEGIN
    INSERT INTO meta_fts(rowid, keys, title_path, summary)
        VALUES (NEW.id, NEW.keys, NEW.title_path, NEW.summary);
    INSERT INTO body_fts(rowid, full_text) VALUES (NEW.id, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_au_from_searchable AFTER UPDATE ON nodes
WHEN OLD.searchable = 1 AND NEW.searchable = 0
BEGIN
    INSERT INTO meta_fts(meta_fts, rowid, keys, title_path, summary)
        VALUES ('delete', OLD.id, OLD.keys, OLD.title_path, OLD.summary);
    INSERT INTO body_fts(body_fts, rowid, full_text)
        VALUES ('delete', OLD.id, OLD.full_text);
END;
"""

_FORMULAE_DDL = """
CREATE TABLE IF NOT EXISTS formulae (
    formula_pk INTEGER PRIMARY KEY AUTOINCREMENT,
    node_pk INTEGER NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    doc_pk INTEGER NOT NULL REFERENCES documents(doc_pk) ON DELETE CASCADE,
    page_no INTEGER,
    bbox TEXT NOT NULL DEFAULT '',
    region_hash TEXT NOT NULL,
    latex TEXT NOT NULL DEFAULT '',
    plain_text TEXT NOT NULL DEFAULT '',
    provider TEXT NOT NULL DEFAULT '',
    model_version TEXT NOT NULL DEFAULT '',
    confidence REAL,
    status TEXT NOT NULL DEFAULT 'detected'
        CHECK (status IN ('detected','recognized','failed')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (region_hash, provider, model_version)
);
CREATE INDEX IF NOT EXISTS idx_formulae_node ON formulae(node_pk);
CREATE INDEX IF NOT EXISTS idx_formulae_hash ON formulae(region_hash, provider, model_version);
CREATE INDEX IF NOT EXISTS idx_formulae_status ON formulae(status, doc_pk, page_no);

CREATE VIRTUAL TABLE IF NOT EXISTS formula_fts USING fts5(
    latex, plain_text,
    content='formulae', content_rowid='formula_pk',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS formulae_ai AFTER INSERT ON formulae
WHEN NEW.status = 'recognized'
BEGIN
    INSERT INTO formula_fts(rowid, latex, plain_text)
        VALUES (NEW.formula_pk, NEW.latex, NEW.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS formulae_ad AFTER DELETE ON formulae
WHEN OLD.status = 'recognized'
BEGIN
    INSERT INTO formula_fts(formula_fts, rowid, latex, plain_text)
        VALUES ('delete', OLD.formula_pk, OLD.latex, OLD.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS formulae_au_recognized AFTER UPDATE ON formulae
WHEN OLD.status = 'recognized' AND NEW.status = 'recognized'
    AND (OLD.latex IS NOT NEW.latex OR OLD.plain_text IS NOT NEW.plain_text)
BEGIN
    INSERT INTO formula_fts(formula_fts, rowid, latex, plain_text)
        VALUES ('delete', OLD.formula_pk, OLD.latex, OLD.plain_text);
    INSERT INTO formula_fts(rowid, latex, plain_text)
        VALUES (NEW.formula_pk, NEW.latex, NEW.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS formulae_au_to_recognized AFTER UPDATE ON formulae
WHEN OLD.status <> 'recognized' AND NEW.status = 'recognized'
BEGIN
    INSERT INTO formula_fts(rowid, latex, plain_text)
        VALUES (NEW.formula_pk, NEW.latex, NEW.plain_text);
END;

CREATE TRIGGER IF NOT EXISTS formulae_au_from_recognized AFTER UPDATE ON formulae
WHEN OLD.status = 'recognized' AND NEW.status <> 'recognized'
BEGIN
    INSERT INTO formula_fts(formula_fts, rowid, latex, plain_text)
        VALUES ('delete', OLD.formula_pk, OLD.latex, OLD.plain_text);
END;
"""

_FIELD_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS field_fts USING fts5(
    title_path, keys, summary, full_text,
    content='nodes', content_rowid='id',
    tokenize='porter unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS nodes_field_ai AFTER INSERT ON nodes
WHEN NEW.searchable = 1
BEGIN
    INSERT INTO field_fts(rowid, title_path, keys, summary, full_text)
        VALUES (NEW.id, NEW.title_path, NEW.keys, NEW.summary, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_field_ad AFTER DELETE ON nodes
WHEN OLD.searchable = 1
BEGIN
    INSERT INTO field_fts(field_fts, rowid, title_path, keys, summary, full_text)
        VALUES ('delete', OLD.id, OLD.title_path, OLD.keys, OLD.summary, OLD.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_field_au AFTER UPDATE ON nodes
WHEN OLD.searchable = 1 AND NEW.searchable = 1 AND (
    OLD.title_path IS NOT NEW.title_path OR OLD.keys IS NOT NEW.keys
    OR OLD.summary IS NOT NEW.summary OR OLD.full_text IS NOT NEW.full_text)
BEGIN
    INSERT INTO field_fts(field_fts, rowid, title_path, keys, summary, full_text)
        VALUES ('delete', OLD.id, OLD.title_path, OLD.keys, OLD.summary, OLD.full_text);
    INSERT INTO field_fts(rowid, title_path, keys, summary, full_text)
        VALUES (NEW.id, NEW.title_path, NEW.keys, NEW.summary, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_field_au_to_searchable AFTER UPDATE ON nodes
WHEN OLD.searchable = 0 AND NEW.searchable = 1
BEGIN
    INSERT INTO field_fts(rowid, title_path, keys, summary, full_text)
        VALUES (NEW.id, NEW.title_path, NEW.keys, NEW.summary, NEW.full_text);
END;

CREATE TRIGGER IF NOT EXISTS nodes_field_au_from_searchable AFTER UPDATE ON nodes
WHEN OLD.searchable = 1 AND NEW.searchable = 0
BEGIN
    INSERT INTO field_fts(field_fts, rowid, title_path, keys, summary, full_text)
        VALUES ('delete', OLD.id, OLD.title_path, OLD.keys, OLD.summary, OLD.full_text);
END;

CREATE VIRTUAL TABLE IF NOT EXISTS meta_vocab USING fts5vocab(meta_fts, 'row');
"""

_SCHEMA = _BASE_SCHEMA + _FORMULAE_DDL + _FIELD_FTS_DDL
_MIGRATION_1_TO_2 = _FORMULAE_DDL
_MIGRATION_2_TO_3 = _FIELD_FTS_DDL + "\nINSERT INTO field_fts(field_fts) VALUES('rebuild');\n"
_MIGRATION_3_TO_4 = """
ALTER TABLE documents ADD COLUMN source_mtime REAL NOT NULL DEFAULT 0;
ALTER TABLE documents ADD COLUMN source_size INTEGER NOT NULL DEFAULT 0;
ALTER TABLE documents ADD COLUMN source_hash TEXT NOT NULL DEFAULT '';
ALTER TABLE documents ADD COLUMN extraction_flags TEXT NOT NULL DEFAULT '';
ALTER TABLE nodes ADD COLUMN extraction_flags TEXT NOT NULL DEFAULT '';
"""


class KeyRAGDB:
    """Single-file SQLite store. One connection; WAL allows concurrent readers."""

    def __init__(self, path: str | Path = ":memory:", *, read_only: bool = False) -> None:
        self._path = str(path)
        self.read_only = bool(read_only)
        if self.read_only and self._path == ":memory:":
            raise ValueError("read_only requires a database file path")
        if not self.read_only and self._path != ":memory:":
            Path(self._path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        if self.read_only:
            resolved = Path(self._path).expanduser().resolve()
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            from urllib.parse import quote

            uri = f"file:{quote(str(resolved))}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, timeout=30.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA query_only=ON")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA temp_store=MEMORY")
        else:
            self.conn = sqlite3.connect(self._path, timeout=30.0)
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA temp_store=MEMORY")
        self._migrate()

    # -- lifecycle ---------------------------------------------------------
    def _migrate(self) -> None:
        version = int(self.conn.execute("PRAGMA user_version").fetchone()[0])
        if version == SCHEMA_VERSION:
            return
        if self.read_only:
            if version == 0:
                raise RuntimeError(
                    "Database is empty or not a KeyRAG database; open read-write to initialize"
                )
            raise RuntimeError(
                f"Database schema v{version} requires migration to v{SCHEMA_VERSION};"
                " open read-write once to migrate"
            )
        if version == 0:
            with self.conn:
                self.conn.executescript(_SCHEMA)
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        if version == 1:
            # v1 -> v2: additive formulae schema only; existing rows untouched.
            self.conn.executescript(_MIGRATION_1_TO_2)
            version = 2
        if version == 2:
            # v2 -> v3: additive combined field FTS index, rebuilt from nodes.
            self.conn.executescript(_MIGRATION_2_TO_3)
            version = 3
        if version == 3:
            # v3 -> v4: source mtime/size + extraction-quality flag columns.
            with self.conn:
                self.conn.executescript(_MIGRATION_3_TO_4)
                self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            return
        raise RuntimeError(
            f"Unsupported schema version {version} (expected <= {SCHEMA_VERSION})"
        )

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> "KeyRAGDB":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _require_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("KeyRAG database is open read-only")

    def checkpoint(self) -> tuple[int, int, int]:
        """Commit any open transaction, then truncate the WAL."""
        self._require_writable()
        if self.conn.in_transaction:
            self.conn.commit()
        row = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        return (int(row[0]), int(row[1]), int(row[2]))

    def backup(self, dest: str | Path) -> Path:
        dest_path = Path(dest).expanduser()
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if dest_path.exists():
            dest_path.unlink()
        dest_conn = sqlite3.connect(str(dest_path))
        try:
            with dest_conn:
                self.conn.backup(dest_conn)
        finally:
            dest_conn.close()
        return dest_path

    def integrity_check(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        was_in_transaction = self.conn.in_transaction
        result["pragma"] = self.conn.execute("PRAGMA integrity_check").fetchone()[0]
        for table in ("meta_fts", "body_fts", "field_fts", "formula_fts"):
            try:
                self.conn.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
                result[table] = "ok"
            except sqlite3.Error as exc:  # pragma: no cover - failure path
                result[table] = f"error: {exc}"
        if not was_in_transaction and self.conn.in_transaction:
            # The FTS probe opens a transaction; end it without touching
            # any caller-owned uncommitted work (there is none by construction).
            self.conn.rollback()
        return result

    # -- writes ------------------------------------------------------------
    def replace_document(self, doc: DocumentInput) -> dict[str, Any]:
        """Atomically delete + reinsert one document and all its nodes."""
        self._require_writable()
        if doc.source_type not in SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {sorted(SOURCE_TYPES)}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:\-]*", doc.doc_id):
            raise ValueError(f"Invalid doc_id: {doc.doc_id!r}")
        temp_ids = [n.temp_id for n in doc.nodes]
        if len(temp_ids) != len(set(temp_ids)):
            raise ValueError("Duplicate temp_id in document nodes")
        known = set(temp_ids)
        for node in doc.nodes:
            for ref in (node.parent_temp_id, node.prev_temp_id, node.next_temp_id):
                if ref is not None and ref not in known:
                    raise ValueError(f"Node {node.temp_id} references unknown temp id {ref!r}")

        doc_hash = doc.doc_content_hash or content_hash(
            doc.title + "\n" + "\n".join(n.full_text or n.summary for n in doc.nodes)
        )
        flag_set = {
            flag for flag in _normalize_flags(doc.extraction_flags).split(",") if flag
        }
        for node in doc.nodes:
            flag_set.update(
                flag for flag in _normalize_flags(node.extraction_flags).split(",") if flag
            )
        effective_doc_flags = sorted(flag_set)
        doc_flags = ",".join(effective_doc_flags)
        with self.conn:
            row = self.conn.execute(
                "SELECT doc_pk FROM documents WHERE doc_id = ?", (doc.doc_id,)
            ).fetchone()
            if row is None:
                cur = self.conn.execute(
                    "INSERT INTO documents (doc_id, source_type, title, source_ref, content_hash,"
                    " source_mtime, source_size, source_hash, extraction_flags)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc.doc_id,
                        doc.source_type,
                        doc.title,
                        doc.source_ref,
                        doc_hash,
                        float(doc.source_mtime),
                        int(doc.source_size),
                        doc.source_hash,
                        doc_flags,
                    ),
                )
                doc_pk = int(cur.lastrowid)
            else:
                doc_pk = int(row[0])
                self.conn.execute("DELETE FROM nodes WHERE doc_pk = ?", (doc_pk,))
                self.conn.execute(
                    "UPDATE documents SET source_type=?, title=?, source_ref=?,"
                    " content_hash=?, source_mtime=?, source_size=?, source_hash=?,"
                    " extraction_flags=?, version=version+1, updated_at=datetime('now')"
                    " WHERE doc_pk=?",
                    (
                        doc.source_type,
                        doc.title,
                        doc.source_ref,
                        doc_hash,
                        float(doc.source_mtime),
                        int(doc.source_size),
                        doc.source_hash,
                        doc_flags,
                        doc_pk,
                    ),
                )

            temp_to_pk: dict[str, int] = {}
            temp_to_node_id: dict[str, str] = {}
            for node in sorted(doc.nodes, key=lambda n: n.order_index):
                node_id = make_node_id(doc.doc_id, node.order_index)
                node_hash = node.node_content_hash or content_hash(
                    node.title_path + "\n" + (node.full_text or node.summary)
                )
                token_est = node.token_est
                if token_est is None:
                    token_est = estimate_tokens(node.full_text or node.summary)
                cur = self.conn.execute(
                    "INSERT INTO nodes (node_id, doc_pk, level, order_index, title,"
                    " title_path, summary, keys, full_text, content_hash, token_est,"
                    " page_start, page_end, extraction_quality, extraction_flags, searchable)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        node_id,
                        doc_pk,
                        int(node.level),
                        int(node.order_index),
                        node.title,
                        node.title_path,
                        node.summary,
                        " ".join(node.keys),
                        node.full_text,
                        node_hash,
                        int(token_est),
                        node.page_start,
                        node.page_end,
                        float(max(0.0, min(1.0, node.extraction_quality))),
                        _normalize_flags(node.extraction_flags),
                        1 if node.searchable else 0,
                    ),
                )
                temp_to_pk[node.temp_id] = int(cur.lastrowid)
                temp_to_node_id[node.temp_id] = node_id

            for node in doc.nodes:
                pk = temp_to_pk[node.temp_id]
                self.conn.execute(
                    "UPDATE nodes SET parent_id=?, prev_id=?, next_id=? WHERE id=?",
                    (
                        temp_to_pk.get(node.parent_temp_id) if node.parent_temp_id else None,
                        temp_to_pk.get(node.prev_temp_id) if node.prev_temp_id else None,
                        temp_to_pk.get(node.next_temp_id) if node.next_temp_id else None,
                        pk,
                    ),
                )
                self._insert_exact_keys(pk, node, temp_to_node_id[node.temp_id])

        return {
            "doc_id": doc.doc_id,
            "doc_pk": doc_pk,
            "nodes": len(doc.nodes),
            "searchable": sum(1 for n in doc.nodes if n.searchable),
            "content_hash": doc_hash,
            "source_mtime": float(doc.source_mtime),
            "source_size": int(doc.source_size),
            "source_hash": doc.source_hash,
            "extraction_flags": effective_doc_flags,
        }

    def _insert_exact_keys(
        self, node_pk: int, node: NodeInput, node_id: str
    ) -> None:
        entries: list[ExactKeyInput] = []
        if node.searchable:
            entries.append(ExactKeyInput(node_id, "node_id", 1.0))
        entries.extend(node.exact_keys)
        key_rows: list[tuple[Any, ...]] = []
        tri_rows: list[tuple[str, int]] = []
        seen_trigrams: set[str] = set()
        for entry in entries:
            display = unicodedata.normalize("NFKC", entry.display).strip()
            if not display:
                continue
            raw_lower = display.casefold()
            compact = compact_key(display)
            if not compact:
                continue
            key_rows.append(
                (node_pk, display, raw_lower, compact, entry.key_type, float(entry.weight))
            )
            if entry.key_type in TRIGRAM_KEY_TYPES or (
                entry.key_type == "term" and len(compact) >= 8
            ):
                for tri in trigrams(display):
                    if tri not in seen_trigrams:
                        seen_trigrams.add(tri)
                        tri_rows.append((tri, node_pk))
        if key_rows:
            self.conn.executemany(
                "INSERT OR IGNORE INTO node_keys"
                " (node_pk, key_display, key_raw_lower, key_alnum_compact, key_type, weight)"
                " VALUES (?,?,?,?,?,?)",
                key_rows,
            )
        if tri_rows:
            self.conn.executemany(
                "INSERT OR IGNORE INTO key_trigrams (trigram, node_pk) VALUES (?,?)",
                tri_rows,
            )

    def document_metadata(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT doc_id, source_type, title, source_ref, content_hash,"
            " source_mtime, source_size, source_hash, extraction_flags, version,"
            " created_at, updated_at FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        flags = [flag for flag in str(row["extraction_flags"] or "").split(",") if flag]
        return {
            "doc_id": str(row["doc_id"]),
            "source_type": str(row["source_type"]),
            "title": str(row["title"]),
            "source_ref": str(row["source_ref"] or ""),
            "content_hash": str(row["content_hash"] or ""),
            "source_mtime": float(row["source_mtime"] or 0.0),
            "source_size": int(row["source_size"] or 0),
            "source_hash": str(row["source_hash"] or ""),
            "extraction_flags": flags,
            "version": int(row["version"]),
            "created_at": str(row["created_at"] or ""),
            "updated_at": str(row["updated_at"] or ""),
        }

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT doc_id FROM documents ORDER BY doc_id"
        ).fetchall()
        return [
            metadata
            for row in rows
            if (metadata := self.document_metadata(str(row["doc_id"]))) is not None
        ]

    # -- deletes / reads ---------------------------------------------------
    def delete_document(self, doc_id: str) -> bool:
        self._require_writable()
        with self.conn:
            cur = self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    def clear_documents_with_prefix(self, prefix: str) -> int:
        """Delete bench/synthetic docs by literal doc_id prefix (no LIKE wildcards)."""
        self._require_writable()
        with self.conn:
            rows = self.conn.execute(
                "SELECT doc_pk FROM documents WHERE substr(doc_id, 1, ?) = ?",
                (len(prefix), prefix),
            ).fetchall()
            for row in rows:
                self.conn.execute("DELETE FROM documents WHERE doc_pk = ?", (row[0],))
            return len(rows)

    def stats(self) -> dict[str, Any]:
        def count(sql: str) -> int:
            return int(self.conn.execute(sql).fetchone()[0])

        size_bytes = 0
        if self._path != ":memory:":
            base = Path(self._path)
            for suffix in ("", "-wal", "-shm"):
                candidate = Path(str(base) + suffix)
                if candidate.exists():
                    size_bytes += candidate.stat().st_size
        return {
            "documents": count("SELECT COUNT(*) FROM documents"),
            "nodes": count("SELECT COUNT(*) FROM nodes"),
            "searchable_nodes": count("SELECT COUNT(*) FROM nodes WHERE searchable = 1"),
            "node_keys": count("SELECT COUNT(*) FROM node_keys"),
            "key_trigrams": count("SELECT COUNT(*) FROM key_trigrams"),
            "formulae": count("SELECT COUNT(*) FROM formulae"),
            "formulae_recognized": count(
                "SELECT COUNT(*) FROM formulae WHERE status = 'recognized'"
            ),
            "flagged_documents": count(
                "SELECT COUNT(*) FROM documents WHERE extraction_flags != ''"
            ),
            "flagged_nodes": count(
                "SELECT COUNT(*) FROM nodes WHERE extraction_flags != ''"
            ),
            "schema_version": int(self.conn.execute("PRAGMA user_version").fetchone()[0]),
            "db_path": self._path,
            "db_size_bytes": size_bytes,
        }
