"""High-level library facade for embedding KeyRAG in an agent harness.

KeyRAG is designed to be called in-process: the harness owns the SQLite file,
ingests or mounts documents, and calls :meth:`KeyRAG.retrieve` per turn to get
a token-budgeted, citation-ready context block. No server, GUI, or background
worker is required, and ingestion/search never invoke an LLM.

Example::

    from keyrag import KeyRAG

    with KeyRAG("knowledge.db") as rag:
        rag.add_file("paper.pdf", title="My Paper")
        payload = rag.retrieve("what is the scheduling policy?", top_k=5)
        prompt = f"{payload.context}\\n\\nQuestion: ..."

Threading policy: a ``KeyRAG`` instance keeps one SQLite connection per
calling thread (created lazily), so file-backed instances may be shared
across threads and used through the ``a*`` async wrappers. An ``":memory:"``
instance is bound to its creating thread because separate connections would
see separate databases.
"""
from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from keyrag.db import KeyRAGDB
from keyrag.ingest import ingest_file, ingest_html, ingest_text, sync_dir
from keyrag.llm_bridge import (
    AnswerResult,
    LLMConfig,
    answer_question,
    format_packets,
)
from keyrag.query import ContextPacket, QueryConfig, QueryEngine, QueryResult


@dataclass
class RetrievalPayload:
    """JSON-serializable retrieval result tailored for harness integration."""

    query: str
    context: str
    citations: list[str] = field(default_factory=list)
    packets: list[ContextPacket] = field(default_factory=list)
    confidence: float = 0.0
    confidence_label: str = "none"
    tier_reached: str = "empty"
    timings_ms: dict[str, float] = field(default_factory=dict)
    result: QueryResult | None = field(default=None, repr=False, compare=False)
    context_tokens: int = 0
    token_budget: int = 0
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        context_tokens = self.context_tokens or sum(
            packet.token_est for packet in self.packets
        )
        return {
            "schema_version": self.schema_version,
            "query": self.query,
            "context": self.context,
            "citations": list(self.citations),
            "confidence": self.confidence,
            "confidence_label": self.confidence_label,
            "tier_reached": self.tier_reached,
            "timings_ms": dict(self.timings_ms),
            "context_tokens": int(context_tokens),
            "token_budget": int(self.token_budget),
            "packets": [
                {
                    "node_id": packet.node_id,
                    "doc_id": packet.doc_id,
                    "doc_title": packet.doc_title,
                    "source_type": packet.source_type,
                    "title_path": packet.title_path,
                    "page_start": packet.page_start,
                    "page_end": packet.page_end,
                    "snippet": packet.snippet,
                    "tokens": int(packet.tokens),
                    "token_est": packet.token_est,
                }
                for packet in self.packets
            ],
        }

    def to_json(self, **kwargs: Any) -> str:
        return json.dumps(self.to_dict(), **kwargs)


class KeyRAG:
    """In-process retrieval library for agent harnesses and local tools."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        config: QueryConfig | None = None,
        read_only: bool = False,
    ) -> None:
        self._path = str(path)
        self._config = config
        self._read_only = bool(read_only)
        self._local = threading.local()
        self._owner_thread_id = threading.get_ident()
        self._closed = False
        self.db = KeyRAGDB(path, read_only=self._read_only)
        self.engine = QueryEngine(self.db, config)
        self._local.db = self.db
        self._local.engine = self.engine

    # -- thread-local connections -------------------------------------------
    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("KeyRAG instance is closed")

    def _database(self) -> KeyRAGDB:
        self._ensure_open()
        db = getattr(self._local, "db", None)
        if db is not None:
            return db
        if self._path == ":memory:":
            raise RuntimeError(
                "An in-memory KeyRAG instance is bound to its creating thread; "
                "use a file database for cross-thread/async use or create one "
                "instance per thread"
            )
        db = KeyRAGDB(self._path, read_only=self._read_only)
        self._local.db = db
        self._local.engine = QueryEngine(db, self._config)
        return db

    def _query_engine(self) -> QueryEngine:
        self._database()
        return self._local.engine

    def reconfigure(self, config: QueryConfig | None) -> None:
        """Replace the QueryConfig (e.g. to attach a semantic index)."""
        self._config = config
        self.engine = QueryEngine(self._database(), config)
        self._local.engine = self.engine

    def _require_writable(self) -> None:
        self._ensure_open()
        if self._read_only:
            raise RuntimeError("KeyRAG database is open read-only")

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        db = getattr(self._local, "db", None)
        if db is not None:
            db.close()
            self._local.db = None
            self._local.engine = None
        elif threading.get_ident() == self._owner_thread_id:
            self.db.close()

    def __enter__(self) -> "KeyRAG":
        self._ensure_open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- ingestion ---------------------------------------------------------
    def add_text(
        self,
        doc_id: str,
        text: str,
        *,
        title: str | None = None,
        source_type: str = "web",
        source_ref: str = "",
    ) -> dict[str, Any]:
        """Ingest Markdown/plain text. Re-ingesting a doc replaces it atomically."""
        self._require_writable()
        return ingest_text(
            self._database(),
            doc_id=doc_id,
            title=title or doc_id,
            text=text,
            source_type=source_type,
            source_ref=source_ref,
        )

    def add_html(
        self,
        doc_id: str,
        html: str,
        *,
        title: str | None = None,
        source_ref: str = "",
    ) -> dict[str, Any]:
        self._require_writable()
        return ingest_html(
            self._database(),
            doc_id=doc_id,
            title=title or doc_id,
            html=html,
            source_ref=source_ref,
        )

    def add_file(
        self,
        path: str | Path,
        *,
        doc_id: str | None = None,
        source_type: str | None = None,
        title: str | None = None,
        detect_formulae: bool = True,
        ocr_provider: Any = None,
        ocr_dpi: int = 200,
    ) -> dict[str, Any]:
        """Ingest a PDF, HTML, Markdown, or plain-text file."""
        self._require_writable()
        return ingest_file(
            self._database(),
            path,
            doc_id=doc_id,
            source_type=source_type,
            title=title,
            detect_formulae=detect_formulae,
            ocr_provider=ocr_provider,
            ocr_dpi=ocr_dpi,
        )

    def sync_dir(
        self,
        root: str | Path,
        *,
        recursive: bool = True,
        delete_removed: bool = True,
        dry_run: bool = False,
        detect_formulae: bool = True,
        ocr_provider: Any = None,
        ocr_dpi: int = 200,
    ) -> dict[str, Any]:
        """Incrementally synchronize supported files under ``root``."""
        if self._read_only and not dry_run:
            raise RuntimeError("KeyRAG database is open read-only")
        return sync_dir(
            self._database(),
            root,
            recursive=recursive,
            delete_removed=delete_removed,
            dry_run=dry_run,
            detect_formulae=detect_formulae,
            ocr_provider=ocr_provider,
            ocr_dpi=ocr_dpi,
        )

    def remove(self, doc_id: str) -> bool:
        self._require_writable()
        return self._database().delete_document(doc_id)

    def stats(self) -> dict[str, Any]:
        return self._database().stats()

    # -- retrieval ---------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        token_budget: int | None = None,
        assemble: bool = True,
    ) -> QueryResult:
        """Low-level search returning full :class:`QueryResult`."""
        return self._query_engine().search(
            query,
            top_k=top_k,
            token_budget=token_budget,
            assemble=assemble,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        token_budget: int = 2500,
    ) -> RetrievalPayload:
        """Search and return a prompt-ready, citation-bearing context block."""
        result = self._query_engine().search(
            query,
            top_k=top_k,
            token_budget=token_budget,
            assemble=True,
        )
        packets = list(result.packets)
        return RetrievalPayload(
            query=query,
            context=format_packets(packets),
            citations=[packet.node_id for packet in packets],
            packets=packets,
            confidence=result.confidence,
            confidence_label=result.confidence_label,
            tier_reached=result.tier_reached,
            timings_ms=dict(result.timings_ms),
            result=result,
            context_tokens=sum(packet.token_est for packet in packets),
            token_budget=int(token_budget),
        )

    def answer(
        self,
        question: str,
        *,
        llm: LLMConfig | None = None,
        top_k: int = 5,
        token_budget: int = 2500,
        min_confidence_label: str = "low",
    ) -> AnswerResult:
        """Search first; optionally call an OpenAI-compatible LLM with packets.

        Pass ``llm=None`` for deterministic search-only mode, or pass the
        harness's own model through ``LLMConfig``/an injected transport.
        """
        return answer_question(
            self._query_engine(),
            question,
            llm_config=llm,
            top_k=top_k,
            token_budget=token_budget,
            min_confidence_label=min_confidence_label,
        )

    # -- async wrappers (run the blocking API in a worker thread) ----------
    async def asearch(self, *args: Any, **kwargs: Any) -> QueryResult:
        return await asyncio.to_thread(self.search, *args, **kwargs)

    async def aretrieve(self, *args: Any, **kwargs: Any) -> RetrievalPayload:
        return await asyncio.to_thread(self.retrieve, *args, **kwargs)

    async def aanswer(self, *args: Any, **kwargs: Any) -> AnswerResult:
        return await asyncio.to_thread(self.answer, *args, **kwargs)

    async def aadd_text(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.add_text, *args, **kwargs)

    async def aadd_html(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.add_html, *args, **kwargs)

    async def aadd_file(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.add_file, *args, **kwargs)

    async def async_dir(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.sync_dir, *args, **kwargs)

    async def aremove(self, *args: Any, **kwargs: Any) -> bool:
        return await asyncio.to_thread(self.remove, *args, **kwargs)

    async def astats(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.stats, *args, **kwargs)


class AsyncKeyRAG:
    """Thin async facade over :class:`KeyRAG` for asyncio harnesses."""

    def __init__(
        self,
        path: str | Path = ":memory:",
        *,
        config: QueryConfig | None = None,
        read_only: bool = False,
    ) -> None:
        self._rag = KeyRAG(path, config=config, read_only=read_only)

    @property
    def rag(self) -> KeyRAG:
        return self._rag

    def close(self) -> None:
        self._rag.close()

    async def __aenter__(self) -> "AsyncKeyRAG":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self.close()

    async def search(self, *args: Any, **kwargs: Any) -> QueryResult:
        return await self._rag.asearch(*args, **kwargs)

    async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalPayload:
        return await self._rag.aretrieve(*args, **kwargs)

    async def answer(self, *args: Any, **kwargs: Any) -> AnswerResult:
        return await self._rag.aanswer(*args, **kwargs)

    async def add_text(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self._rag.aadd_text(*args, **kwargs)

    async def add_html(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self._rag.aadd_html(*args, **kwargs)

    async def add_file(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self._rag.aadd_file(*args, **kwargs)

    async def sync_dir(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self._rag.async_dir(*args, **kwargs)

    async def remove(self, *args: Any, **kwargs: Any) -> bool:
        return await self._rag.aremove(*args, **kwargs)

    async def stats(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await self._rag.astats(*args, **kwargs)
