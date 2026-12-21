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

Each :class:`KeyRAG` instance owns one SQLite connection. Use one instance per
worker thread/process; concurrent readers across processes are supported by
SQLite WAL mode.
"""
from __future__ import annotations

import json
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "context": self.context,
            "citations": list(self.citations),
            "confidence": self.confidence,
            "confidence_label": self.confidence_label,
            "tier_reached": self.tier_reached,
            "timings_ms": dict(self.timings_ms),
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
    ) -> None:
        self.db = KeyRAGDB(path)
        self.engine = QueryEngine(self.db, config)

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "KeyRAG":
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
        return ingest_text(
            self.db,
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
        return ingest_html(
            self.db,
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
        if getattr(self.db, "read_only", False):
            raise RuntimeError("KeyRAG database is open read-only")
        return ingest_file(
            self.db,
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
        if getattr(self.db, "read_only", False) and not dry_run:
            raise RuntimeError("KeyRAG database is open read-only")
        return sync_dir(
            self.db,
            root,
            recursive=recursive,
            delete_removed=delete_removed,
            dry_run=dry_run,
            detect_formulae=detect_formulae,
            ocr_provider=ocr_provider,
            ocr_dpi=ocr_dpi,
        )

    def remove(self, doc_id: str) -> bool:
        return self.db.delete_document(doc_id)

    def stats(self) -> dict[str, Any]:
        return self.db.stats()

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
        return self.engine.search(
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
        result = self.engine.search(
            query,
            top_k=top_k,
            token_budget=token_budget,
            assemble=True,
        )
        return RetrievalPayload(
            query=query,
            context=format_packets(result.packets),
            citations=[packet.node_id for packet in result.packets],
            packets=list(result.packets),
            confidence=result.confidence,
            confidence_label=result.confidence_label,
            tier_reached=result.tier_reached,
            timings_ms=dict(result.timings_ms),
            result=result,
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
            self.engine,
            question,
            llm_config=llm,
            top_k=top_k,
            token_budget=token_budget,
            min_confidence_label=min_confidence_label,
        )
