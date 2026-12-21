"""Minimal Model Context Protocol (MCP) server over stdio.

Exposes KeyRAG retrieval (and, when explicitly enabled, ingestion) as MCP
tools using newline-delimited JSON-RPC 2.0 on stdin/stdout. No third-party
MCP SDK is required.

Run::

    keyrag mcp --db docs.db                  # read-only retrieve/stats tools
    keyrag mcp --db docs.db --allow-ingest   # adds ingest/sync/remove tools
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, BinaryIO

from keyrag import __version__
from keyrag.api import KeyRAG
from keyrag.query import QueryConfig

SERVER_NAME = "keyrag"
SCHEMA_VERSION = "keyrag.mcp/1"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
LATEST_PROTOCOL_VERSION = SUPPORTED_PROTOCOL_VERSIONS[0]

_PARSE_ERROR = -32700
_INVALID_REQUEST = -32600
_METHOD_NOT_FOUND = -32601
_INVALID_PARAMS = -32602
_INTERNAL_ERROR = -32603


class MCPError(Exception):
    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_error(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return error


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return {"content": [{"type": "text", "text": text}], "isError": bool(is_error)}


def _schema(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


class MCPServer:
    """Protocol handler plus KeyRAG tool dispatch (transport-agnostic)."""

    def __init__(
        self,
        rag: KeyRAG,
        *,
        read_only: bool = True,
        root: str | Path | None = None,
        server_version: str = __version__,
    ) -> None:
        self.rag = rag
        self.read_only = bool(read_only)
        self.root = Path(root).expanduser().resolve() if root else None
        self.server_version = server_version
        self.initialized = False

    # -- tool catalog -------------------------------------------------------
    def _tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "name": "retrieve",
                "description": (
                    "Search the KeyRAG database and return a token-budgeted, "
                    "citation-bearing context block for the query."
                ),
                "inputSchema": _schema(
                    {
                        "query": {"type": "string", "minLength": 1},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 50, "default": 5},
                        "token_budget": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 100000,
                            "default": 2500,
                        },
                    },
                    ["query"],
                ),
            },
            {
                "name": "stats",
                "description": "Report database statistics (documents, nodes, schema version).",
                "inputSchema": _schema({}),
            },
        ]
        if not self.read_only:
            tools.extend(
                [
                    {
                        "name": "ingest_text",
                        "description": "Ingest Markdown/plain text as a document (replaces on re-ingest).",
                        "inputSchema": _schema(
                            {
                                "doc_id": {"type": "string", "minLength": 1},
                                "text": {"type": "string"},
                                "title": {"type": "string"},
                                "source_type": {"type": "string", "enum": ["book", "paper", "web"]},
                            },
                            ["doc_id", "text"],
                        ),
                    },
                    {
                        "name": "ingest_file",
                        "description": "Ingest a PDF/HTML/Markdown/TXT file from disk.",
                        "inputSchema": _schema(
                            {
                                "path": {"type": "string", "minLength": 1},
                                "doc_id": {"type": "string"},
                                "title": {"type": "string"},
                                "detect_formulae": {"type": "boolean", "default": True},
                            },
                            ["path"],
                        ),
                    },
                    {
                        "name": "sync_dir",
                        "description": "Incrementally sync a directory (skip unchanged, remove deleted).",
                        "inputSchema": _schema(
                            {
                                "path": {"type": "string", "minLength": 1},
                                "recursive": {"type": "boolean", "default": True},
                                "delete_removed": {"type": "boolean", "default": True},
                                "dry_run": {"type": "boolean", "default": False},
                            },
                            ["path"],
                        ),
                    },
                    {
                        "name": "remove",
                        "description": "Delete one document by doc_id.",
                        "inputSchema": _schema(
                            {"doc_id": {"type": "string", "minLength": 1}}, ["doc_id"]
                        ),
                    },
                ]
            )
        return tools

    def _resolve_path(self, raw: str) -> Path:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        resolved = path.resolve()
        if self.root is not None:
            try:
                resolved.relative_to(self.root)
            except ValueError as exc:
                raise MCPError(
                    _INVALID_PARAMS,
                    f"path escapes the configured root: {raw}",
                ) from exc
        return resolved

    # -- tools/call ---------------------------------------------------------
    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            allowed = {tool["name"] for tool in self._tools()}
            if name not in allowed:
                if self.read_only and getattr(self, f"_tool_{name}", None) is not None:
                    raise MCPError(
                        _INVALID_PARAMS,
                        f"Tool {name!r} is unavailable: the server is read-only"
                        " (start it with --allow-ingest to enable ingestion)",
                    )
                raise MCPError(_INVALID_PARAMS, f"Unknown tool: {name}")
            handler = getattr(self, f"_tool_{name}", None)
            if handler is None:
                raise MCPError(_INVALID_PARAMS, f"Unknown tool: {name}")
            return _tool_result(handler(arguments))
        except MCPError as exc:
            return _tool_result({"error": exc.message}, is_error=True)
        except Exception as exc:  # tool failures are reported in-band per MCP
            return _tool_result({"error": f"{type(exc).__name__}: {exc}"}, is_error=True)

    def _tool_retrieve(self, arguments: dict[str, Any]) -> dict[str, Any]:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            raise MCPError(_INVALID_PARAMS, "'query' must be a non-empty string")
        top_k = int(arguments.get("top_k", 5))
        token_budget = int(arguments.get("token_budget", 2500))
        payload = self.rag.retrieve(query, top_k=top_k, token_budget=token_budget)
        data = payload.to_dict()
        data["schema_version"] = SCHEMA_VERSION
        return data

    def _tool_stats(self, arguments: dict[str, Any]) -> dict[str, Any]:
        # Top-level schema_version is the MCP tool schema; stats.schema_version
        # is the SQLite database schema.
        return {"schema_version": SCHEMA_VERSION, "stats": self.rag.stats()}

    def _tool_ingest_text(self, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.rag.add_text(
            str(arguments["doc_id"]),
            str(arguments.get("text", "")),
            title=arguments.get("title"),
            source_type=str(arguments.get("source_type", "web")),
        )
        return {"schema_version": SCHEMA_VERSION, "result": result}

    def _tool_ingest_file(self, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.rag.add_file(
            self._resolve_path(str(arguments["path"])),
            doc_id=arguments.get("doc_id"),
            title=arguments.get("title"),
            detect_formulae=bool(arguments.get("detect_formulae", True)),
        )
        return {"schema_version": SCHEMA_VERSION, "result": result}

    def _tool_sync_dir(self, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self.rag.sync_dir(
            self._resolve_path(str(arguments["path"])),
            recursive=bool(arguments.get("recursive", True)),
            delete_removed=bool(arguments.get("delete_removed", True)),
            dry_run=bool(arguments.get("dry_run", False)),
        )
        return {"schema_version": SCHEMA_VERSION, "result": result}

    def _tool_remove(self, arguments: dict[str, Any]) -> dict[str, Any]:
        removed = self.rag.remove(str(arguments["doc_id"]))
        return {"schema_version": SCHEMA_VERSION, "removed": bool(removed)}

    # -- JSON-RPC dispatch --------------------------------------------------
    def handle_message(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return self._error(None, _INVALID_REQUEST, "Request must be an object")
        if "method" not in message:
            # Responses from the client are not expected in this server mode.
            return None
        request_id = message.get("id")
        is_notification = "id" not in message
        method = str(message.get("method", ""))
        params = message.get("params") or {}
        try:
            if method == "initialize":
                result = self._initialize(params)
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self._tools()}
            elif method == "tools/call":
                if not isinstance(params, dict):
                    raise MCPError(_INVALID_PARAMS, "tools/call params must be an object")
                name = params.get("name")
                arguments = params.get("arguments") or {}
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise MCPError(
                        _INVALID_PARAMS, "tools/call requires a tool name and object arguments"
                    )
                result = self.call_tool(name, arguments)
            elif method in {"notifications/initialized", "notifications/cancelled"}:
                if method == "notifications/initialized":
                    self.initialized = True
                return None
            else:
                raise MCPError(_METHOD_NOT_FOUND, f"Method not found: {method}")
        except MCPError as exc:
            if is_notification:
                return None
            return self._error(request_id, exc.code, exc.message, exc.data)
        except Exception as exc:  # pragma: no cover - defensive
            if is_notification:
                return None
            return self._error(request_id, _INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")
        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    def _initialize(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("protocolVersion")
        protocol_version = (
            requested
            if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS
            else LATEST_PROTOCOL_VERSION
        )
        self.initialized = True
        return {
            "protocolVersion": protocol_version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": self.server_version},
        }

    @staticmethod
    def _error(
        request_id: Any, code: int, message: str, data: Any = None
    ) -> dict[str, Any]:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        return {"jsonrpc": "2.0", "id": request_id, "error": error}


# ---------------------------------------------------------------------------
# stdio transport
# ---------------------------------------------------------------------------
def _read_message(stream: BinaryIO) -> Any | None:
    line = stream.readline()
    if not line:
        return None
    text = line.decode("utf-8", errors="replace").strip()
    if not text:
        return None
    return json.loads(text)


def run_stdio(server: MCPServer, *, stdin: BinaryIO | None = None, stdout: BinaryIO | None = None) -> int:
    in_stream = stdin or sys.stdin.buffer
    out_stream = stdout or sys.stdout.buffer
    while True:
        try:
            message = _read_message(in_stream)
        except json.JSONDecodeError as exc:
            response = server._error(None, _PARSE_ERROR, f"Parse error: {exc}")
            out_stream.write(json.dumps(response).encode("utf-8") + b"\n")
            out_stream.flush()
            continue
        if message is None:
            return 0
        response = server.handle_message(message)
        if response is not None:
            out_stream.write(json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n")
            out_stream.flush()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="keyrag mcp",
        description="Serve KeyRAG over the Model Context Protocol (stdio JSON-RPC).",
    )
    parser.add_argument("--db", required=True, help="SQLite database path")
    parser.add_argument(
        "--allow-ingest",
        action="store_true",
        help="Expose ingestion/sync/remove tools (opens the database read-write)",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Restrict file ingestion/sync paths to this directory",
    )
    parser.add_argument(
        "--semantic-model-dir",
        default=None,
        help="Optional BGE/E5 ONNX model directory for gated semantic fallback",
    )
    args = parser.parse_args(argv)

    read_only = not args.allow_ingest
    rag = KeyRAG(args.db, read_only=read_only)
    try:
        if args.semantic_model_dir:
            from keyrag.onnx_embedder import OnnxTextEmbedder
            from keyrag.static_vectors import StaticVectorIndex

            embedder = OnnxTextEmbedder(args.semantic_model_dir)
            index = StaticVectorIndex.load_or_build(rag.db, embedder, args.db)
            rag.reconfigure(QueryConfig(semantic_index=index))
        server = MCPServer(rag, read_only=read_only, root=args.root)
        return run_stdio(server)
    finally:
        rag.close()


if __name__ == "__main__":
    sys.exit(main())
