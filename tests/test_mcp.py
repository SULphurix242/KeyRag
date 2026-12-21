import io
import json

import pytest

from keyrag import KeyRAG
from keyrag.mcp import MCPError, MCPServer, run_stdio


@pytest.fixture()
def rag(tmp_path):
    instance = KeyRAG(tmp_path / "mcp.db")
    instance.add_text(
        "sql-notes",
        "# SQL Notes\n\nUse PRAGMA journal_mode for WAL.\n\n## Blobs\n\n"
        "Binary data is stored with sqlite3.Blob objects.",
        title="SQL Notes",
    )
    yield instance
    instance.close()


def _server(rag, **kwargs):
    return MCPServer(rag, **kwargs)


def _call(server, request_id, method, params=None):
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle_message(message)


def _tool_payload(response):
    result = response["result"]
    assert result["isError"] is False
    return json.loads(result["content"][0]["text"])


def test_initialize_negotiates_protocol(rag):
    server = _server(rag)
    response = _call(
        server, 1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}}
    )
    result = response["result"]
    assert result["protocolVersion"] == "2024-11-05"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"]["name"] == "keyrag"

    unknown = _call(server, 2, "initialize", {"protocolVersion": "1999-01-01"})
    assert unknown["result"]["protocolVersion"] == "2025-06-18"


def test_tools_list_read_only_by_default(rag):
    tools = {tool["name"] for tool in _call(_server(rag), 1, "tools/list")["result"]["tools"]}
    assert tools == {"retrieve", "stats"}

    writable = {
        tool["name"]
        for tool in _call(_server(rag, read_only=False), 2, "tools/list")["result"]["tools"]
    }
    assert {"retrieve", "stats", "ingest_text", "ingest_file", "sync_dir", "remove"} <= writable


def test_retrieve_tool_returns_versioned_payload(rag):
    payload = _tool_payload(
        _call(
            _server(rag),
            1,
            "tools/call",
            {"name": "retrieve", "arguments": {"query": "binary data blobs", "top_k": 2}},
        )
    )
    assert payload["schema_version"] == "keyrag.mcp/1"
    assert payload["query"] == "binary data blobs"
    assert payload["context"]
    assert payload["citations"]
    assert payload["packets"][0]["node_id"] == payload["citations"][0]
    assert payload["token_budget"] == 2500
    assert payload["context_tokens"] >= 0


def test_stats_tool(rag):
    payload = _tool_payload(
        _call(_server(rag), 1, "tools/call", {"name": "stats", "arguments": {}})
    )
    assert payload["schema_version"] == "keyrag.mcp/1"
    assert payload["stats"]["documents"] == 1
    assert payload["stats"]["schema_version"] == 4


def test_read_only_server_rejects_ingest(rag):
    response = _call(
        _server(rag),
        1,
        "tools/call",
        {"name": "ingest_text", "arguments": {"doc_id": "x", "text": "nope"}},
    )
    assert response["result"]["isError"] is True
    assert "read-only" in response["result"]["content"][0]["text"]


def test_writable_server_ingests_and_removes(rag):
    server = _server(rag, read_only=False)
    added = _tool_payload(
        _call(
            server,
            1,
            "tools/call",
            {"name": "ingest_text", "arguments": {"doc_id": "extra", "text": "# Extra\n\nUnique marker qwertyuiop."}},
        )
    )
    assert added["result"]["doc_id"] == "extra"
    removed = _tool_payload(
        _call(server, 2, "tools/call", {"name": "remove", "arguments": {"doc_id": "extra"}})
    )
    assert removed["removed"] is True


def test_ingest_file_respects_root(rag, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    inside = root / "note.txt"
    inside.write_text("Inside root content.", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("Outside root content.", encoding="utf-8")

    server = _server(rag, read_only=False, root=root)
    ok = _call(
        server, 1, "tools/call", {"name": "ingest_file", "arguments": {"path": str(inside)}}
    )
    assert ok["result"]["isError"] is False
    blocked = _call(
        server, 2, "tools/call", {"name": "ingest_file", "arguments": {"path": str(outside)}}
    )
    assert blocked["result"]["isError"] is True
    assert "escapes the configured root" in blocked["result"]["content"][0]["text"]


def test_protocol_errors(rag):
    server = _server(rag)
    unknown = _call(server, 1, "resources/list")
    assert unknown["error"]["code"] == -32601

    bad_tool = _call(server, 2, "tools/call", {"name": "missing", "arguments": {}})
    assert bad_tool["result"]["isError"] is True

    bad_params = _call(server, 3, "tools/call", {"name": "retrieve", "arguments": {}})
    assert bad_params["result"]["isError"] is True

    invalid = server.handle_message(["not", "an", "object"])
    assert invalid["error"]["code"] == -32600


def test_notifications_get_no_response(rag):
    server = _server(rag)
    assert (
        server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        is None
    )
    assert (
        server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}
        )
        is None
    )
    assert server.initialized is True


def test_run_stdio_stream_roundtrip(rag):
    server = _server(rag)
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "stats", "arguments": {}}},
    ]
    stdin = io.BytesIO(b"".join(json.dumps(m).encode() + b"\n" for m in messages))
    stdout = io.BytesIO()
    assert run_stdio(server, stdin=stdin, stdout=stdout) == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2]


def test_run_stdio_reports_parse_errors(rag):
    stdin = io.BytesIO(b"not json\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n")
    stdout = io.BytesIO()
    run_stdio(_server(rag), stdin=stdin, stdout=stdout)
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses[0]["error"]["code"] == -32700
    assert responses[1]["result"] == {}
