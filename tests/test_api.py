import asyncio
import json
import threading

import pytest

from keyrag import AsyncKeyRAG, KeyRAG, RetrievalPayload


def test_keyrag_api_roundtrip():
    with KeyRAG(":memory:") as rag:
        rag.add_text(
            "demo",
            "# Scheduling\n\nMLFQ scheduler handles bursts with quantum timers.",
            title="Demo",
            source_type="web",
        )
        assert rag.stats()["documents"] == 1
        assert rag.stats()["searchable_nodes"] >= 1

        payload = rag.retrieve("MLFQ scheduler quantum timers", top_k=3)
        assert isinstance(payload, RetrievalPayload)
        assert payload.citations
        assert payload.citations[0] == payload.packets[0].node_id
        assert 'node_id="demo:000001"' in payload.context
        assert payload.result is not None

        data = payload.to_dict()
        assert data["query"] == "MLFQ scheduler quantum timers"
        assert data["citations"] == payload.citations
        assert data["packets"][0]["title_path"]
        json.dumps(data)  # must be JSON-serializable for tool/harness payloads
        assert json.loads(payload.to_json()) == data

        answer = rag.answer("MLFQ scheduler", llm=None)
        assert answer.skip_reason == "search_only"
        assert answer.search_result is not None

        assert rag.remove("demo") is True
        assert rag.stats()["documents"] == 0


def test_keyrag_api_add_html():
    with KeyRAG(":memory:") as rag:
        rag.add_html("page", "<html><body><h1>Alpha</h1><p>beta gamma</p></body></html>")
        payload = rag.retrieve("beta gamma")
        assert payload.packets
        assert "source_data" in payload.context


def test_retrieval_payload_reports_context_tokens():
    with KeyRAG(":memory:") as rag:
        rag.add_text("demo", "# Scheduling\n\nMLFQ scheduler handles bursts.", title="Demo")
        payload = rag.retrieve("MLFQ scheduler", top_k=3, token_budget=500)
        data = payload.to_dict()
        assert data["token_budget"] == 500
        assert data["context_tokens"] == sum(p["token_est"] for p in data["packets"])
        assert data["schema_version"] == 1
        assert data["packets"][0]["tokens"] == payload.packets[0].tokens


def test_read_only_mode_serves_but_rejects_writes(tmp_path):
    path = tmp_path / "ro.db"
    with KeyRAG(path) as rag:
        rag.add_text("demo", "# Scheduling\n\nMLFQ scheduler handles bursts.", title="Demo")

    with KeyRAG(path, read_only=True) as rag:
        assert rag.retrieve("MLFQ scheduler").packets
        with pytest.raises(RuntimeError, match="read-only"):
            rag.add_text("other", "nope")
        with pytest.raises(RuntimeError, match="read-only"):
            rag.remove("demo")

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "note.md").write_text("# Note\n\nIncremental sync content.", encoding="utf-8")
    with KeyRAG(path, read_only=True) as rag:
        assert rag.sync_dir(docs, dry_run=True)["added"] == ["note"]
        with pytest.raises(RuntimeError, match="read-only"):
            rag.sync_dir(docs)


def test_closed_instance_raises():
    rag = KeyRAG(":memory:")
    rag.close()
    with pytest.raises(RuntimeError, match="closed"):
        rag.retrieve("anything")
    rag.close()  # idempotent


def test_async_wrappers(tmp_path):
    async def scenario():
        async with AsyncKeyRAG(tmp_path / "async.db") as rag:
            await rag.add_text("demo", "# Scheduling\n\nMLFQ scheduler handles bursts.")
            payload = await rag.retrieve("MLFQ scheduler")
            assert payload.packets
            result = await rag.search("MLFQ scheduler", assemble=False)
            assert result.hits
            assert (await rag.stats())["documents"] == 1
            assert await rag.remove("demo") is True
            assert (await rag.stats())["documents"] == 0

    asyncio.run(scenario())


def test_file_database_is_usable_across_threads(tmp_path):
    path = tmp_path / "threads.db"
    with KeyRAG(path) as rag:
        rag.add_text("demo", "# Scheduling\n\nMLFQ scheduler handles bursts.", title="Demo")
        results = []
        errors = []

        def worker():
            try:
                results.append(rag.retrieve("MLFQ scheduler").citations)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
        assert all(citations for citations in results)


def test_in_memory_instance_is_thread_bound():
    with KeyRAG(":memory:") as rag:
        rag.add_text("demo", "# Scheduling\n\nMLFQ scheduler handles bursts.")
        errors = []

        def worker():
            try:
                rag.retrieve("MLFQ scheduler")
            except Exception as exc:
                errors.append(exc)

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert errors and "creating thread" in str(errors[0])
