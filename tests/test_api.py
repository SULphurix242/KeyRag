import json

from keyrag import KeyRAG, RetrievalPayload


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
