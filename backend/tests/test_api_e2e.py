"""End-to-end HTTP & Server-Sent Events (SSE) integration tests for the FastAPI app."""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_full_api_lifecycle_and_sse_streaming(api_client: AsyncClient) -> None:
    # 1. Health & Readiness probes
    h = await api_client.get("/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"
    assert "X-Request-ID" in h.headers

    r = await api_client.get("/ready")
    assert r.status_code == 200 and r.json()["status"] == "ready"

    # 2. Load built-in sample documents
    load_resp = await api_client.post("/api/documents/load-samples")
    assert load_resp.status_code == 200
    loaded = load_resp.json()
    assert len(loaded) >= 2
    first_doc_id = loaded[0]["document"]["doc_id"]

    # 3. Upload a custom TXT file
    upload = await api_client.post(
        "/api/documents/upload",
        files={"file": ("release_notes.txt", b"DocChat v2 adds FlashRank cross-encoder reranking and ERR_SYNC_901 handling.", "text/plain")},
        data={"chunking_strategy": "parent_child", "contextual_enrichment": "true"},
    )
    assert upload.status_code == 200
    uploaded_id = upload.json()["document"]["doc_id"]

    # 4. Inspect Parent & Child chunks
    chunks_resp = await api_client.get(f"/api/documents/{uploaded_id}/chunks")
    assert chunks_resp.status_code == 200
    assert len(chunks_resp.json()["child_chunks"]) >= 1

    # 5. Synchronous Chat with exact error code (proves BM25 hybrid retrieval!)
    chat = await api_client.post(
        "/api/chat",
        json={
            "query": "What handles ERR_SYNC_901?",
            "session_id": "e2e_sync",
            "config": {"reranker_backend": "lexical"},
        },
    )
    assert chat.status_code == 200
    chat_data = chat.json()
    assert len(chat_data["citations"]) >= 1
    assert any("ERR_SYNC_901" in c["snippet"] for c in chat_data["citations"])

    # 6. Server-Sent Events (SSE) Streaming Chat
    events: list[tuple[str, dict]] = []
    async with api_client.stream(
        "POST",
        "/api/chat/stream",
        json={
            "query": "Explain Reciprocal Rank Fusion and smoothing constant k=60",
            "session_id": "e2e_sse",
            "config": {"reranker_backend": "lexical", "enable_multi_query": True},
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        current_event = ""
        async for line in stream_resp.aiter_lines():
            if line.startswith("event:"):
                current_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                payload = json.loads(line.split(":", 1)[1].strip())
                events.append((current_event, payload))

    event_types = {e[0] for e in events}
    assert {"step", "token", "done"} <= event_types
    done_payload = [p for e, p in events if e == "done"][-1]
    assert len(done_payload["citations"]) >= 1
    assert len(done_payload["trace"]) >= 5

    # 7. Long-Document Summarization endpoint
    summ = await api_client.post(
        "/api/summarize",
        json={"doc_id": first_doc_id, "mode": "map_reduce", "max_words": 400},
    )
    assert summ.status_code == 200
    assert summ.json()["executive_summary"]

    # 8. RAGAS Evaluation & Telemetry endpoints
    ev = await api_client.post(
        "/api/eval/run",
        json={"config": {"reranker_backend": "lexical"}},
    )
    assert ev.status_code == 200
    assert ev.json()["sample_count"] == 4

    tel = await api_client.get("/api/eval/telemetry")
    assert tel.status_code == 200
    assert tel.json()["total_queries"] >= 2

    info = await api_client.get("/api/system/info")
    assert info.status_code == 200
    assert info.json()["documents_count"] >= 3

    # 9. Delete uploaded document cleanly
    del_resp = await api_client.delete(f"/api/documents/{uploaded_id}")
    assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
