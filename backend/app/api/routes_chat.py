"""
===============================================================================
AGENTIC RAG CHAT ROUTES (Sync JSON + Real-Time Server-Sent Events Streaming)
===============================================================================
Production Engineering Note:
Why Server-Sent Events (SSE) instead of waiting 5 seconds for a single JSON blob?
In an Agentic RAG pipeline (Router -> Transform -> Hybrid Search -> Rerank ->
CRAG -> Generate -> Self-RAG), users want IMMEDIATE feedback:
  1. `event: step`  -> Live pipeline stages appear millisecond-by-millisecond!
  2. `event: token` -> Answer tokens stream smoothly as they are generated!
  3. `event: done`  -> Final `ChatResponse` arrives with full citations, scores,
                       and Self-RAG verification badges!

SSE works cleanly over standard HTTP/1.1 & HTTP/2, requires zero WebSocket
connection management, and proxies effortlessly through Nginx and CDNs.
===============================================================================
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.models.schemas import (
    AgentStep,
    ChatRequest,
    ChatResponse,
    ConversationMessage,
    UserRecord,
)

router = APIRouter(prefix="/api/chat", tags=["Chat & Agentic RAG"])


def _sse_format(event: str, payload: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _scoped_session_id(session_id: str, user: UserRecord | None) -> str:
    return f"{user.user_id}:{session_id}" if user is not None else session_id


@router.post("", response_model=ChatResponse)
async def chat_sync(
    request: ChatRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> ChatResponse:
    """Run the full Agentic RAG pipeline and return the complete structured response."""
    owner_id = current_user.user_id if current_user else None
    scoped_req = request.model_copy(
        update={"session_id": _scoped_session_id(request.session_id, current_user)}
    )
    resp = await container.orchestrator.run(scoped_req, owner_id=owner_id)
    resp.session_id = request.session_id
    return resp


@router.post("/stream")
async def chat_stream(
    request: ChatRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> StreamingResponse:
    """
    Stream live Agentic RAG execution steps (`step`), answer tokens (`token`),
    and the final cited payload (`done`) over Server-Sent Events (SSE).
    """
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
    owner_id = current_user.user_id if current_user else None
    scoped_req = request.model_copy(
        update={"session_id": _scoped_session_id(request.session_id, current_user)}
    )

    async def on_step(step: AgentStep) -> None:
        await queue.put(("step", step.model_dump()))

    async def on_token(token: str) -> None:
        await queue.put(("token", {"text": token}))

    async def _producer() -> None:
        try:
            response = await container.orchestrator.run(
                scoped_req,
                owner_id=owner_id,
                on_step=on_step,
                on_token=on_token,
            )
            response.session_id = request.session_id
            await queue.put(("done", response.model_dump()))
        except Exception as exc:
            await queue.put(("error", {"message": str(exc)}))
        finally:
            await queue.put(None)

    async def _event_stream() -> AsyncIterator[str]:
        task = asyncio.create_task(_producer())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, data = item
                yield _sse_format(event_name, data)
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable Nginx response buffering for live SSE
        },
    )


@router.get("/history/{session_id}", response_model=list[ConversationMessage])
async def get_history(
    session_id: str,
    limit: int = 30,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> list[ConversationMessage]:
    """Fetch conversation memory for a chat session from Neon PostgreSQL."""
    return await container.db_store.get_chat_history(
        _scoped_session_id(session_id, current_user), limit=limit
    )


@router.delete("/history/{session_id}")
async def clear_history(
    session_id: str,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Reset conversation memory for a session."""
    await container.db_store.clear_chat_history(
        _scoped_session_id(session_id, current_user)
    )
    return {"cleared": True, "session_id": session_id}
