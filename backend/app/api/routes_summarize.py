"""
===============================================================================
LONG-DOCUMENT SUMMARIZATION ROUTES
===============================================================================
Exposes Map-Reduce, Iterative Refine, and Query-Focused summarization over any
indexed document with full page citations and Markdown export.
===============================================================================
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from app.api.deps import ServiceContainer, get_container
from app.models.schemas import SummarizeRequest, SummarizeResponse

router = APIRouter(prefix="/api/summarize", tags=["Long-Document Summarization"])


@router.post("", response_model=SummarizeResponse)
async def summarize_document(
    request: SummarizeRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> SummarizeResponse:
    """Summarize an indexed document using Map-Reduce, Iterative Refine, or Query-Focused mode."""
    try:
        return await container.summarizer.summarize(
            doc_id=request.doc_id,
            mode=request.mode,
            focus_query=request.focus_query,
            max_words=request.max_words,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
