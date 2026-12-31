"""
===============================================================================
DOCUMENT MANAGEMENT ROUTES (Upload, Inspect Chunks, Sample Docs, Delete)
===============================================================================
Exposes HTTP endpoints to:
- Upload PDF / DOCX / MD / HTML / TXT with selectable Chunking Strategy
- Load built-in educational sample documents in one click
- Inspect actual Parent & Child chunks (including Contextual Retrieval prefixes!)
- Delete documents atomically across Qdrant, BM25, and Neon PostgreSQL
  (incrementing `corpus_version` so Upstash Redis semantic cache invalidates in O(1)!)
===============================================================================
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.models.schemas import ChunkingStrategy, DocumentRecord, IngestionResult, UserRecord

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _find_sample_docs_dir() -> Path | None:
    """Locate `sample_docs/` whether running from repo root or `backend/`."""
    candidates = [
        Path.cwd() / "sample_docs",
        Path.cwd().parent / "sample_docs",
        Path(__file__).resolve().parents[3] / "sample_docs",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    return None


@router.get("", response_model=list[DocumentRecord])
async def list_documents(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> list[DocumentRecord]:
    """List indexed documents for the authenticated user ordered newest-first."""
    owner_id = current_user.user_id if current_user else None
    return await container.db_store.list_documents(owner_id=owner_id)


@router.post("/upload", response_model=IngestionResult)
async def upload_document(
    file: UploadFile = File(...),  # noqa: B008
    chunking_strategy: ChunkingStrategy = Form(ChunkingStrategy.PARENT_CHILD),  # noqa: B008
    contextual_enrichment: bool = Form(True),  # noqa: B008
    force_reindex: bool = Form(False),  # noqa: B008
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> IngestionResult:
    """Upload, parse, chunk, embed, and index a document into Qdrant + BM25 + Neon Postgres."""
    file_bytes = await file.read()
    owner_id = current_user.user_id if current_user else None
    try:
        return await container.ingestion.ingest_bytes(
            filename=file.filename or "uploaded.txt",
            file_bytes=file_bytes,
            chunking_strategy=chunking_strategy,
            contextual_enrichment=contextual_enrichment,
            force_reindex=force_reindex,
            owner_id=owner_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/load-samples", response_model=list[IngestionResult])
async def load_sample_documents(
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.PARENT_CHILD,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> list[IngestionResult]:
    """One-click ingest of the built-in sample documents into the user's library."""
    sample_dir = _find_sample_docs_dir()
    if sample_dir is None:
        raise HTTPException(
            status_code=404,
            detail="sample_docs directory not found in workspace.",
        )
    files = sorted(
        p for p in sample_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt", ".pdf"}
    )
    if not files:
        raise HTTPException(status_code=404, detail="No sample documents found.")

    owner_id = current_user.user_id if current_user else None
    results: list[IngestionResult] = []
    for fpath in files:
        res = await container.ingestion.ingest_file_path(
            fpath, chunking_strategy=chunking_strategy, owner_id=owner_id
        )
        results.append(res)
    return results


@router.get("/{doc_id}/chunks")
async def inspect_document_chunks(
    doc_id: str,
    limit: int = 50,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Inspect Parent and Child chunks for a document owned by the caller."""
    doc = await container.db_store.get_document(doc_id)
    if doc is None or (current_user is not None and doc.owner_id != current_user.user_id):
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    parents = await container.db_store.get_document_parent_chunks(doc_id)
    children = await container.db_store.get_document_child_chunks(
        doc_id, limit=min(limit, 200)
    )
    return {
        "document": doc.model_dump(),
        "parent_chunks": [p.model_dump() for p in parents[:limit]],
        "child_chunks": [c.model_dump() for c in children],
    }


@router.delete("/{doc_id}")
async def delete_document(
    doc_id: str,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Delete a document from Qdrant, BM25, and Neon Postgres (invalidating Redis cache)."""
    doc = await container.db_store.get_document(doc_id)
    if doc is None or (current_user is not None and doc.owner_id != current_user.user_id):
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    deleted = await container.ingestion.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"deleted": True, "doc_id": doc_id}
