"""
===============================================================================
QDRANT DENSE VECTOR STORE (Embedded Local Mode + Production Cluster Mode)
===============================================================================
RAG Learning Note:
Dense vector search converts text into high-dimensional vectors (e.g., 768-dim)
and finds the nearest neighbors using Cosine Similarity:
    cos_sim(q, d) = (q · d) / (||q|| * ||d||)

Why Qdrant?
1. Embedded Local Mode (`QdrantClient(path=...)`): Zero external servers needed
   for development or single-node deployments — persists straight to disk!
2. Production Server Mode (`QdrantClient(url="http://qdrant:6333")`): Flip one
   env var and the EXACT same code scales to millions of vectors with HNSW
   indexes, payload filtering, quantization, and replication!
3. Pre-filtering (`FieldCondition` on `doc_id`): Restricts vector search to
   specific user-selected documents *during* HNSW traversal instead of wasting
   top-K slots on irrelevant files!
===============================================================================
"""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.logging import get_logger
from app.models.schemas import ChildChunk

logger = get_logger(__name__)


def _stable_uuid(chunk_id: str) -> str:
    """Convert any string `chunk_id` into a deterministic UUIDv5 for Qdrant point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"docchat:{chunk_id}"))


class QdrantVectorStore:
    """Async-friendly Qdrant vector store wrapping `qdrant-client` (query_points API)."""

    def __init__(
        self,
        *,
        collection_name: str,
        vector_dim: int,
        local_path: Path | None = None,
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._collection_name = collection_name
        self._vector_dim = vector_dim
        self._is_remote = bool(url)

        if url:
            logger.info("qdrant_connecting_remote", url=url, collection=collection_name)
            self._client = QdrantClient(url=url, api_key=api_key, timeout=30)
        elif local_path is not None:
            local_path.mkdir(parents=True, exist_ok=True)
            logger.info(
                "qdrant_opening_embedded_local",
                path=str(local_path),
                collection=collection_name,
            )
            self._client = QdrantClient(path=str(local_path))
        else:
            self._client = QdrantClient(":memory:")

        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create the Qdrant collection if absent (or recreate if vector_dim changed)."""
        exists = self._client.collection_exists(self._collection_name)
        if exists:
            info = self._client.get_collection(self._collection_name)
            existing_dim = getattr(info.config.params.vectors, "size", None)
            if existing_dim is not None and existing_dim != self._vector_dim:
                logger.warning(
                    "qdrant_dimension_mismatch_recreating",
                    existing_dim=existing_dim,
                    expected_dim=self._vector_dim,
                )
                self._client.delete_collection(self._collection_name)
                exists = False

        if not exists:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=qmodels.VectorParams(
                    size=self._vector_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )

        # Production Optimization: Create an explicit keyword payload index on
        # `doc_id` when running against remote Qdrant server/cloud so filtered
        # HNSW search runs in sub-millisecond time at millions of vectors!
        if self._is_remote:
            try:
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name="doc_id",
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                logger.debug("qdrant_payload_index_skipped", error=str(exc))

    def _upsert_sync(
        self, chunks: list[ChildChunk], embeddings: list[list[float]]
    ) -> None:
        points = [
            qmodels.PointStruct(
                id=_stable_uuid(chunk.chunk_id),
                vector=vec,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "parent_id": chunk.parent_id,
                    "doc_id": chunk.doc_id,
                    "document_name": chunk.document_name,
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number,
                    "section_title": chunk.section_title,
                    "text": chunk.text,
                    "enriched_text": chunk.enriched_text,
                    "token_count": chunk.token_count,
                },
            )
            for chunk, vec in zip(chunks, embeddings, strict=True)
        ]
        # Upsert in batches of 128 points for smooth memory & network behavior
        batch_size = 128
        for i in range(0, len(points), batch_size):
            self._client.upsert(
                collection_name=self._collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )

    async def upsert_chunks(
        self, chunks: list[ChildChunk], embeddings: list[list[float]]
    ) -> None:
        """Persist child chunks and their dense vectors into Qdrant."""
        if not chunks:
            return
        await asyncio.to_thread(self._upsert_sync, chunks, embeddings)

    def _search_sync(
        self,
        query_vector: list[float],
        top_k: int,
        doc_ids: list[str] | None,
    ) -> list[dict[str, Any]]:
        query_filter: qmodels.Filter | None = None
        if doc_ids:
            query_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id",
                        match=qmodels.MatchAny(any=doc_ids),
                    )
                ]
            )

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        )

        results: list[dict[str, Any]] = []
        for rank, point in enumerate(response.points, start=1):
            payload = dict(point.payload or {})
            results.append(
                {
                    "payload": payload,
                    "score": float(point.score),
                    "rank": rank,
                    "vector": point.vector,
                }
            )
        return results

    async def search(
        self,
        query_vector: list[float],
        top_k: int = 15,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run dense cosine similarity search with optional `doc_id` metadata filter."""
        return await asyncio.to_thread(self._search_sync, query_vector, top_k, doc_ids)

    def _delete_sync(self, doc_id: str) -> None:
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=qmodels.FilterSelector(
                filter=qmodels.Filter(
                    must=[
                        qmodels.FieldCondition(
                            key="doc_id",
                            match=qmodels.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    async def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vector points belonging to a removed document."""
        await asyncio.to_thread(self._delete_sync, doc_id)

    def count_points(self) -> int:
        info = self._client.get_collection(self._collection_name)
        return int(info.points_count or 0)

    def close(self) -> None:
        self._client.close()
