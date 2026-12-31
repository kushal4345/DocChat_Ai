"""
===============================================================================
HYBRID SEARCH + WEIGHTED RECIPROCAL RANK FUSION (RRF) + EMBEDDING REUSE
===============================================================================
RAG Learning Note:
How do we combine results from Dense Vector Search (cosine similarity in [-1, 1])
and Sparse Lexical Search (BM25 score in [0, infinity))?

Naive score averaging fails because the two distributions have completely
different scales and variances! Instead, production search systems (Elasticsearch,
Qdrant, Azure AI Search, Weaviate) use **Reciprocal Rank Fusion (RRF)**
(Cormack, Clarke, & Buettcher, 2009):

    RRF_score(doc) = sum_{list L}  weight_L / (k + rank_L(doc))

Production Performance Optimizations Built In:
1. **Single Query-Embedding Reuse**:
   If the Semantic Cache already embedded the user's query a millisecond ago,
   pass `precomputed_embeddings={query: query_vec}` straight into `retrieve()`.
   We skip calling the embedding API a second time!
2. **Asymmetric HyDE Document Embedding**:
   A HyDE passage is written like a *document paragraph*, not a short question!
   So we embed HyDE using `embed_texts([hyde_passage])` (`RETRIEVAL_DOCUMENT`)
   while embedding search questions with `embed_query(...)` (`RETRIEVAL_QUERY`)!
3. **Full Concurrency**:
   Every Dense vector lookup and every BM25 search executes concurrently via
   `asyncio.gather(...)`, backed by our Upstash Redis L2 Embedding Cache!
===============================================================================
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.models.schemas import RetrievalConfig, RetrievalMode, RetrievedChunk
from app.providers.base import EmbeddingProvider
from app.storage.bm25_store import BM25Store
from app.storage.vector_store import QdrantVectorStore


def fuse_with_rrf(
    ranked_lists: list[tuple[str, float, list[dict[str, Any]]]],
    *,
    rrf_k: int = 60,
    top_k: int = 15,
) -> list[RetrievedChunk]:
    """
    Fuse any number of ranked retrieval lists via Weighted Reciprocal Rank Fusion.

    Each element of `ranked_lists` is `(method_name, weight, hits)`:
    - `method_name`: "dense" or "bm25"
    - `weight`: modality weight (e.g., 0.6 for dense, 0.4 for bm25)
    - `hits`: list of dicts `{payload, score, rank}` ordered best-first
    """
    by_chunk: dict[str, dict[str, Any]] = {}

    for method, weight, hits in ranked_lists:
        if weight <= 0.0 or not hits:
            continue
        for hit in hits:
            payload = hit["payload"]
            chunk_id = payload["chunk_id"]
            rank = int(hit["rank"])
            raw_score = float(hit["score"])

            if chunk_id not in by_chunk:
                by_chunk[chunk_id] = {
                    "payload": payload,
                    "rrf_score": 0.0,
                    "dense_score": None,
                    "sparse_score": None,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "methods": [],
                }

            entry = by_chunk[chunk_id]
            # Core RRF update formula
            entry["rrf_score"] += weight / (rrf_k + rank)

            if method not in entry["methods"]:
                entry["methods"].append(method)

            if method == "dense":
                if entry["dense_score"] is None or raw_score > entry["dense_score"]:
                    entry["dense_score"] = round(raw_score, 4)
                if entry["dense_rank"] is None or rank < entry["dense_rank"]:
                    entry["dense_rank"] = rank
            elif method == "bm25":
                if entry["sparse_score"] is None or raw_score > entry["sparse_score"]:
                    entry["sparse_score"] = round(raw_score, 4)
                if entry["sparse_rank"] is None or rank < entry["sparse_rank"]:
                    entry["sparse_rank"] = rank

    if not by_chunk:
        return []

    sorted_entries = sorted(
        by_chunk.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )[:top_k]

    # Normalize RRF score to [0, 1] relative to the top fused candidate so
    # downstream thresholding and UI score bars are intuitive.
    max_rrf = sorted_entries[0]["rrf_score"] or 1.0

    chunks: list[RetrievedChunk] = []
    for item in sorted_entries:
        p = item["payload"]
        norm_score = round(item["rrf_score"] / max_rrf, 4)
        chunks.append(
            RetrievedChunk(
                chunk_id=p["chunk_id"],
                parent_id=p["parent_id"],
                doc_id=p["doc_id"],
                document_name=p["document_name"],
                page_number=int(p["page_number"]),
                section_title=p["section_title"],
                text=p["text"],
                context_text=p["text"],  # Expanded to ParentChunk later in ContextBuilder
                dense_score=item["dense_score"],
                sparse_score=item["sparse_score"],
                dense_rank=item["dense_rank"],
                sparse_rank=item["sparse_rank"],
                rrf_score=round(item["rrf_score"], 5),
                final_score=norm_score,
                retrieval_methods=item["methods"],
            )
        )
    return chunks


class HybridRetriever:
    """Executes parallel Dense (Qdrant) + Sparse (BM25) search with RRF Fusion."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store: QdrantVectorStore,
        bm25_store: BM25Store,
    ) -> None:
        self._embeddings = embedding_provider
        self._vectors = vector_store
        self._bm25 = bm25_store

    async def _dense_for_query(
        self,
        text: str,
        top_k: int,
        doc_ids: list[str] | None,
        precomputed: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        q_vec = (
            precomputed
            if precomputed is not None
            else await self._embeddings.embed_query(text)
        )
        return await self._vectors.search(q_vec, top_k=top_k, doc_ids=doc_ids)

    async def _dense_for_hyde(
        self, hyde_passage: str, top_k: int, doc_ids: list[str] | None
    ) -> list[dict[str, Any]]:
        # HyDE generates a synthetic *document* passage -> embed in DOCUMENT space!
        vectors = await self._embeddings.embed_texts([hyde_passage])
        return await self._vectors.search(vectors[0], top_k=top_k, doc_ids=doc_ids)

    async def retrieve(
        self,
        *,
        queries: list[str],
        config: RetrievalConfig,
        hyde_passage: str | None = None,
        precomputed_embeddings: dict[str, list[float]] | None = None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """
        Run retrieval according to `config.retrieval_mode` (`hybrid`, `dense`, or `sparse`)
        across all provided search queries (plus optional HyDE passage for dense).
        Reuses any vectors already present in `precomputed_embeddings` (e.g. from
        Semantic Cache lookup) to save an embedding API round-trip!
        """
        clean_queries = [q.strip() for q in queries if q.strip()]
        if not clean_queries:
            return [], {
                "dense_hits": 0,
                "bm25_hits": 0,
                "fused_candidates": 0,
                "reused_query_embedding": False,
            }

        mode = config.retrieval_mode
        use_dense = mode in (RetrievalMode.HYBRID, RetrievalMode.DENSE)
        use_sparse = mode in (RetrievalMode.HYBRID, RetrievalMode.SPARSE)

        per_list_k = max(config.retrieval_top_k, 12)
        num_q = len(clean_queries)

        # Normalize precomputed lookup keys (trimmed + case-insensitive fallback)
        pre_map: dict[str, list[float]] = {}
        if precomputed_embeddings:
            for k, v in precomputed_embeddings.items():
                pre_map[k.strip()] = v
                pre_map[k.strip().lower()] = v

        reused_count = 0
        tasks: list[tuple[str, float, Any]] = []

        if use_dense:
            w_dense = (1.0 if mode == RetrievalMode.DENSE else config.dense_weight) / max(
                1, num_q + (1 if hyde_passage else 0)
            )
            for q in clean_queries:
                cached_vec = pre_map.get(q) or pre_map.get(q.lower())
                if cached_vec is not None:
                    reused_count += 1
                tasks.append(
                    (
                        "dense",
                        w_dense,
                        self._dense_for_query(q, per_list_k, config.doc_ids, cached_vec),
                    )
                )
            if hyde_passage:
                tasks.append(
                    (
                        "dense",
                        w_dense * 1.15,  # Slight boost for document-aligned HyDE vector
                        self._dense_for_hyde(hyde_passage, per_list_k, config.doc_ids),
                    )
                )

        if use_sparse:
            w_sparse = (1.0 if mode == RetrievalMode.SPARSE else config.sparse_weight) / max(
                1, num_q
            )
            for q in clean_queries:
                tasks.append(
                    ("bm25", w_sparse, self._bm25.search(q, top_k=per_list_k, doc_ids=config.doc_ids))
                )

        # Run every Dense & BM25 search concurrently!
        raw_results = await asyncio.gather(*(t[2] for t in tasks))

        ranked_lists: list[tuple[str, float, list[dict[str, Any]]]] = []
        dense_total = 0
        bm25_total = 0

        for (method, weight, _), hits in zip(tasks, raw_results, strict=True):
            ranked_lists.append((method, weight, hits))
            if method == "dense":
                dense_total += len(hits)
            else:
                bm25_total += len(hits)

        fused = fuse_with_rrf(
            ranked_lists,
            rrf_k=config.rrf_k,
            top_k=config.retrieval_top_k,
        )

        # Count chunks confirmed by BOTH dense and sparse (hybrid consensus!)
        both_count = sum(
            1 for ch in fused if "dense" in ch.retrieval_methods and "bm25" in ch.retrieval_methods
        )

        diagnostics = {
            "mode": mode.value,
            "query_count": num_q,
            "hyde_used": bool(hyde_passage),
            "reused_query_embedding": reused_count > 0,
            "dense_hits": dense_total,
            "bm25_hits": bm25_total,
            "hybrid_consensus_chunks": both_count,
            "fused_candidates": len(fused),
        }
        return fused, diagnostics
