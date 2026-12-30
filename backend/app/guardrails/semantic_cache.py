"""
===============================================================================
SEMANTIC CACHE (Embedding Similarity Cache with Corpus-Version Invalidation)
===============================================================================
RAG Learning Note:
Exact string caches (like Redis `GET md5(query)`) miss whenever a user phrases
the same question slightly differently:
  - "How does RRF combine BM25 and dense search?"
  - "How does Reciprocal Rank Fusion merge dense vectors with BM25?"

A **Semantic Cache** embeds the incoming query and computes cosine similarity
against previously answered queries in the same `(corpus_version, config)`
bucket. If `cos_sim >= threshold` (typically 0.95), we serve the verified
response in ~15ms at ZERO LLM token cost!

Critical Production Safeguard — Stale-Data Prevention:
Whenever ANY document is uploaded or deleted, `SQLiteStore` increments
`corpus_version`. Because cache lookups filter strictly by `corpus_version`,
uploading a revised PDF invalidates old cached answers automatically!
===============================================================================
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from app.models.schemas import ChatResponse, RetrievalConfig
from app.providers.base import EmbeddingProvider
from app.storage.sqlite_store import SQLiteStore


def compute_config_fingerprint(config: RetrievalConfig) -> str:
    """Hash retrieval knobs + doc filter so different RAG Lab configs never collide."""
    relevant = {
        "mode": config.retrieval_mode.value,
        "dw": config.dense_weight,
        "sw": config.sparse_weight,
        "rrf_k": config.rrf_k,
        "rk": config.rerank_top_k,
        "reranker": config.reranker_backend.value,
        "mmr": config.enable_mmr,
        "parent": config.enable_parent_expansion,
        "lim": config.enable_lost_in_middle,
        "crag": config.enable_crag,
        "self_rag": config.enable_self_rag,
        "docs": sorted(config.doc_ids) if config.doc_ids else None,
    }
    raw = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class SemanticCache:
    """Embedding-similarity cache backed by SQLite with automatic corpus invalidation."""

    def __init__(
        self,
        *,
        sqlite_store: SQLiteStore,
        embedding_provider: EmbeddingProvider,
        similarity_threshold: float = 0.95,
    ) -> None:
        self._sqlite = sqlite_store
        self._embeddings = embedding_provider
        self._threshold = similarity_threshold

    async def lookup(
        self,
        query: str,
        config: RetrievalConfig,
    ) -> tuple[ChatResponse | None, float, list[float]]:
        """
        Check whether a semantically equivalent query already has a cached answer.
        Returns `(cached_response_or_None, best_similarity, query_embedding)`.
        """
        query_vec = await self._embeddings.embed_query(query)
        version = await self._sqlite.get_corpus_version()
        fingerprint = compute_config_fingerprint(config)
        entries = await self._sqlite.get_cache_entries(version, fingerprint)
        if not entries:
            return None, 0.0, query_vec

        q_arr = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            return None, 0.0, query_vec

        best_entry = None
        best_sim = -1.0
        for entry in entries:
            try:
                c_vec = np.asarray(json.loads(entry["embedding_json"]), dtype=np.float32)
            except Exception:
                continue
            if c_vec.shape != q_arr.shape:
                continue
            denom = q_norm * float(np.linalg.norm(c_vec))
            sim = float(np.dot(q_arr, c_vec) / denom) if denom > 0.0 else 0.0
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self._threshold:
            await self._sqlite.increment_cache_hit(int(best_entry["id"]))
            cached = ChatResponse.model_validate_json(best_entry["response_json"])
            cached.cache_hit = True
            return cached, round(best_sim, 4), query_vec

        return None, round(max(0.0, best_sim), 4), query_vec

    async def store(
        self,
        *,
        query: str,
        config: RetrievalConfig,
        query_embedding: list[float],
        response: ChatResponse,
    ) -> None:
        """Persist a verified response into the semantic cache."""
        version = await self._sqlite.get_corpus_version()
        fingerprint = compute_config_fingerprint(config)
        await self._sqlite.put_cache_entry(
            query=query,
            config_fingerprint=fingerprint,
            corpus_version=version,
            embedding=query_embedding,
            response_json=response.model_dump_json(),
        )
