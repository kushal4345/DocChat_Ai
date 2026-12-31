"""
===============================================================================
SEMANTIC CACHE (Redis L1 Vector-Similarity Cache + Neon Corpus Versioning)
===============================================================================
RAG Learning Note:
Exact string caches (like Redis `GET md5(query)`) miss whenever a user phrases
the same question slightly differently:
  - "How does RRF combine BM25 and dense search?"
  - "How does Reciprocal Rank Fusion merge dense vectors with BM25?"

A **Semantic Cache** embeds the incoming query (itself accelerated by our L2
Redis Embedding Cache!) and computes cosine similarity against previously
answered queries stored in **Upstash Redis** under the key:

    docchat:v{corpus_version}:semcache:{config_fingerprint}

If `cos_sim >= threshold` (typically 0.95), we serve the verified response in
~15ms at ZERO LLM token cost!

Critical Production Safeguards:
1. **O(1) Stale-Data Invalidation**: Whenever ANY document is uploaded or
   deleted, `PostgresStore` atomically increments `corpus_version` in Neon.
   Because `corpus_version` is embedded directly in the Redis key prefix,
   uploading a revised PDF immediately switches to a clean cache namespace
   while old entries expire automatically via Redis TTL!
2. **Single Query Embedding Reuse**: `lookup()` returns `query_embedding` even
   on a cache miss so the Orchestrator passes that exact vector directly into
   `HybridRetriever`, eliminating a redundant embedding API call!
===============================================================================
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from app.models.schemas import ChatResponse, RetrievalConfig
from app.providers.base import EmbeddingProvider
from app.storage.redis_store import RedisCacheStore
from app.storage.relational_base import RelationalStore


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
        "web": config.enable_web_search,
        "docs": sorted(config.doc_ids) if config.doc_ids else None,
    }
    raw = json.dumps(relevant, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class SemanticCache:
    """Embedding-similarity cache backed by Upstash Redis with Neon corpus versioning."""

    def __init__(
        self,
        *,
        db_store: RelationalStore,
        redis_store: RedisCacheStore,
        embedding_provider: EmbeddingProvider,
        similarity_threshold: float = 0.95,
    ) -> None:
        self._db = db_store
        self._redis = redis_store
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
        version = await self._db.get_corpus_version()
        fingerprint = compute_config_fingerprint(config)
        entries = await self._redis.get_semantic_entries(version, fingerprint)
        if not entries:
            await self._redis.record_semantic_miss()
            return None, 0.0, query_vec

        q_arr = np.asarray(query_vec, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm == 0.0:
            await self._redis.record_semantic_miss()
            return None, 0.0, query_vec

        best_entry = None
        best_sim = -1.0
        for entry in entries:
            try:
                emb_val = entry.get("embedding")
                if isinstance(emb_val, str):
                    emb_val = json.loads(emb_val)
                c_vec = np.asarray(emb_val, dtype=np.float32)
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
            await self._redis.record_semantic_hit(
                version, fingerprint, str(best_entry["id"])
            )
            cached = ChatResponse.model_validate_json(best_entry["response_json"])
            cached.cache_hit = True
            return cached, round(best_sim, 4), query_vec

        await self._redis.record_semantic_miss()
        return None, round(max(0.0, best_sim), 4), query_vec

    async def store(
        self,
        *,
        query: str,
        config: RetrievalConfig,
        query_embedding: list[float],
        response: ChatResponse,
    ) -> None:
        """Persist a verified response into the Redis semantic cache."""
        version = await self._db.get_corpus_version()
        fingerprint = compute_config_fingerprint(config)
        await self._redis.put_semantic_entry(
            corpus_version=version,
            config_fingerprint=fingerprint,
            query=query,
            embedding=query_embedding,
            response_json=response.model_dump_json(),
        )
