"""
===============================================================================
REDIS-BACKED L2 EMBEDDING CACHE DECORATOR (`CachedEmbeddingProvider`)
===============================================================================
RAG Learning Note:
Dense embeddings are deterministic functions of `(provider, dimension, task_type, text)`.
Without an embedding cache:
  - Re-indexing an edited document re-embeds every unchanged paragraph.
  - Asking the same (or similar) question repeatedly pays embedding API latency
    and quota every single time.
  - Running a 10-question RAGAS benchmark 5 times while tuning `dense_weight`
    or `rerank_top_k` re-embeds the exact same 10 queries 5 times!

With `CachedEmbeddingProvider` wrapping ANY `EmbeddingProvider`:
  1. Compute SHA-256 cache keys scoped by `(provider_name, dimension, task_type)`.
     Notice `task_type` (`doc` vs `query`) is included so asymmetric models like
     Gemini (`RETRIEVAL_DOCUMENT` vs `RETRIEVAL_QUERY`) NEVER collide!
  2. Perform ONE batched Redis `MGET` lookup (~5ms).
  3. Deduplicate & send ONLY cache misses to the underlying API (`embed_texts`).
  4. Write newly computed vectors back to Upstash Redis in one pipelined `SETEX`
     (7-day TTL) and return all vectors in exact original input order!
===============================================================================
"""

from __future__ import annotations

import hashlib

from app.providers.base import EmbeddingProvider
from app.storage.redis_store import RedisCacheStore


class CachedEmbeddingProvider(EmbeddingProvider):
    """Transparent L2 Redis cache wrapper around any `EmbeddingProvider`."""

    def __init__(
        self,
        inner: EmbeddingProvider,
        redis_store: RedisCacheStore,
        ttl_seconds: int = 604_800,
    ) -> None:
        self._inner = inner
        self._redis = redis_store
        self._ttl = ttl_seconds

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def _make_key(self, task_type: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"docchat:emb:{self.provider_name}:{self.dimension}:{task_type}:{digest}"

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed document passages, serving cache hits from Redis L2."""
        if not texts:
            return []

        keys = [self._make_key("doc", t) for t in texts]
        unique_keys = list(dict.fromkeys(keys))
        cached = await self._redis.get_embeddings(unique_keys)

        # Collect unique uncached texts to minimize external API calls
        missing_key_to_text: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in cached and key not in missing_key_to_text:
                missing_key_to_text[key] = text

        if missing_key_to_text:
            missing_keys = list(missing_key_to_text.keys())
            missing_texts = [missing_key_to_text[k] for k in missing_keys]
            computed = await self._inner.embed_texts(missing_texts)

            newly_computed = dict(zip(missing_keys, computed, strict=True))
            cached.update(newly_computed)
            await self._redis.set_embeddings(newly_computed, ttl_seconds=self._ttl)

        return [cached[k] for k in keys]

    async def embed_query(self, query: str) -> list[float]:
        """Embed a single search query using asymmetric `query` namespace in Redis."""
        key = self._make_key("query", query)
        cached = await self._redis.get_embeddings([key])
        if key in cached:
            return cached[key]

        vector = await self._inner.embed_query(query)
        await self._redis.set_embeddings({key: vector}, ttl_seconds=self._ttl)
        return vector
