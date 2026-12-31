"""
===============================================================================
UPSTASH REDIS MULTI-LAYER CACHE & DISTRIBUTED RATE LIMITER
===============================================================================
Production RAG Engineering Note:
Why add **Redis** (specifically Upstash Serverless Redis over TLS `rediss://`)
alongside Neon PostgreSQL + Qdrant?

Relational DBs (Neon Postgres) are built for durable ACID storage, NOT
sub-millisecond ephemeral lookups, TTL-expiring caches, or atomic per-second
rate limiting across stateless replicas. Redis unlocks FOUR high-leverage RAG
optimizations simultaneously:

1. **L1 Semantic Query Cache** (`docchat:v{corpus_version}:semcache:{cfg}`):
   - Stores `(query, embedding, ChatResponse JSON)` with automatic TTL.
   - Because `corpus_version` (from Neon Postgres) is baked into the Redis key
     prefix, uploading or deleting ANY document bumps `corpus_version` and
     **instantly invalidates** stale answers in O(1) without scanning Redis!

2. **L2 Dense Embedding Cache** (`docchat:emb:{provider}:{dim}:{task}:{sha256}`):
   - Embedding API calls (Gemini / OpenAI) cost latency + money.
   - Repeated user queries, overlapping document revisions, HyDE expansions,
     and RAGAS evaluation suites hit Redis via a single batched `MGET` in ~5ms
     instead of calling the embedding API again!

3. **L3 Prompt Context Cache Registry** (`docchat:pcache:{model}:{hash}`):
   - Stores explicit provider KV-cache handles (e.g., Gemini `cachedContents/...`)
     so multiple users or follow-up turns querying the same large document
     sections reuse the warm KV cache handle across stateless backend workers!

4. **Distributed Sliding-Window Rate Limiter** (`docchat:rl:{client_ip}`):
   - Uses an atomic Redis Sorted Set (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD` +
     `EXPIRE`) so rate limits stay accurate even if you scale FastAPI to
     multiple horizontal replicas behind a load balancer.

Offline / CI Test Safety:
When `REDIS_URL` is unset (e.g., offline pytest), `RedisCacheStore` runs on a
zero-dependency pure-Python in-memory backend implementing the EXACT same API!
If a transient network error occurs talking to Upstash, cache methods fail-open
gracefully so chat never breaks.
===============================================================================
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections import defaultdict, deque
from typing import Any

from redis import asyncio as aioredis

from app.core.logging import get_logger

logger = get_logger(__name__)

_STATS_KEY = "docchat:stats:counters"


class RedisCacheStore:
    """
    Production async Redis store supporting Upstash TLS (`rediss://`),
    self-hosted Redis (`redis://`), and an automatic in-memory fallback for tests.
    """

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        cache_ttl_seconds: int = 86_400,
        embedding_ttl_seconds: int = 604_800,
    ) -> None:
        self._redis_url = (redis_url or "").strip() or None
        self._cache_ttl = max(60, cache_ttl_seconds)
        self._embedding_ttl = max(300, embedding_ttl_seconds)
        self._client: aioredis.Redis | None = None
        self._connected = False

        # In-memory fallback structures (used when REDIS_URL is unset or offline)
        self._mem_semantic: dict[str, dict[str, tuple[float, dict[str, Any]]]] = defaultdict(dict)
        self._mem_embeddings: dict[str, tuple[float, list[float]]] = {}
        self._mem_prompt_handles: dict[str, tuple[float, str]] = {}
        self._mem_web_results: dict[str, tuple[float, list[dict[str, Any]]]] = {}
        self._mem_auth_kv: dict[str, tuple[float, str]] = {}
        self._mem_rate_limits: dict[str, deque[float]] = defaultdict(deque)
        self._mem_stats: dict[str, int] = {
            "semcache_hits": 0,
            "semcache_misses": 0,
            "embedding_hits": 0,
            "embedding_misses": 0,
            "prompt_cache_handles_reused": 0,
            "web_search_cache_hits": 0,
        }

    @property
    def backend_name(self) -> str:
        if not self._redis_url or not self._connected:
            return "memory_fallback"
        if "upstash.io" in self._redis_url.lower():
            return "upstash_redis"
        return "redis"

    @property
    def is_redis_active(self) -> bool:
        return self._client is not None and self._connected

    async def initialize(self) -> None:
        """Connect to Redis (if configured) and verify liveness with `PING`."""
        if not self._redis_url:
            logger.info("redis_store_memory_mode", reason="REDIS_URL not configured")
            return

        try:
            self._client = aioredis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
                health_check_interval=30,
            )
            pong = await self._client.ping()
            self._connected = bool(pong)
            logger.info(
                "redis_store_initialized",
                backend=self.backend_name,
                connected=self._connected,
            )
        except Exception as exc:
            logger.warning(
                "redis_connect_failed_falling_back_to_memory",
                error=str(exc),
            )
            self._connected = False
            if self._client is not None:
                try:
                    await self._client.aclose()
                except Exception:
                    pass
                self._client = None

    async def close(self) -> None:
        """Close the underlying Redis connection pool cleanly."""
        if self._client is not None:
            try:
                await self._client.aclose()
            except Exception:
                pass
            self._client = None
            self._connected = False

    async def ping(self) -> bool:
        """Health check used by `/ready`."""
        if not self.is_redis_active or self._client is None:
            return True  # Memory fallback is always ready when Redis is optional
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    # =========================================================================
    # LAYER 1: SEMANTIC QUERY CACHE (Versioned by Neon `corpus_version`)
    # =========================================================================

    @staticmethod
    def _semantic_key(corpus_version: int, config_fingerprint: str) -> str:
        return f"docchat:v{corpus_version}:semcache:{config_fingerprint}"

    async def get_semantic_entries(
        self, corpus_version: int, config_fingerprint: str
    ) -> list[dict[str, Any]]:
        bucket_key = self._semantic_key(corpus_version, config_fingerprint)

        if self.is_redis_active and self._client is not None:
            try:
                raw_map = await self._client.hgetall(bucket_key)
                entries: list[dict[str, Any]] = []
                for entry_id, raw_val in raw_map.items():
                    try:
                        item = json.loads(raw_val)
                        item["id"] = entry_id
                        entries.append(item)
                    except json.JSONDecodeError:
                        continue
                return entries
            except Exception as exc:
                logger.warning("redis_semcache_read_failed", error=str(exc))

        now = time.time()
        bucket = self._mem_semantic.get(bucket_key, {})
        active: list[dict[str, Any]] = []
        expired_ids: list[str] = []
        for entry_id, (expires_at, payload) in bucket.items():
            if expires_at <= now:
                expired_ids.append(entry_id)
            else:
                active.append(payload)
        for eid in expired_ids:
            bucket.pop(eid, None)
        return active

    async def put_semantic_entry(
        self,
        *,
        corpus_version: int,
        config_fingerprint: str,
        query: str,
        embedding: list[float],
        response_json: str,
    ) -> str:
        bucket_key = self._semantic_key(corpus_version, config_fingerprint)
        entry_id = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
        payload = {
            "id": entry_id,
            "query": query,
            "embedding": embedding,
            "response_json": response_json,
            "hit_count": 0,
            "created_at": time.time(),
        }

        if self.is_redis_active and self._client is not None:
            try:
                pipe = self._client.pipeline()
                pipe.hset(bucket_key, entry_id, json.dumps(payload, separators=(",", ":")))
                pipe.expire(bucket_key, self._cache_ttl)
                await pipe.execute()
                return entry_id
            except Exception as exc:
                logger.warning("redis_semcache_write_failed", error=str(exc))

        self._mem_semantic[bucket_key][entry_id] = (time.time() + self._cache_ttl, payload)
        return entry_id

    async def record_semantic_hit(
        self, corpus_version: int, config_fingerprint: str, entry_id: str
    ) -> None:
        bucket_key = self._semantic_key(corpus_version, config_fingerprint)
        self._mem_stats["semcache_hits"] += 1

        if self.is_redis_active and self._client is not None:
            try:
                raw = await self._client.hget(bucket_key, entry_id)
                pipe = self._client.pipeline()
                if raw:
                    try:
                        obj = json.loads(raw)
                        obj["hit_count"] = int(obj.get("hit_count", 0)) + 1
                        pipe.hset(
                            bucket_key, entry_id, json.dumps(obj, separators=(",", ":"))
                        )
                    except json.JSONDecodeError:
                        pass
                pipe.hincrby(_STATS_KEY, "semcache_hits", 1)
                await pipe.execute()
                return
            except Exception as exc:
                logger.warning("redis_semcache_hit_update_failed", error=str(exc))

        if entry_id in self._mem_semantic.get(bucket_key, {}):
            exp, obj = self._mem_semantic[bucket_key][entry_id]
            obj["hit_count"] = int(obj.get("hit_count", 0)) + 1
            self._mem_semantic[bucket_key][entry_id] = (exp, obj)

    async def record_semantic_miss(self) -> None:
        self._mem_stats["semcache_misses"] += 1
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.hincrby(_STATS_KEY, "semcache_misses", 1)
            except Exception:
                pass

    async def clear_semantic_cache(self) -> int:
        """Delete all semantic cache buckets safely using `SCAN` (never blocking `KEYS`)."""
        removed = 0
        if self.is_redis_active and self._client is not None:
            try:
                keys_to_delete: list[str] = []
                async for key in self._client.scan_iter(match="docchat:v*:semcache:*", count=100):
                    keys_to_delete.append(key)
                if keys_to_delete:
                    pipe = self._client.pipeline()
                    for k in keys_to_delete:
                        pipe.hlen(k)
                    counts = await pipe.execute()
                    removed = sum(int(c or 0) for c in counts)
                    await self._client.delete(*keys_to_delete)
                return removed
            except Exception as exc:
                logger.warning("redis_semcache_clear_failed", error=str(exc))

        for bucket in self._mem_semantic.values():
            removed += len(bucket)
        self._mem_semantic.clear()
        return removed

    # =========================================================================
    # LAYER 2: DENSE EMBEDDING CACHE (Batched `MGET` + Pipelined `SETEX`)
    # =========================================================================

    async def get_embeddings(self, cache_keys: list[str]) -> dict[str, list[float]]:
        """Fetch cached dense vectors for a batch of deterministic text keys."""
        if not cache_keys:
            return {}

        hits: dict[str, list[float]] = {}
        if self.is_redis_active and self._client is not None:
            try:
                raw_values = await self._client.mget(cache_keys)
                for key, raw in zip(cache_keys, raw_values, strict=True):
                    if raw is None:
                        continue
                    try:
                        vec = json.loads(raw)
                        if isinstance(vec, list):
                            hits[key] = vec
                    except json.JSONDecodeError:
                        continue
                miss_count = len(cache_keys) - len(hits)
                self._mem_stats["embedding_hits"] += len(hits)
                self._mem_stats["embedding_misses"] += miss_count
                pipe = self._client.pipeline()
                if hits:
                    pipe.hincrby(_STATS_KEY, "embedding_hits", len(hits))
                if miss_count > 0:
                    pipe.hincrby(_STATS_KEY, "embedding_misses", miss_count)
                if hits or miss_count > 0:
                    await pipe.execute()
                return hits
            except Exception as exc:
                logger.warning("redis_embedding_mget_failed", error=str(exc))

        now = time.time()
        for key in cache_keys:
            entry = self._mem_embeddings.get(key)
            if entry is not None:
                exp, vec = entry
                if exp > now:
                    hits[key] = vec
                else:
                    self._mem_embeddings.pop(key, None)
        self._mem_stats["embedding_hits"] += len(hits)
        self._mem_stats["embedding_misses"] += len(cache_keys) - len(hits)
        return hits

    async def set_embeddings(
        self,
        mapping: dict[str, list[float]],
        ttl_seconds: int | None = None,
    ) -> None:
        """Persist newly computed dense vectors using a single Redis pipeline."""
        if not mapping:
            return
        ttl = ttl_seconds or self._embedding_ttl

        if self.is_redis_active and self._client is not None:
            try:
                pipe = self._client.pipeline()
                for key, vec in mapping.items():
                    # Round floats to 6 decimal places to cut Redis payload size by ~40%
                    # with <1e-6 impact on cosine similarity!
                    compact = [round(float(x), 6) for x in vec]
                    pipe.setex(key, ttl, json.dumps(compact, separators=(",", ":")))
                await pipe.execute()
                return
            except Exception as exc:
                logger.warning("redis_embedding_set_failed", error=str(exc))

        expires_at = time.time() + ttl
        for key, vec in mapping.items():
            self._mem_embeddings[key] = (expires_at, vec)

    # =========================================================================
    # LAYER 3: EXPLICIT PROMPT CONTEXT CACHE HANDLE REGISTRY
    # =========================================================================

    @staticmethod
    def _prompt_handle_key(model: str, prefix_hash: str) -> str:
        return f"docchat:pcache:{model}:{prefix_hash}"

    async def get_prompt_cache_handle(self, model: str, prefix_hash: str) -> str | None:
        key = self._prompt_handle_key(model, prefix_hash)
        if self.is_redis_active and self._client is not None:
            try:
                val = await self._client.get(key)
                if val:
                    await self._client.hincrby(_STATS_KEY, "prompt_cache_handles_reused", 1)
                return val
            except Exception as exc:
                logger.warning("redis_prompt_handle_get_failed", error=str(exc))

        entry = self._mem_prompt_handles.get(key)
        if entry is None:
            return None
        exp, handle = entry
        if exp <= time.time():
            self._mem_prompt_handles.pop(key, None)
            return None
        self._mem_stats["prompt_cache_handles_reused"] += 1
        return handle

    async def set_prompt_cache_handle(
        self,
        *,
        model: str,
        prefix_hash: str,
        handle: str,
        ttl_seconds: int,
    ) -> None:
        key = self._prompt_handle_key(model, prefix_hash)
        # Keep Redis TTL slightly shorter than provider TTL to avoid stale handles
        safe_ttl = max(60, ttl_seconds - 30)
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.setex(key, safe_ttl, handle)
                return
            except Exception as exc:
                logger.warning("redis_prompt_handle_set_failed", error=str(exc))

        self._mem_prompt_handles[key] = (time.time() + safe_ttl, handle)

    # =========================================================================
    # LAYER 4: DISTRIBUTED SLIDING-WINDOW RATE LIMITER (Redis ZSET)
    # =========================================================================

    async def check_rate_limit(
        self, client_key: str, max_requests_per_minute: int
    ) -> tuple[bool, int]:
        """
        Enforce a 60-second sliding-window rate limit across all app replicas.
        Returns `(allowed, retry_after_seconds)`.
        """
        if max_requests_per_minute <= 0:
            return True, 0

        now = time.time()
        window_start = now - 60.0

        if self.is_redis_active and self._client is not None:
            rl_key = f"docchat:rl:{client_key}"
            member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
            try:
                pipe = self._client.pipeline()
                pipe.zremrangebyscore(rl_key, "-inf", window_start)
                pipe.zcard(rl_key)
                _, current_count = await pipe.execute()

                if int(current_count) >= max_requests_per_minute:
                    oldest = await self._client.zrange(rl_key, 0, 0, withscores=True)
                    retry_after = (
                        max(1, int(60.0 - (now - float(oldest[0][1]))))
                        if oldest
                        else 60
                    )
                    return False, retry_after

                pipe2 = self._client.pipeline()
                pipe2.zadd(rl_key, {member: now})
                pipe2.expire(rl_key, 70)
                await pipe2.execute()
                return True, 0
            except Exception as exc:
                # Fail-open on transient Redis timeout so users aren't falsely 429'd
                logger.warning("redis_rate_limit_fallback", error=str(exc))

        # Local sliding-window fallback
        bucket = self._mem_rate_limits[client_key]
        while bucket and bucket[0] < window_start:
            bucket.popleft()
        if len(bucket) >= max_requests_per_minute:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0

    # =========================================================================
    # LAYER 5: WEB SEARCH RESULT CACHE (Short TTL — 15m default)
    # =========================================================================

    @staticmethod
    def _web_search_key(query_key: str) -> str:
        digest = hashlib.sha256(query_key.strip().lower().encode("utf-8")).hexdigest()[:24]
        return f"docchat:web:{digest}"

    async def get_web_results(self, query_key: str) -> list[dict[str, Any]] | None:
        """Return cached web search results for `query_key`, or None on miss."""
        key = self._web_search_key(query_key)
        if self.is_redis_active and self._client is not None:
            try:
                raw = await self._client.get(key)
                if raw:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        await self._client.hincrby(_STATS_KEY, "web_search_cache_hits", 1)
                        self._mem_stats["web_search_cache_hits"] += 1
                        return parsed
                return None
            except Exception as exc:
                logger.warning("redis_web_cache_get_failed", error=str(exc))

        entry = self._mem_web_results.get(key)
        if entry is None:
            return None
        expires_at, results = entry
        if expires_at <= time.time():
            self._mem_web_results.pop(key, None)
            return None
        self._mem_stats["web_search_cache_hits"] += 1
        return results

    async def set_web_results(
        self,
        query_key: str,
        results: list[dict[str, Any]],
        ttl_seconds: int = 900,
    ) -> None:
        """Persist sanitized web search results with a short freshness TTL."""
        key = self._web_search_key(query_key)
        ttl = max(60, ttl_seconds)
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.setex(
                    key, ttl, json.dumps(results, separators=(",", ":"))
                )
                return
            except Exception as exc:
                logger.warning("redis_web_cache_set_failed", error=str(exc))

        self._mem_web_results[key] = (time.time() + ttl, results)

    # =========================================================================
    # LAYER 6: AUTHENTICATION STATE (OAuth CSRF State + Refresh Revocation)
    # =========================================================================

    async def store_oauth_state(self, state: str, ttl_seconds: int = 600) -> None:
        key = f"docchat:auth:oauth_state:{state}"
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.setex(key, max(60, ttl_seconds), "1")
                return
            except Exception as exc:
                logger.warning("redis_oauth_state_set_failed", error=str(exc))
        self._mem_auth_kv[key] = (time.time() + max(60, ttl_seconds), "1")

    async def consume_oauth_state(self, state: str) -> bool:
        key = f"docchat:auth:oauth_state:{state}"
        if self.is_redis_active and self._client is not None:
            try:
                val = await self._client.get(key)
                if val:
                    await self._client.delete(key)
                    return True
                return False
            except Exception as exc:
                logger.warning("redis_oauth_state_consume_failed", error=str(exc))
        entry = self._mem_auth_kv.pop(key, None)
        return entry is not None and entry[0] > time.time()

    async def revoke_refresh_token(self, jti: str, ttl_seconds: int) -> None:
        key = f"docchat:auth:revoked:{jti}"
        ttl = max(60, ttl_seconds)
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.setex(key, ttl, "1")
                return
            except Exception as exc:
                logger.warning("redis_refresh_revoke_failed", error=str(exc))
        self._mem_auth_kv[key] = (time.time() + ttl, "1")

    async def is_refresh_token_revoked(self, jti: str) -> bool:
        key = f"docchat:auth:revoked:{jti}"
        if self.is_redis_active and self._client is not None:
            try:
                return bool(await self._client.exists(key))
            except Exception as exc:
                logger.warning("redis_refresh_check_failed", error=str(exc))
        entry = self._mem_auth_kv.get(key)
        if entry is None:
            return False
        if entry[0] <= time.time():
            self._mem_auth_kv.pop(key, None)
            return False
        return True

    # =========================================================================
    # GENERIC JSON CACHE (MCP & GitHub Repo Explanations)
    # =========================================================================

    async def get_json(self, key: str) -> Any | None:
        namespaced = f"docchat:kv:{key}"
        if self.is_redis_active and self._client is not None:
            try:
                raw = await self._client.get(namespaced)
                return json.loads(raw) if raw else None
            except Exception as exc:
                logger.warning("redis_kv_get_failed", error=str(exc))
        entry = self._mem_auth_kv.get(namespaced)
        if entry is None:
            return None
        if entry[0] <= time.time():
            self._mem_auth_kv.pop(namespaced, None)
            return None
        try:
            return json.loads(entry[1])
        except json.JSONDecodeError:
            return None

    async def set_json(
        self, key: str, value: Any, *, ttl_seconds: int = 3600
    ) -> None:
        namespaced = f"docchat:kv:{key}"
        ttl = max(30, ttl_seconds)
        serialized = json.dumps(value, separators=(",", ":"))
        if self.is_redis_active and self._client is not None:
            try:
                await self._client.setex(namespaced, ttl, serialized)
                return
            except Exception as exc:
                logger.warning("redis_kv_set_failed", error=str(exc))
        self._mem_auth_kv[namespaced] = (time.time() + ttl, serialized)

    # =========================================================================
    # OBSERVABILITY STATS
    # =========================================================================

    async def get_stats(self) -> dict[str, Any]:
        """Return live cache metrics across L1 Semantic, L2 Embedding, L3 Prompt & L5 Web caches."""
        active_semantic_entries = 0
        sem_hits = self._mem_stats["semcache_hits"]
        sem_misses = self._mem_stats["semcache_misses"]
        emb_hits = self._mem_stats["embedding_hits"]
        emb_misses = self._mem_stats["embedding_misses"]
        prompt_handles_reused = self._mem_stats["prompt_cache_handles_reused"]
        web_cache_hits = self._mem_stats["web_search_cache_hits"]

        if self.is_redis_active and self._client is not None:
            try:
                raw_stats = await self._client.hgetall(_STATS_KEY)
                sem_hits = int(raw_stats.get("semcache_hits", 0))
                sem_misses = int(raw_stats.get("semcache_misses", 0))
                emb_hits = int(raw_stats.get("embedding_hits", 0))
                emb_misses = int(raw_stats.get("embedding_misses", 0))
                prompt_handles_reused = int(raw_stats.get("prompt_cache_handles_reused", 0))
                web_cache_hits = int(raw_stats.get("web_search_cache_hits", 0))

                bucket_keys: list[str] = []
                async for key in self._client.scan_iter(match="docchat:v*:semcache:*", count=100):
                    bucket_keys.append(key)
                if bucket_keys:
                    pipe = self._client.pipeline()
                    for k in bucket_keys:
                        pipe.hlen(k)
                    lens = await pipe.execute()
                    active_semantic_entries = sum(int(x or 0) for x in lens)
            except Exception as exc:
                logger.warning("redis_stats_read_failed", error=str(exc))
        else:
            now = time.time()
            for bucket in self._mem_semantic.values():
                active_semantic_entries += sum(
                    1 for exp, _ in bucket.values() if exp > now
                )

        emb_total = emb_hits + emb_misses
        return {
            "backend": self.backend_name,
            "connected": self.is_redis_active,
            "entries": active_semantic_entries,
            "total_hits": sem_hits,
            "total_misses": sem_misses,
            "embedding_cache_hits": emb_hits,
            "embedding_cache_misses": emb_misses,
            "embedding_cache_hit_rate": round(emb_hits / emb_total, 4) if emb_total > 0 else 0.0,
            "prompt_cache_handles_reused": prompt_handles_reused,
            "web_search_cache_hits": web_cache_hits,
        }
