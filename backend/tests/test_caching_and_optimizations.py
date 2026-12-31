"""Tests for Prompt Caching, Redis L2 Embedding Cache, Query-Vector Reuse, Rate Limiting, and Groq/Tiered Routing."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest

from app.agent.citations import GROUNDED_RAG_SYSTEM_PROMPT, build_rag_generation_prompt
from app.core.config import Settings
from app.core.prompt_cache import PromptCacheManager
from app.models.schemas import (
    ConversationMessage,
    RerankerBackend,
    RetrievalConfig,
    RetrievalMode,
)
from app.providers.base import EmbeddingProvider, LLMProvider, LLMResponse
from app.providers.cached_embed import CachedEmbeddingProvider
from app.providers.factory import create_fast_llm_provider, create_llm_provider
from app.providers.local_embed import LocalEmbeddingProvider
from app.retrieval.hybrid_search import HybridRetriever
from app.storage.bm25_store import BM25Store
from app.storage.redis_store import RedisCacheStore
from app.storage.vector_store import QdrantVectorStore


class _CountingEmbeddingProvider(EmbeddingProvider):
    """Test spy wrapping LocalEmbeddingProvider to count actual underlying calls."""

    def __init__(self, dim: int = 64) -> None:
        self._inner = LocalEmbeddingProvider(dimension=dim)
        self.embed_texts_calls: list[list[str]] = []
        self.embed_query_calls: list[str] = []

    @property
    def provider_name(self) -> str:
        return "spy_local"

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.embed_texts_calls.append(list(texts))
        return await self._inner.embed_texts(texts)

    async def embed_query(self, query: str) -> list[float]:
        self.embed_query_calls.append(query)
        return await self._inner.embed_query(query)


class _ExplicitCacheSpyGemini(LLMProvider):
    """Fake Gemini LLM supporting `create_context_cache` to verify Redis handle reuse."""

    def __init__(self) -> None:
        self.cache_create_calls = 0

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return "gemini-3.5-flash-lite"

    async def create_context_cache(
        self, *, system_prompt: str, static_context: str, ttl_seconds: int = 3600
    ) -> str | None:
        self.cache_create_calls += 1
        return f"cachedContents/test-handle-{self.cache_create_calls}"

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        cached_content: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(content="ok [1]", cached_tokens=2048 if cached_content else 0)

    async def stream(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cached_content: str | None = None,
    ) -> AsyncIterator[str]:
        yield "ok"


def test_prefix_stable_prompt_puts_sources_before_dynamic_history_and_query() -> None:
    """KV Prefix Prompt Caching requires static sources FIRST and volatile history/query LAST."""
    sources = "[SOURCE 1 | handbook.md | RRF | p.1]\nRRF combines BM25 and dense vectors with k=60."
    h1 = [ConversationMessage(role="user", content="Hi")]
    h2 = [
        ConversationMessage(role="user", content="Hi"),
        ConversationMessage(role="assistant", content="Hello!"),
    ]

    p1 = build_rag_generation_prompt(query="What is k?", formatted_context=sources, history=h1)
    p2 = build_rag_generation_prompt(
        query="Why k=60?",
        formatted_context=sources,
        history=h2,
        strict_regeneration_note="Cite every number.",
    )

    # Static retrieved sources must appear BEFORE conversation history and question!
    assert p1.index("=== RETRIEVED SOURCES ===") < p1.index("=== RECENT CONVERSATION ===")
    assert p1.index("=== RECENT CONVERSATION ===") < p1.index("=== USER QUESTION ===")

    # Exact prefix match up through the entire retrieved sources section!
    prefix = f"=== RETRIEVED SOURCES ===\n{sources}"
    assert p1.startswith(prefix)
    assert p2.startswith(prefix)


@pytest.mark.asyncio
async def test_prompt_cache_manager_creates_and_reuses_explicit_handle_via_redis() -> None:
    redis_store = RedisCacheStore(redis_url=None)
    await redis_store.initialize()
    mgr = PromptCacheManager(redis_store=redis_store, enabled=True, min_explicit_tokens=40)
    fake_gemini = _ExplicitCacheSpyGemini()
    large_context = " ".join(["Reciprocal Rank Fusion merges dense vectors and BM25."] * 25)

    prep1 = await mgr.prepare_rag_call(
        llm=fake_gemini,
        system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
        formatted_context=large_context,
        query="What does RRF merge?",
        history=[],
    )
    assert prep1.strategy == "explicit_cache_created"
    assert prep1.cached_content == "cachedContents/test-handle-1"
    assert prep1.system_prompt is None  # Baked into explicit cache!
    assert "=== RETRIEVED SOURCES ===" not in prep1.prompt  # Only dynamic tail sent!
    assert fake_gemini.cache_create_calls == 1

    # Second query over SAME sources reuses Redis handle without re-creating cache!
    prep2 = await mgr.prepare_rag_call(
        llm=fake_gemini,
        system_prompt=GROUNDED_RAG_SYSTEM_PROMPT,
        formatted_context=large_context,
        query="Explain RRF in one sentence.",
        history=[],
    )
    assert prep2.strategy == "explicit_cache_hit"
    assert prep2.cached_content == "cachedContents/test-handle-1"
    assert fake_gemini.cache_create_calls == 1


@pytest.mark.asyncio
async def test_redis_l2_embedding_cache_eliminates_duplicate_embedding_calls() -> None:
    redis_store = RedisCacheStore(redis_url=None)
    await redis_store.initialize()
    spy = _CountingEmbeddingProvider(dim=32)
    cached_embed = CachedEmbeddingProvider(spy, redis_store)

    v1 = await cached_embed.embed_texts(["alpha passage", "beta passage"])
    assert len(v1) == 2
    assert spy.embed_texts_calls == [["alpha passage", "beta passage"]]

    # Second batch overlaps on "beta passage": ONLY "gamma passage" should hit inner provider!
    v2 = await cached_embed.embed_texts(["beta passage", "gamma passage"])
    assert len(v2) == 2
    assert v2[0] == v1[1]
    assert spy.embed_texts_calls == [["alpha passage", "beta passage"], ["gamma passage"]]

    # Query namespace is isolated from document namespace (asymmetric embedding safety)
    q1 = await cached_embed.embed_query("alpha passage")
    q2 = await cached_embed.embed_query("alpha passage")
    assert q1 == q2
    assert spy.embed_query_calls == ["alpha passage"]  # 2nd query served from L2 cache!

    stats = await redis_store.get_stats()
    assert stats["embedding_cache_hits"] == 2
    assert stats["embedding_cache_misses"] == 4


@pytest.mark.asyncio
async def test_hybrid_retriever_reuses_precomputed_query_embedding(tmp_path) -> None:
    spy = _CountingEmbeddingProvider(dim=32)
    vs = QdrantVectorStore(collection_name="test_reuse", vector_dim=32, local_path=None)
    bm25 = BM25Store(tmp_path / "bm25.pkl")
    retriever = HybridRetriever(embedding_provider=spy, vector_store=vs, bm25_store=bm25)

    pre_vec = await spy.embed_query("What is RRF?")
    assert len(spy.embed_query_calls) == 1

    _, diag = await retriever.retrieve(
        queries=["What is RRF?"],
        config=RetrievalConfig(
            retrieval_mode=RetrievalMode.HYBRID,
            reranker_backend=RerankerBackend.LEXICAL,
        ),
        precomputed_embeddings={"What is RRF?": pre_vec},
    )
    assert diag["reused_query_embedding"] is True
    assert len(spy.embed_query_calls) == 1  # Zero redundant embed_query call!
    vs.close()


@pytest.mark.asyncio
async def test_distributed_sliding_window_rate_limiter() -> None:
    redis_store = RedisCacheStore(redis_url=None)
    await redis_store.initialize()

    ok1, _ = await redis_store.check_rate_limit("10.0.0.1", max_requests_per_minute=2)
    ok2, _ = await redis_store.check_rate_limit("10.0.0.1", max_requests_per_minute=2)
    ok3, retry = await redis_store.check_rate_limit("10.0.0.1", max_requests_per_minute=2)
    other_ip_ok, _ = await redis_store.check_rate_limit("10.0.0.2", max_requests_per_minute=2)

    assert ok1 is True and ok2 is True
    assert ok3 is False and retry >= 1
    assert other_ip_ok is True


def test_groq_provider_and_tiered_fast_model_routing() -> None:
    s_groq = Settings(
        llm_provider="groq",
        groq_api_key="test-key-not-secret",
        llm_model="gemini-3.5-flash-lite",  # auto-switches to Groq default!
        database_url=None,
        redis_url=None,
    )
    groq_llm = create_llm_provider(s_groq)
    assert groq_llm.provider_name == "groq"
    assert groq_llm.model_name == "llama-3.3-70b-versatile"

    # Cross-provider tiered routing: Gemini primary + Groq ultra-fast router/CRAG!
    s_hybrid = Settings(
        llm_provider="gemini",
        gemini_api_key="test-gemini-key",
        groq_api_key="test-groq-key",
        llm_model="gemini-3.5-flash-lite",
        fast_llm_model="llama-3.1-8b-instant",
        database_url=None,
        redis_url=None,
    )
    primary = create_llm_provider(s_hybrid)
    fast = create_fast_llm_provider(s_hybrid, primary)
    assert primary.provider_name == "gemini"
    assert fast.provider_name == "groq"
    assert fast.model_name == "llama-3.1-8b-instant"


def test_measure_ms_reports_live_elapsed_time_on_early_return() -> None:
    import time

    from app.core.logging import measure_ms

    with measure_ms() as timer:
        time.sleep(0.015)
        mid_elapsed = timer.duration_ms
    assert mid_elapsed >= 10.0
    assert timer.duration_ms >= mid_elapsed
