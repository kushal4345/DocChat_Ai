"""
===============================================================================
DEPENDENCY INJECTION CONTAINER (Neon Postgres + Upstash Redis + Tiered LLMs)
===============================================================================
Production Engineering Note:
Instead of scattering global singletons across modules (which breaks test
isolation and makes lifecycle cleanup fragile), `ServiceContainer` instantiates
and wires the ENTIRE DocChat AI production stack in one transparent place:

1. **Neon Serverless PostgreSQL (`PostgresStore`)**: Durable ACID store for
   documents, Parent/Child chunks, multi-turn chat memory, and query traces.
   (Zero SQLite! Falls back to `InMemoryRelationalStore` only in offline CI
   unit tests when `DATABASE_URL` is intentionally unset.)
2. **Upstash Serverless Redis (`RedisCacheStore`)**: Powers L1 Semantic Query
   Cache, L2 Dense Embedding Cache (`CachedEmbeddingProvider`), L3 Explicit
   Prompt Cache handle sharing, and Distributed ZSET Rate Limiting!
3. **Prompt Cache Manager (`PromptCacheManager`)**: Enforces prefix-stable
   KV ordering + coordinates Gemini Explicit Context Caching!
4. **Tiered Model Routing (`llm` + `fast_llm`)**: Routes lightweight JSON
   decisions (Router, Query Transform, CRAG Grader, LLM Reranker) to `fast_llm`
   while primary `llm` handles Grounded Generation, Self-RAG & Summarization!
===============================================================================
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from fastapi import Request

from app.agent.grader import CRAGGrader, SelfRAGVerifier
from app.agent.orchestrator import AgenticRAGOrchestrator
from app.agent.router import QueryRouter
from app.agent.tools import AgentToolbelt
from app.core.auth import AuthService
from app.core.config import Settings
from app.core.prompt_cache import PromptCacheManager
from app.evaluation.evaluator import RAGEvaluator
from app.guardrails.semantic_cache import SemanticCache
from app.ingestion.pipeline import IngestionPipeline
from app.mcp.github_client import GitHubRepoClient
from app.mcp.hub import MCPHub
from app.mcp.issue_dispatcher import MCPIssueDispatcher
from app.mcp.repo_explainer import GitHubRepoExplainer
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.cached_embed import CachedEmbeddingProvider
from app.providers.factory import (
    create_embedding_provider,
    create_fast_llm_provider,
    create_llm_provider,
)
from app.providers.image_gen import VisualImageGenerator
from app.providers.sarvam_speech import SarvamSpeechService
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.query_transform import QueryTransformer
from app.retrieval.reranker import RerankerService
from app.retrieval.web_search import WebSearchService
from app.storage.bm25_store import BM25Store
from app.storage.postgres_store import PostgresStore
from app.storage.redis_store import RedisCacheStore
from app.storage.relational_base import InMemoryRelationalStore, RelationalStore
from app.storage.vector_store import QdrantVectorStore
from app.summarization.engine import SummarizationEngine


@dataclass
class ServiceContainer:
    """Holds all initialized RAG services for a running FastAPI app instance."""

    settings: Settings
    llm: LLMProvider
    fast_llm: LLMProvider
    embeddings: EmbeddingProvider
    db_store: RelationalStore
    redis_store: RedisCacheStore
    auth: AuthService
    prompt_cache: PromptCacheManager
    vector_store: QdrantVectorStore
    bm25_store: BM25Store
    ingestion: IngestionPipeline
    hybrid_retriever: HybridRetriever
    reranker: RerankerService
    web_search: WebSearchService
    context_builder: ContextBuilder
    semantic_cache: SemanticCache
    summarizer: SummarizationEngine
    orchestrator: AgenticRAGOrchestrator
    image_generator: VisualImageGenerator
    speech: SarvamSpeechService
    github_client: GitHubRepoClient
    mcp_hub: MCPHub
    repo_explainer: GitHubRepoExplainer
    issue_dispatcher: MCPIssueDispatcher
    evaluator: RAGEvaluator

    @property
    def database_backend(self) -> str:
        if not self.settings.database_url:
            return "in_memory"
        if "neon.tech" in self.settings.database_url.lower():
            return "neon_postgres"
        return "postgres"

    async def startup(self) -> None:
        """Initialize Neon PostgreSQL pool/schema and Upstash Redis concurrently."""
        await asyncio.gather(
            self.db_store.initialize(),
            self.redis_store.initialize(),
        )

    async def shutdown(self) -> None:
        """Gracefully close Qdrant, Redis, and Neon PostgreSQL connection pools."""
        self.vector_store.close()
        await asyncio.gather(
            self.redis_store.close(),
            self.db_store.close(),
        )


def build_service_container(settings: Settings) -> ServiceContainer:
    """Construct and wire the full DocChat AI RAG dependency graph."""
    llm = create_llm_provider(settings)
    fast_llm = create_fast_llm_provider(settings, llm)

    # Relational store: Neon Serverless PostgreSQL (zero SQLite!)
    db_store: RelationalStore
    if settings.database_url:
        db_store = PostgresStore(
            database_url=settings.database_url,
            min_size=settings.db_pool_min_size,
            max_size=settings.db_pool_max_size,
        )
    else:
        db_store = InMemoryRelationalStore()

    # Upstash Redis multi-layer cache & distributed rate limiter
    redis_store = RedisCacheStore(
        redis_url=settings.redis_url,
        cache_ttl_seconds=settings.redis_cache_ttl_seconds,
        embedding_ttl_seconds=settings.redis_embedding_cache_ttl_seconds,
    )
    auth = AuthService(
        settings=settings,
        db_store=db_store,
        redis_store=redis_store,
    )

    # Wrap raw embedding provider with transparent Redis L2 Embedding Cache!
    raw_embeddings = create_embedding_provider(settings)
    embeddings: EmbeddingProvider = CachedEmbeddingProvider(
        inner=raw_embeddings,
        redis_store=redis_store,
        ttl_seconds=settings.redis_embedding_cache_ttl_seconds,
    )

    prompt_cache = PromptCacheManager(
        redis_store=redis_store,
        enabled=settings.enable_prompt_caching,
        min_explicit_tokens=settings.prompt_cache_min_tokens,
        ttl_seconds=settings.prompt_cache_ttl_seconds,
    )

    vector_store = QdrantVectorStore(
        collection_name=settings.qdrant_collection,
        vector_dim=embeddings.dimension,
        local_path=None if settings.qdrant_url else settings.qdrant_local_path,
        url=settings.qdrant_url or None,
        api_key=settings.qdrant_api_key or None,
    )
    bm25_store = BM25Store(settings.bm25_index_path)

    ingestion = IngestionPipeline(
        settings=settings,
        embedding_provider=embeddings,
        db_store=db_store,
        vector_store=vector_store,
        bm25_store=bm25_store,
        llm_provider=llm,
    )
    hybrid_retriever = HybridRetriever(
        embedding_provider=embeddings,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    reranker = RerankerService(
        llm=fast_llm,
        cache_dir=str(settings.resolved_data_dir / "flashrank_cache"),
    )
    web_search = WebSearchService(
        settings=settings,
        redis_store=redis_store,
    )
    context_builder = ContextBuilder(db_store)
    semantic_cache = SemanticCache(
        db_store=db_store,
        redis_store=redis_store,
        embedding_provider=embeddings,
        similarity_threshold=settings.semantic_cache_threshold,
    )
    summarizer = SummarizationEngine(
        llm=llm,
        db_store=db_store,
        hybrid_retriever=hybrid_retriever,
    )
    toolbelt = AgentToolbelt(
        db_store=db_store,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        summarizer=summarizer,
        web_search_service=web_search,
    )
    github_client = GitHubRepoClient(
        default_token=settings.github_token,
        cache_ttl_seconds=settings.github_cache_ttl_seconds,
        max_repo_mb=settings.github_max_repo_mb,
    )
    mcp_hub = MCPHub(
        settings=settings,
        db_store=db_store,
        github_client=github_client,
    )
    repo_explainer = GitHubRepoExplainer(
        settings=settings,
        github_client=github_client,
        llm=llm,
        fast_llm=fast_llm,
        redis_store=redis_store,
        ingestion=ingestion,
    )
    issue_dispatcher = MCPIssueDispatcher(
        mcp_hub=mcp_hub,
        fast_llm=fast_llm,
    )
    image_generator = VisualImageGenerator(settings=settings, llm=llm)
    orchestrator = AgenticRAGOrchestrator(
        settings=settings,
        llm=llm,
        db_store=db_store,
        semantic_cache=semantic_cache,
        prompt_cache=prompt_cache,
        router=QueryRouter(fast_llm),
        query_transformer=QueryTransformer(fast_llm),
        toolbelt=toolbelt,
        crag_grader=CRAGGrader(fast_llm),
        self_rag_verifier=SelfRAGVerifier(llm),
        context_builder=context_builder,
        mcp_hub=mcp_hub,
        image_generator=image_generator,
    )
    speech = SarvamSpeechService(settings=settings)
    evaluator = RAGEvaluator(orchestrator=orchestrator, llm=llm)

    return ServiceContainer(
        settings=settings,
        llm=llm,
        fast_llm=fast_llm,
        embeddings=embeddings,
        db_store=db_store,
        redis_store=redis_store,
        auth=auth,
        prompt_cache=prompt_cache,
        vector_store=vector_store,
        bm25_store=bm25_store,
        ingestion=ingestion,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        web_search=web_search,
        context_builder=context_builder,
        semantic_cache=semantic_cache,
        summarizer=summarizer,
        orchestrator=orchestrator,
        image_generator=image_generator,
        speech=speech,
        github_client=github_client,
        mcp_hub=mcp_hub,
        repo_explainer=repo_explainer,
        issue_dispatcher=issue_dispatcher,
        evaluator=evaluator,
    )


def get_container(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the app's active `ServiceContainer`."""
    return request.app.state.container
