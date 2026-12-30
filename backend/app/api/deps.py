"""
===============================================================================
DEPENDENCY INJECTION CONTAINER (Wiring the Entire RAG Stack Cleanly)
===============================================================================
Production Engineering Note:
Instead of scattering global singletons across modules (which breaks test
isolation and makes lifecycle cleanup fragile), `ServiceContainer` instantiates
and wires every component in one transparent place, managed cleanly by FastAPI's
`lifespan` context manager.
===============================================================================
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.agent.grader import CRAGGrader, SelfRAGVerifier
from app.agent.orchestrator import AgenticRAGOrchestrator
from app.agent.router import QueryRouter
from app.agent.tools import AgentToolbelt
from app.core.config import Settings
from app.evaluation.evaluator import RAGEvaluator
from app.guardrails.semantic_cache import SemanticCache
from app.ingestion.pipeline import IngestionPipeline
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.factory import create_embedding_provider, create_llm_provider
from app.retrieval.context_builder import ContextBuilder
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.query_transform import QueryTransformer
from app.retrieval.reranker import RerankerService
from app.storage.bm25_store import BM25Store
from app.storage.sqlite_store import SQLiteStore
from app.storage.vector_store import QdrantVectorStore
from app.summarization.engine import SummarizationEngine


@dataclass
class ServiceContainer:
    """Holds all initialized RAG services for a running FastAPI app instance."""

    settings: Settings
    llm: LLMProvider
    embeddings: EmbeddingProvider
    sqlite_store: SQLiteStore
    vector_store: QdrantVectorStore
    bm25_store: BM25Store
    ingestion: IngestionPipeline
    hybrid_retriever: HybridRetriever
    reranker: RerankerService
    context_builder: ContextBuilder
    semantic_cache: SemanticCache
    summarizer: SummarizationEngine
    orchestrator: AgenticRAGOrchestrator
    evaluator: RAGEvaluator

    async def startup(self) -> None:
        """Initialize async resources (SQLite WAL connection & schema)."""
        await self.sqlite_store.initialize()

    async def shutdown(self) -> None:
        """Gracefully close open database & vector store handles."""
        self.vector_store.close()
        await self.sqlite_store.close()


def build_service_container(settings: Settings) -> ServiceContainer:
    """Construct and wire the full DocChat AI RAG dependency graph."""
    llm = create_llm_provider(settings)
    embeddings = create_embedding_provider(settings)

    sqlite_store = SQLiteStore(settings.sqlite_path)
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
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    hybrid_retriever = HybridRetriever(
        embedding_provider=embeddings,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    reranker = RerankerService(
        llm=llm,
        cache_dir=str(settings.resolved_data_dir / "flashrank_cache"),
    )
    context_builder = ContextBuilder(sqlite_store)
    semantic_cache = SemanticCache(
        sqlite_store=sqlite_store,
        embedding_provider=embeddings,
        similarity_threshold=settings.semantic_cache_threshold,
    )
    summarizer = SummarizationEngine(
        llm=llm,
        sqlite_store=sqlite_store,
        hybrid_retriever=hybrid_retriever,
    )
    toolbelt = AgentToolbelt(
        sqlite_store=sqlite_store,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        summarizer=summarizer,
    )
    orchestrator = AgenticRAGOrchestrator(
        settings=settings,
        llm=llm,
        sqlite_store=sqlite_store,
        semantic_cache=semantic_cache,
        router=QueryRouter(llm),
        query_transformer=QueryTransformer(llm),
        toolbelt=toolbelt,
        crag_grader=CRAGGrader(llm),
        self_rag_verifier=SelfRAGVerifier(llm),
        context_builder=context_builder,
    )
    evaluator = RAGEvaluator(orchestrator=orchestrator, llm=llm)

    return ServiceContainer(
        settings=settings,
        llm=llm,
        embeddings=embeddings,
        sqlite_store=sqlite_store,
        vector_store=vector_store,
        bm25_store=bm25_store,
        ingestion=ingestion,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
        context_builder=context_builder,
        semantic_cache=semantic_cache,
        summarizer=summarizer,
        orchestrator=orchestrator,
        evaluator=evaluator,
    )


def get_container(request: Request) -> ServiceContainer:
    """FastAPI dependency returning the app's active `ServiceContainer`."""
    return request.app.state.container
