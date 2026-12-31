"""
===============================================================================
EVALUATION, TELEMETRY, REDIS CACHE & SYSTEM INFO ROUTES
===============================================================================
Powers the Evaluation & Observability workspace:
- Run RAGAS-style evaluation suite (`Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`,
  `Answer Relevance`, `Context Precision`, `Citation Accuracy`)
- Inspect live Neon PostgreSQL query telemetry, Prompt Cache token savings,
  Upstash Redis L1 Semantic Cache + L2 Embedding Cache hit rates
- Flush Redis Semantic Cache on demand
- Inspect active LLM/Fast-LLM/Embedding providers, Neon Postgres & Redis status
===============================================================================
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import ServiceContainer, get_container
from app.core.auth import get_current_user_or_none
from app.evaluation.evaluator import DEFAULT_BENCHMARK_SAMPLES
from app.models.schemas import EvalReport, EvalRequest, EvalSample, UserRecord

router = APIRouter(prefix="/api", tags=["Evaluation & Observability"])


@router.get("/eval/default-samples", response_model=list[EvalSample])
async def get_default_eval_samples() -> list[EvalSample]:
    """Return the built-in benchmark questions so users can inspect or customize them."""
    return DEFAULT_BENCHMARK_SAMPLES


@router.post("/eval/run", response_model=EvalReport)
async def run_evaluation(
    request: EvalRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> EvalReport:
    """Execute the RAGAS-inspired evaluation suite against the live RAG pipeline."""
    return await container.evaluator.evaluate(
        samples=request.samples,
        config=request.config,
    )


@router.get("/eval/telemetry")
async def get_telemetry(
    limit: int = 30,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Return Neon Postgres query telemetry + Upstash Redis multi-layer cache stats."""
    telemetry = await container.db_store.get_telemetry_summary(limit=limit)
    corpus_version = await container.db_store.get_corpus_version()
    redis_stats = await container.redis_store.get_stats()
    return {
        **telemetry,
        "semantic_cache": {
            "corpus_version": corpus_version,
            "active_entries": redis_stats["entries"],
            "total_hits": redis_stats["total_hits"],
            "backend": redis_stats["backend"],
            "embedding_cache_hits": redis_stats["embedding_cache_hits"],
            "embedding_cache_misses": redis_stats["embedding_cache_misses"],
            "embedding_cache_hit_rate": redis_stats["embedding_cache_hit_rate"],
            "prompt_cache_handles_reused": redis_stats["prompt_cache_handles_reused"],
            "web_search_cache_hits": redis_stats["web_search_cache_hits"],
        },
    }


@router.delete("/eval/cache")
async def clear_semantic_cache(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    _user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Flush all L1 Semantic Cache buckets from Upstash Redis."""
    removed = await container.redis_store.clear_semantic_cache()
    return {"cleared": True, "entries_removed": removed}


@router.get("/system/info")
async def system_info(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
    current_user: UserRecord | None = Depends(get_current_user_or_none),  # noqa: B008
) -> dict[str, Any]:
    """Expose active providers, Neon Postgres, Upstash Redis, and index statistics."""
    owner_id = current_user.user_id if current_user else None
    docs = await container.db_store.list_documents(owner_id=owner_id)
    corpus_version = await container.db_store.get_corpus_version()
    redis_stats = await container.redis_store.get_stats()
    return {
        "app_name": container.settings.app_name,
        "environment": container.settings.app_env,
        "llm_provider": container.llm.provider_name,
        "llm_model": container.llm.model_name,
        "fast_llm_provider": container.fast_llm.provider_name,
        "fast_llm_model": container.fast_llm.model_name,
        "embedding_provider": container.embeddings.provider_name,
        "embedding_dim": container.embeddings.dimension,
        "database_backend": container.database_backend,
        "cache_backend": container.redis_store.backend_name,
        "web_search_backend": container.web_search.backend_name,
        "prompt_caching_enabled": container.settings.enable_prompt_caching,
        "vector_store_mode": (
            "remote_qdrant" if container.settings.qdrant_url else "embedded_local_qdrant"
        ),
        "documents_count": len(docs),
        "vector_points_count": container.vector_store.count_points(),
        "bm25_chunks_count": container.bm25_store.chunk_count,
        "semantic_cache": {
            "corpus_version": corpus_version,
            "active_entries": redis_stats["entries"],
            "total_hits": redis_stats["total_hits"],
            "backend": redis_stats["backend"],
            "embedding_cache_hits": redis_stats["embedding_cache_hits"],
            "embedding_cache_hit_rate": redis_stats["embedding_cache_hit_rate"],
        },
        "default_reranker": container.settings.reranker_backend,
    }
