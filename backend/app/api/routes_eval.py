"""
===============================================================================
EVALUATION, TELEMETRY, SEMANTIC CACHE & SYSTEM INFO ROUTES
===============================================================================
Powers the Evaluation & Observability workspace:
- Run RAGAS-style evaluation suite (`Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`,
  `Answer Relevance`, `Context Precision`, `Citation Accuracy`)
- Inspect live query latency, cache hit rate, faithfulness trends, and tokens
- Flush Semantic Cache on demand
- Inspect active LLM/Embedding provider & index counts
===============================================================================
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import ServiceContainer, get_container
from app.evaluation.evaluator import DEFAULT_BENCHMARK_SAMPLES
from app.models.schemas import EvalReport, EvalRequest, EvalSample

router = APIRouter(prefix="/api", tags=["Evaluation & Observability"])


@router.get("/eval/default-samples", response_model=list[EvalSample])
async def get_default_eval_samples() -> list[EvalSample]:
    """Return the built-in benchmark questions so users can inspect or customize them."""
    return DEFAULT_BENCHMARK_SAMPLES


@router.post("/eval/run", response_model=EvalReport)
async def run_evaluation(
    request: EvalRequest,
    container: ServiceContainer = Depends(get_container),  # noqa: B008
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
) -> dict[str, Any]:
    """Return live query telemetry, latency stats, faithfulness averages, and cache stats."""
    telemetry = await container.sqlite_store.get_telemetry_summary(limit=limit)
    cache_stats = await container.sqlite_store.get_cache_stats()
    return {
        **telemetry,
        "semantic_cache": cache_stats,
    }


@router.delete("/eval/cache")
async def clear_semantic_cache(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> dict[str, Any]:
    """Clear all entries in the Semantic Cache."""
    removed = await container.sqlite_store.clear_semantic_cache()
    return {"cleared": True, "entries_removed": removed}


@router.get("/system/info")
async def system_info(
    container: ServiceContainer = Depends(get_container),  # noqa: B008
) -> dict[str, Any]:
    """Expose active providers, storage mode, and index statistics to the frontend."""
    docs = await container.sqlite_store.list_documents()
    cache_stats = await container.sqlite_store.get_cache_stats()
    return {
        "app_name": container.settings.app_name,
        "environment": container.settings.app_env,
        "llm_provider": container.llm.provider_name,
        "llm_model": container.llm.model_name,
        "embedding_provider": container.embeddings.provider_name,
        "embedding_dim": container.embeddings.dimension,
        "vector_store_mode": "remote_qdrant" if container.settings.qdrant_url else "embedded_local_qdrant",
        "documents_count": len(docs),
        "vector_points_count": container.vector_store.count_points(),
        "bm25_chunks_count": container.bm25_store.chunk_count,
        "semantic_cache": cache_stats,
        "default_reranker": container.settings.reranker_backend,
    }
