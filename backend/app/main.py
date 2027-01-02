"""
===============================================================================
FASTAPI APPLICATION ENTRYPOINT (Lifespan, Redis Rate Limit, Tracing, Health)
===============================================================================
Production Engineering Note:
A production AI API needs more than routes:
1. **Clean Lifespan Management**: Opens Neon PostgreSQL `asyncpg` pool, Upstash
   Redis TLS pool, and Qdrant on startup and closes them cleanly on SIGTERM.
2. **Request Correlation IDs (`X-Request-ID`) & Timing (`X-Process-Time-Ms`)**:
   Every HTTP request is tagged with a unique ID bound into `structlog` context
   so logs across ingestion, retrieval, and generation can be correlated!
3. **Distributed Sliding-Window Rate Limiting (Upstash Redis ZSET)**:
   Protects expensive LLM endpoints consistently across horizontally scaled
   FastAPI replicas (`429 Too Many Requests` + `Retry-After` header).
4. **Kubernetes-Ready Probes**:
   - `GET /health` -> Fast liveness check
   - `GET /ready`  -> Deep readiness check confirming Neon PostgreSQL, Upstash
                      Redis, and Qdrant all respond cleanly!
===============================================================================
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import build_service_container
from app.api.routes_auth import router as auth_router
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_eval import router as eval_router
from app.api.routes_mcp import router as mcp_router
from app.api.routes_media import router as media_router
from app.api.routes_speech import router as speech_router
from app.api.routes_summarize import router as summarize_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Factory creating a fully wired, production-ready FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(log_level=cfg.log_level, app_env=cfg.app_env)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_service_container(cfg)
        await container.startup()
        app.state.container = container
        logger.info(
            "docchat_api_started",
            env=cfg.app_env,
            db=container.database_backend,
            cache=container.redis_store.backend_name,
            llm=f"{container.llm.provider_name}:{container.llm.model_name}",
            fast_llm=f"{container.fast_llm.provider_name}:{container.fast_llm.model_name}",
            embeddings=f"{container.embeddings.provider_name}({container.embeddings.dimension}d)",
            prompt_caching=cfg.enable_prompt_caching,
        )
        try:
            yield
        finally:
            await container.shutdown()
            logger.info("docchat_api_stopped")

    app = FastAPI(
        title=cfg.app_name,
        version="2.0.0",
        description=(
            "Production-ready Agentic RAG & Long-Document Summarization API "
            "backed by Neon Serverless PostgreSQL, Upstash Redis (L1 Semantic + "
            "L2 Embedding + L3 Prompt Caching + Rate Limiting), Qdrant, BM25, "
            "FlashRank Cross-Encoder Reranking, CRAG, Self-RAG, and RAGAS Eval."
        ),
        lifespan=lifespan,
    )

    # CORS for React frontend (automatically includes FRONTEND_URL)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.effective_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_tracing_and_rate_limit(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id, path=request.url.path)

        # Distributed sliding-window rate limit via Upstash Redis on `/api/*`
        if (
            cfg.app_env != "test"
            and request.url.path.startswith("/api/")
            and hasattr(request.app.state, "container")
        ):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = (
                await request.app.state.container.redis_store.check_rate_limit(
                    client_ip, cfg.rate_limit_requests_per_minute
                )
            )
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please slow down.",
                        "retry_after_seconds": retry_after,
                    },
                    headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
                )

        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    # Mount feature routers
    app.include_router(auth_router)
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(summarize_router)
    app.include_router(speech_router)
    app.include_router(media_router)
    app.include_router(mcp_router)
    app.include_router(eval_router)

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        """Fast liveness probe."""
        return {"status": "ok", "service": "docchat-ai"}

    @app.get("/ready", tags=["Health"])
    async def ready(request: Request) -> dict[str, object]:
        """Deep readiness probe checking Neon PostgreSQL, Upstash Redis & Qdrant."""
        container = request.app.state.container
        corpus_ver = await container.db_store.get_corpus_version()
        redis_ok = await container.redis_store.ping()
        points = container.vector_store.count_points()
        return {
            "status": "ready" if redis_ok else "degraded",
            "database_backend": container.database_backend,
            "cache_backend": container.redis_store.backend_name,
            "redis_ok": redis_ok,
            "corpus_version": corpus_ver,
            "vector_points": points,
            "bm25_chunks": container.bm25_store.chunk_count,
        }

    return app


app = create_app()
