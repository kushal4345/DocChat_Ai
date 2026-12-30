"""
===============================================================================
FASTAPI APPLICATION ENTRYPOINT (Lifespan, Rate Limiting, Request Tracing, Health)
===============================================================================
Production Engineering Note:
A production AI API needs more than routes:
1. **Clean Lifespan Management**: Opens SQLite WAL & Qdrant on startup and
   flushes/closes them gracefully on SIGTERM so data is never corrupted.
2. **Request Correlation IDs (`X-Request-ID`) & Timing (`X-Process-Time-Ms`)**:
   Every HTTP request is tagged with a unique ID bound into `structlog` context
   so logs across ingestion, retrieval, and generation can be correlated!
3. **Sliding-Window Rate Limiting**: Protects expensive LLM endpoints from
   accidental infinite loops or abuse (`429 Too Many Requests`).
4. **Kubernetes-Ready Probes**:
   - `GET /health` -> Fast liveness check
   - `GET /ready`  -> Deep readiness check confirming SQLite & Qdrant respond
===============================================================================
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.deps import build_service_container
from app.api.routes_chat import router as chat_router
from app.api.routes_documents import router as documents_router
from app.api.routes_eval import router as eval_router
from app.api.routes_summarize import router as summarize_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger

logger = get_logger(__name__)


class SlidingWindowRateLimiter:
    """Lightweight in-memory per-IP sliding-window rate limiter (60s window)."""

    def __init__(self, max_requests_per_minute: int) -> None:
        self._limit = max_requests_per_minute
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - 60.0
        bucket = self._buckets[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self._limit:
            retry_after = max(1, int(60.0 - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0


def create_app(settings: Settings | None = None) -> FastAPI:
    """Factory creating a fully wired, production-ready FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(log_level=cfg.log_level, app_env=cfg.app_env)
    rate_limiter = SlidingWindowRateLimiter(cfg.rate_limit_requests_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = build_service_container(cfg)
        await container.startup()
        app.state.container = container
        logger.info(
            "docchat_api_started",
            env=cfg.app_env,
            llm=f"{container.llm.provider_name}:{container.llm.model_name}",
            embeddings=f"{container.embeddings.provider_name}({container.embeddings.dimension}d)",
        )
        try:
            yield
        finally:
            await container.shutdown()
            logger.info("docchat_api_stopped")

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description=(
            "Production-ready Agentic RAG & Long-Document Summarization API "
            "featuring Hybrid Search (Dense + BM25 + RRF), Cross-Encoder Reranking, "
            "MMR, Parent-Child Chunking, CRAG, Self-RAG, Semantic Caching, and RAGAS Eval."
        ),
        lifespan=lifespan,
    )

    # CORS for React frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_tracing_and_rate_limit(request: Request, call_next) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=req_id, path=request.url.path)

        # Apply sliding-window rate limit on `/api/*` outside automated test mode
        if cfg.app_env != "test" and request.url.path.startswith("/api/"):
            client_ip = request.client.host if request.client else "unknown"
            allowed, retry_after = rate_limiter.allow(client_ip)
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
    app.include_router(documents_router)
    app.include_router(chat_router)
    app.include_router(summarize_router)
    app.include_router(eval_router)

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        """Fast liveness probe."""
        return {"status": "ok", "service": "docchat-ai"}

    @app.get("/ready", tags=["Health"])
    async def ready(request: Request) -> dict[str, object]:
        """Deep readiness probe checking SQLite & Qdrant availability."""
        container = request.app.state.container
        corpus_ver = await container.sqlite_store.get_corpus_version()
        points = container.vector_store.count_points()
        return {
            "status": "ready",
            "corpus_version": corpus_ver,
            "vector_points": points,
            "bm25_chunks": container.bm25_store.chunk_count,
        }

    return app


app = create_app()
