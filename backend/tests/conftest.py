"""
Shared pytest fixtures for fast, deterministic, offline RAG testing.
Every test gets its own isolated temp directory (Qdrant + BM25) plus pure
in-memory RelationalStore & RedisCacheStore (explicitly `database_url=None`
and `redis_url=None` so offline tests NEVER touch live Neon or Upstash!).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from app.api.deps import ServiceContainer, build_service_container
from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def sample_docs_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "sample_docs"


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        app_env="test",
        llm_provider="mock",
        embedding_provider="local",
        embedding_dim=256,
        data_dir=tmp_path / "data",
        database_url=None,
        redis_url=None,
        qdrant_url=None,
        reranker_backend="lexical",
        enable_semantic_cache=True,
        enable_prompt_caching=True,
        enable_prompt_injection_guard=True,
        require_auth=False,
    )


@pytest_asyncio.fixture
async def container(test_settings: Settings) -> AsyncIterator[ServiceContainer]:
    c = build_service_container(test_settings)
    await c.startup()
    try:
        yield c
    finally:
        await c.shutdown()


@pytest_asyncio.fixture
async def api_client(test_settings: Settings) -> AsyncIterator[AsyncClient]:
    """Full FastAPI app + lifespan running in-process over httpx ASGITransport."""
    app = create_app(test_settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
