"""
===============================================================================
CORE CONFIGURATION (Pydantic Settings — Neon PostgreSQL + Upstash Redis + RAG)
===============================================================================
RAG Learning Note:
Every production hyperparameter lives here with strict types and defaults:
- Multi-Provider LLMs (Gemini, Groq, OpenAI, Ollama, Mock) + Tiered Fast Model
- Neon Serverless PostgreSQL (`DATABASE_URL` with PgBouncer pooler settings)
- Upstash Redis (`REDIS_URL` for L1 Semantic Cache, L2 Embedding Cache, and
  Distributed Sliding-Window Rate Limiting)
- Prompt Caching (Prefix-Stable Layout + Gemini Explicit Context Cache)
- Qdrant Vector Store (Embedded Local OR Remote Production Cluster)
- All Chunking, Hybrid RRF, Reranking, MMR, CRAG, Self-RAG, & Guardrail knobs
===============================================================================
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # -------------------------------------------------------------------------
    # 1. Runtime & API Server Settings
    # -------------------------------------------------------------------------
    app_name: str = "DocChat AI — Production Agentic RAG"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    frontend_url: str | None = None
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ]
    )

    # -------------------------------------------------------------------------
    # 2. LLM & Embedding Provider Settings (+ Tiered Fast-Model Routing!)
    # -------------------------------------------------------------------------
    # Supported LLM backends:
    # - "gemini" : Google Gemini via official `google-genai` SDK
    # - "groq"   : Ultra-low-latency Groq LPU via OpenAI-compatible API
    # - "openai" : OpenAI or any OpenAI-compatible API (OpenRouter, vLLM)
    # - "ollama" : Local Ollama server via OpenAI-compatible endpoint
    # - "mock"   : Deterministic offline LLM for automated tests & zero-cost demos
    llm_provider: Literal["gemini", "groq", "openai", "ollama", "mock"] = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    # Optimization: Optional faster/cheaper model for lightweight control steps
    # (Adaptive Router, Query Rewriting, CRAG Chunk Grading) while keeping the
    # primary `llm_model` for final grounded synthesis and summarization!
    fast_llm_model: str | None = None
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=2048, ge=128, le=32768)

    # Supported Embedding backends:
    # - "gemini" : Google `gemini-embedding-001` (supports Matryoshka output_dimensionality)
    # - "openai" : OpenAI `text-embedding-3-small` / `text-embedding-3-large`
    # - "ollama" : Local Ollama embeddings (e.g., `nomic-embed-text`)
    # - "local"  : Zero-API-key deterministic dense embeddings (great for CI/offline)
    embedding_provider: Literal["gemini", "openai", "ollama", "local"] = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, ge=64, le=4096)

    # API Keys (loaded strictly from environment; never committed to git)
    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    # -------------------------------------------------------------------------
    # 3. Database & Distributed Caching (Neon PostgreSQL + Upstash Redis + Qdrant)
    # -------------------------------------------------------------------------
    # Neon Serverless PostgreSQL connection string (asyncpg pool).
    # Leave empty ONLY in offline CI tests (falls back to pure in-memory store).
    database_url: str | None = None
    db_pool_min_size: int = Field(default=2, ge=1, le=20)
    db_pool_max_size: int = Field(default=10, ge=2, le=100)

    # Upstash Redis (`rediss://...`) for Semantic Cache, Embedding Cache,
    # Session Memory Cache, and Distributed Sliding-Window Rate Limiting.
    redis_url: str | None = None
    redis_cache_ttl_seconds: int = Field(default=86400, ge=60, le=2592000)
    redis_embedding_cache_ttl_seconds: int = Field(default=604800, ge=300, le=2592000)

    # Prompt Caching (KV Prefix Stabilization + Gemini Explicit Context Cache)
    enable_prompt_caching: bool = True
    prompt_cache_min_tokens: int = Field(default=2048, ge=256, le=32768)
    prompt_cache_ttl_seconds: int = Field(default=1800, ge=60, le=86400)

    # Local storage directory for embedded Qdrant & BM25 index
    data_dir: Path = Path("./data")

    # Qdrant supports BOTH embedded on-disk mode (when qdrant_url is empty)
    # AND distributed client-server mode in production (e.g. http://qdrant:6333).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "docchat_chunks"

    # -------------------------------------------------------------------------
    # 4. Document Chunking Hyperparameters
    # -------------------------------------------------------------------------
    default_chunking_strategy: Literal[
        "parent_child", "recursive", "semantic", "fixed"
    ] = "parent_child"
    child_chunk_size: int = Field(default=350, ge=80, le=2000)
    child_chunk_overlap: int = Field(default=60, ge=0, le=500)
    parent_chunk_size: int = Field(default=1400, ge=300, le=6000)
    parent_chunk_overlap: int = Field(default=180, ge=0, le=1000)
    enable_contextual_enrichment: bool = True

    # -------------------------------------------------------------------------
    # 5. Hybrid Retrieval & Post-Retrieval Hyperparameters
    # -------------------------------------------------------------------------
    default_retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    retrieval_top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=30)
    reranker_backend: Literal["flashrank", "llm", "lexical", "none"] = "flashrank"
    enable_mmr: bool = True
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    enable_lost_in_middle_reorder: bool = True
    min_relevance_score: float = Field(default=0.10, ge=0.0, le=1.0)

    # -------------------------------------------------------------------------
    # 6. Agentic RAG (Query Transform + CRAG + Web Search + Self-RAG)
    # -------------------------------------------------------------------------
    enable_query_rewrite: bool = True
    enable_multi_query: bool = False
    enable_hyde: bool = False
    enable_crag: bool = True
    enable_self_rag: bool = True
    enable_web_search: bool = False
    enable_web_scraping: bool = True
    tavily_api_key: str | None = None
    web_search_max_results: int = Field(default=5, ge=1, le=10)
    web_scrape_top_n: int = Field(default=3, ge=0, le=6)
    web_scrape_timeout_seconds: float = Field(default=4.5, ge=1.0, le=15.0)
    web_search_cache_ttl_seconds: int = Field(default=900, ge=60, le=86400)
    max_agent_iterations: int = Field(default=3, ge=1, le=6)
    max_context_tokens: int = Field(default=6000, ge=500, le=64000)

    # -------------------------------------------------------------------------
    # 7. Production Guardrails, Rate Limiting & Semantic Cache
    # -------------------------------------------------------------------------
    enable_semantic_cache: bool = True
    semantic_cache_threshold: float = Field(default=0.95, ge=0.5, le=1.0)
    enable_prompt_injection_guard: bool = True
    max_upload_size_mb: int = Field(default=25, ge=1, le=200)
    rate_limit_requests_per_minute: int = Field(default=60, ge=5, le=5000)

    # -------------------------------------------------------------------------
    # 8. Authentication (JWT Access/Refresh + Optional GitHub OAuth)
    # -------------------------------------------------------------------------
    require_auth: bool = True
    jwt_access_secret: str = "dev-docchat-access-secret-change-in-production"
    jwt_refresh_secret: str = "dev-docchat-refresh-secret-change-in-production"
    jwt_access_expire_minutes: int = Field(default=60, ge=5, le=1440)
    jwt_refresh_expire_days: int = Field(default=14, ge=1, le=90)
    github_client_id: str | None = None
    github_client_secret: str | None = None
    github_callback_url: str | None = None

    # -------------------------------------------------------------------------
    # Derived Paths & Helpers
    # -------------------------------------------------------------------------
    @property
    def effective_cors_origins(self) -> list[str]:
        origins = list(self.cors_origins)
        if self.frontend_url and self.frontend_url not in origins:
            origins.append(self.frontend_url)
        return origins

    # -------------------------------------------------------------------------
    # 9. Sarvam AI Speech (STT + TTS) & Multimodal Vision
    # -------------------------------------------------------------------------
    sarvam_api_key: str | None = None
    sarvam_base_url: str = "https://api.sarvam.ai"
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v3"
    sarvam_tts_default_speaker: str = "shubh"
    sarvam_tts_default_language: str = "en-IN"
    max_chat_images: int = Field(default=4, ge=1, le=8)
    max_image_size_mb: int = Field(default=10, ge=1, le=25)

    # -------------------------------------------------------------------------
    # 10. Universal MCP Host & Built-in GitHub MCP Server
    # -------------------------------------------------------------------------
    github_token: str | None = None
    mcp_enable_builtin_github: bool = True
    mcp_allow_stdio: bool = True
    mcp_allow_private_urls: bool = True
    mcp_tool_timeout_seconds: float = Field(default=35.0, ge=5.0, le=180.0)
    mcp_max_tool_output_chars: int = Field(default=24000, ge=2000, le=100000)
    mcp_max_agent_steps: int = Field(default=4, ge=1, le=8)
    github_cache_ttl_seconds: int = Field(default=1800, ge=60, le=86400)
    github_max_repo_mb: int = Field(default=50, ge=5, le=250)

    @property
    def resolved_data_dir(self) -> Path:
        path = self.data_dir.resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def github_cache_dir(self) -> Path:
        path = self.resolved_data_dir / "github_cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def qdrant_local_path(self) -> Path:
        path = self.resolved_data_dir / "qdrant_storage"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def bm25_index_path(self) -> Path:
        return self.resolved_data_dir / "bm25_index.json"

    @property
    def uploads_dir(self) -> Path:
        path = self.resolved_data_dir / "uploads"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def generated_media_dir(self) -> Path:
        path = self.resolved_data_dir / "generated_media"
        path.mkdir(parents=True, exist_ok=True)
        return path


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
