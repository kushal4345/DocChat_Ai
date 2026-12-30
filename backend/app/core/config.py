"""
===============================================================================
CORE CONFIGURATION (Pydantic Settings)
===============================================================================
RAG Learning Note:
A production RAG system has dozens of tunable hyperparameters across every stage
of the pipeline (chunking, embedding, hybrid fusion weights, reranking, CRAG,
Self-RAG, caching, and guardrails). Hardcoding these inside business logic makes
experimentation and production deployment painful.

Using `pydantic-settings`:
1. Every setting has a strict Python type, validation bounds, and sensible default.
2. Values load automatically from environment variables or a `.env` file.
3. Every RAG parameter is documented so you can understand *why* each knob exists
   and how tuning it changes precision, recall, latency, and cost.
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
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
        ]
    )

    # -------------------------------------------------------------------------
    # 2. LLM & Embedding Provider Settings
    # -------------------------------------------------------------------------
    # Supported LLM backends:
    # - "gemini" : Google Gemini via official `google-genai` SDK
    # - "openai" : OpenAI or any OpenAI-compatible API (Groq, OpenRouter, vLLM)
    # - "ollama" : Local Ollama server via OpenAI-compatible endpoint
    # - "mock"   : Deterministic offline LLM for automated tests & zero-cost demos
    llm_provider: Literal["gemini", "openai", "ollama", "mock"] = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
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
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"

    # -------------------------------------------------------------------------
    # 3. Storage & Indexing (SQLite + Qdrant + BM25)
    # -------------------------------------------------------------------------
    # Local directory holding SQLite DB, embedded Qdrant storage, BM25 index,
    # and uploaded raw files.
    data_dir: Path = Path("./data")

    # Qdrant supports BOTH embedded on-disk mode (when qdrant_url is empty)
    # AND distributed client-server mode in production (e.g. http://qdrant:6333).
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    qdrant_collection: str = "docchat_chunks"

    # -------------------------------------------------------------------------
    # 4. Document Chunking Hyperparameters
    # -------------------------------------------------------------------------
    # - "parent_child" : Index small child chunks, return large parent chunks (best overall)
    # - "recursive"    : Structure-aware splitting (headings -> paragraphs -> sentences)
    # - "semantic"     : Embedding similarity breakpoint detection between sentences
    # - "fixed"        : Simple fixed-size token windows with overlap (baseline)
    default_chunking_strategy: Literal[
        "parent_child", "recursive", "semantic", "fixed"
    ] = "parent_child"

    # Child chunks are intentionally small (250-400 tokens) so their vector embeddings
    # capture sharp, specific facts without diluting the vector across multiple topics.
    child_chunk_size: int = Field(default=350, ge=80, le=2000)
    child_chunk_overlap: int = Field(default=60, ge=0, le=500)

    # Parent chunks provide rich surrounding context (1000-1800 tokens) to the LLM
    # once a child chunk matches.
    parent_chunk_size: int = Field(default=1400, ge=300, le=6000)
    parent_chunk_overlap: int = Field(default=180, ge=0, le=1000)

    # Anthropic-style Contextual Retrieval: prepends `[Document: X | Section: Y | Page: Z]`
    # (and optional summary context) to each chunk before embedding & BM25 indexing.
    enable_contextual_enrichment: bool = True

    # -------------------------------------------------------------------------
    # 5. Hybrid Retrieval & Post-Retrieval Hyperparameters
    # -------------------------------------------------------------------------
    default_retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"

    # Weighted Reciprocal Rank Fusion (RRF):
    #   RRF(d) = dense_weight / (rrf_k + rank_dense) + sparse_weight / (rrf_k + rank_sparse)
    # Higher dense_weight favors semantic meaning; higher sparse_weight favors exact keywords.
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    # RRF smoothing constant (Cormack et al., 2009 proved k=60 works robustly across domains).
    rrf_k: int = Field(default=60, ge=1, le=200)

    # Recall stage retrieves a wide candidate pool (e.g., 15), then precision stage
    # (Cross-Encoder Reranker) narrows it down to the sharpest top-5 passages.
    retrieval_top_k: int = Field(default=15, ge=1, le=100)
    rerank_top_k: int = Field(default=5, ge=1, le=30)

    # Cross-Encoder reranking backend:
    # - "flashrank" : Local ONNX cross-encoder (`ms-marco-MiniLM-L-12-v2`), fast on CPU
    # - "llm"       : LLM-as-Reranker scoring relevance
    # - "lexical"   : Zero-dependency deterministic reranker (great for offline tests)
    # - "none"      : Disable reranking (useful in RAG Lab to compare before/after!)
    reranker_backend: Literal["flashrank", "llm", "lexical", "none"] = "flashrank"

    # MMR (Maximal Marginal Relevance) reduces redundant near-duplicate chunks.
    # lambda=1.0 => pure relevance; lambda=0.0 => pure diversity; 0.7 is the sweet spot.
    enable_mmr: bool = True
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)

    # Liu et al. (2023) "Lost in the Middle": place highest-relevance evidence at the
    # beginning and end of the LLM context window rather than burying it in the center.
    enable_lost_in_middle_reorder: bool = True

    # Minimum normalized relevance score to keep a chunk (drops weak noise).
    min_relevance_score: float = Field(default=0.10, ge=0.0, le=1.0)

    # -------------------------------------------------------------------------
    # 6. Agentic RAG (Query Transform + CRAG + Self-RAG)
    # -------------------------------------------------------------------------
    enable_query_rewrite: bool = True
    enable_multi_query: bool = False
    enable_hyde: bool = False
    enable_crag: bool = True
    enable_self_rag: bool = True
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
    # Derived Storage Paths
    # -------------------------------------------------------------------------
    @property
    def resolved_data_dir(self) -> Path:
        path = self.data_dir.resolve()
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def sqlite_path(self) -> Path:
        return self.resolved_data_dir / "docchat.db"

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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
