"""
===============================================================================
DOMAIN MODELS & API SCHEMAS (Pydantic v2)
===============================================================================
RAG Learning Note:
Clear data contracts are the backbone of an understandable RAG codebase.
Follow the lifecycle of data through these schemas:

  1. INGESTION:
     Raw file -> `ParsedPage` -> `ParentChunk` + `ChildChunk` -> `DocumentRecord`
  2. RETRIEVAL:
     Query + `RetrievalConfig` -> `RetrievedChunk` (carrying dense, BM25, RRF,
     and rerank scores side-by-side so you can inspect *why* a chunk won!)
  3. AGENTIC GENERATION:
     `AgentStep` (trace of every decision: route, transform, search, CRAG, Self-RAG)
     + `Citation` (mapped to `[1]`, `[2]` markers in the answer)
     + `VerificationResult` (Self-RAG groundedness & usefulness check)
     -> `ChatResponse`
  4. SUMMARIZATION:
     `SummarizeRequest` -> `SectionSummary` list + executive overview -> `SummarizeResponse`
  5. EVALUATION:
     `EvalSample` -> `EvalSampleResult` (Recall@K, MRR, NDCG, Faithfulness, Relevance)
     -> `EvalReport`
===============================================================================
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

# =============================================================================
# Enums representing RAG Architectural Choices
# =============================================================================


class ChunkingStrategy(StrEnum):
    """Supported chunking strategies selectable at document upload time."""

    PARENT_CHILD = "parent_child"  # Small child indexed, large parent returned
    RECURSIVE = "recursive"  # Structure-aware splitting (headers -> paragraphs -> sentences)
    SEMANTIC = "semantic"  # Embedding cosine-similarity drop detection
    FIXED = "fixed"  # Fixed token windows with overlap (baseline)


class RetrievalMode(StrEnum):
    """Which retrieval indices to query."""

    HYBRID = "hybrid"  # Dense vector + Sparse BM25 fused via RRF
    DENSE = "dense"  # Dense semantic vector search only (Qdrant)
    SPARSE = "sparse"  # Sparse lexical search only (BM25)


class RerankerBackend(StrEnum):
    """Post-retrieval reranking engines."""

    FLASHRANK = "flashrank"  # Local ONNX cross-encoder (fast & accurate on CPU)
    LLM = "llm"  # LLM-as-Reranker
    LEXICAL = "lexical"  # Deterministic overlap/position reranker (zero downloads)
    NONE = "none"  # Skip reranking (for RAG Lab A/B comparison)


class SummarizationMode(StrEnum):
    """Long-document summarization architectures."""

    MAP_REDUCE = "map_reduce"  # Parallel map per section -> hierarchical reduce
    REFINE = "refine"  # Sequential rolling refinement for narrative continuity
    QUERY_FOCUSED = "query_focused"  # Retrieval-filtered synthesis for a specific focus
    STUDY_ROADMAP = "study_roadmap"  # Structured learning roadmap + Mermaid diagram for books/guides


class RouteType(StrEnum):
    """Adaptive query router destinations inside the Agentic RAG orchestrator."""

    DIRECT_ANSWER = "direct_answer"  # Greeting / chitchat / meta question (no retrieval needed)
    SIMPLE_RAG = "simple_rag"  # Standard single-pass hybrid RAG + CRAG + Self-RAG
    MULTI_HOP_RAG = "multi_hop_rag"  # Complex query decomposed into sub-questions + iterative search
    SUMMARIZE_DOC = "summarize_doc"  # Whole-document summarization routed to SummarizationEngine
    COMPARE_DOCS = "compare_docs"  # Cross-document comparison querying each doc separately
    WEB_SEARCH = "web_search"  # Live web search route (only when opt-in enable_web_search=True)
    MCP_TOOLS = "mcp_tools"  # Universal MCP server tools (GitHub repos & any user-added MCP server)


# =============================================================================
# 1. Ingestion & Storage Schemas
# =============================================================================


class ParsedPage(BaseModel):
    """A single logical page/section extracted by a document parser."""

    page_number: int = Field(ge=1)
    text: str
    section_title: str = "General"


class ParentChunk(BaseModel):
    """
    Large context block stored in Neon PostgreSQL for Parent-Child (Small-to-Big) RAG.
    Child chunks reference this via `parent_id`.
    """

    parent_id: str
    doc_id: str
    document_name: str
    chunk_index: int
    page_number: int
    section_title: str
    text: str
    token_count: int


class ChildChunk(BaseModel):
    """
    Fine-grained searchable chunk indexed in BOTH Qdrant (dense) and BM25 (sparse).
    `enriched_text` contains the Contextual Retrieval header prepended to `text`.
    """

    chunk_id: str
    parent_id: str
    doc_id: str
    document_name: str
    chunk_index: int
    page_number: int
    section_title: str
    text: str  # Original clean chunk text (shown in citations)
    enriched_text: str  # Context-prefixed text (used for embedding & BM25 indexing)
    token_count: int
    char_start: int = 0
    char_end: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Metadata for an indexed document persisted in Neon PostgreSQL."""

    doc_id: str
    filename: str
    file_type: str
    content_hash: str
    file_size_bytes: int
    page_count: int
    parent_chunk_count: int
    child_chunk_count: int
    total_tokens: int
    chunking_strategy: ChunkingStrategy
    contextual_enrichment: bool = True
    owner_id: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class IngestionResult(BaseModel):
    """Response returned after ingesting a document."""

    document: DocumentRecord
    deduplicated: bool = False
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


# =============================================================================
# 2. Retrieval & RAG Lab Configuration Schemas
# =============================================================================


class RetrievalConfig(BaseModel):
    """
    Per-request RAG configuration knobs!
    Exposing these lets users in the RAG Lab toggle every concept live
    (e.g., Hybrid vs Dense vs BM25, Reranker ON/OFF, HyDE ON/OFF, CRAG ON/OFF)
    and immediately observe the impact on retrieval scores, traces, and answers.
    """

    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID
    dense_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=200)
    retrieval_top_k: int = Field(default=15, ge=1, le=50)
    rerank_top_k: int = Field(default=5, ge=1, le=20)
    reranker_backend: RerankerBackend = RerankerBackend.FLASHRANK
    enable_mmr: bool = True
    mmr_lambda: float = Field(default=0.7, ge=0.0, le=1.0)
    enable_parent_expansion: bool = True
    enable_lost_in_middle: bool = True
    enable_contextual_compression: bool = False
    enable_query_rewrite: bool = True
    enable_multi_query: bool = False
    enable_hyde: bool = False
    enable_crag: bool = True
    enable_self_rag: bool = True
    enable_web_search: bool = False  # Privacy-first opt-in CRAG web fallback & live web search
    enable_mcp_tools: bool = True  # Allow routing to enabled MCP servers when explicitly referenced/active
    mcp_server_ids: list[str] | None = None  # Optional subset of MCP servers to allow for this request
    github_repo_url: str | None = None  # Optional active GitHub repo context for chat Q&A
    github_ref: str | None = None  # Optional GitHub branch/tag/SHA
    github_token: str | None = None  # Optional per-request GitHub PAT (never persisted)
    enable_semantic_cache: bool = True
    max_agent_iterations: int = Field(default=3, ge=1, le=5)
    doc_ids: list[str] | None = None  # Optional metadata filter restricting search to specific docs


class RetrievedChunk(BaseModel):
    """
    A candidate passage flowing through the Retrieval -> Fusion -> Rerank -> Context stages.
    Preserves scores from EVERY stage for full transparency and explainability!
    """

    chunk_id: str
    parent_id: str
    doc_id: str
    document_name: str
    page_number: int
    section_title: str
    text: str  # Child chunk snippet
    context_text: str  # Expanded parent text (or child text if parent expansion is off)
    dense_score: float | None = None
    sparse_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
    retrieval_methods: list[str] = Field(default_factory=list)  # e.g. ["dense", "bm25"] or ["web_search"] or ["mcp:github"]
    crag_grade: str | None = None  # "relevant" | "ambiguous" | "irrelevant"
    source_type: Literal["document", "web", "mcp"] = "document"
    source_url: str | None = None


# =============================================================================
# 3. Citations, Agentic Trace & Chat Schemas
# =============================================================================


class Citation(BaseModel):
    """Structured source attribution mapped to inline `[index]` markers in the answer."""

    index: int  # 1-based citation number corresponding to `[1]`, `[2]`, ...
    chunk_id: str
    parent_id: str
    doc_id: str
    document_name: str
    page_number: int
    section_title: str
    snippet: str  # Exact supporting excerpt from the source document
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
    retrieval_methods: list[str] = Field(default_factory=list)
    cited_in_answer: bool = True  # True if the LLM actually referenced `[index]`
    source_type: Literal["document", "web", "mcp"] = "document"
    source_url: str | None = None


class AgentStep(BaseModel):
    """One observable step in the Agentic RAG pipeline execution trace."""

    step_number: int
    stage: str  # e.g. "guardrail", "cache", "router", "query_transform", "hybrid_search", "rerank", "crag", "generate", "self_rag"
    title: str
    detail: str
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Output of the Self-RAG Faithfulness (Hallucination) & Usefulness verifier."""

    is_grounded: bool = True
    faithfulness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    usefulness_score: float = Field(default=1.0, ge=0.0, le=1.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    reasoning: str = ""
    regenerated: bool = False


class ConversationMessage(BaseModel):
    """A single turn in multi-turn chat history."""

    role: str  # "user" | "assistant"
    content: str
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class ImageAttachment(BaseModel):
    """Inline image attached to a multimodal chat request."""

    filename: str = Field(default="image.png", max_length=180)
    mime_type: str = Field(default="image/png", max_length=64)
    data_base64: str = Field(..., min_length=16)


class ChatRequest(BaseModel):
    """Request payload for `/api/chat` and `/api/chat/stream` (supports text + images)."""

    query: str = Field(default="", max_length=4000)
    session_id: str = Field(default="default")
    config: RetrievalConfig = Field(default_factory=RetrievalConfig)
    images: list[ImageAttachment] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def _require_query_or_images(self) -> ChatRequest:
        if not self.query.strip() and not self.images:
            raise ValueError("Provide a question or attach at least one image.")
        return self


class ChatResponse(BaseModel):
    """Complete Agentic RAG response including answer, citations, trace, and verification."""

    answer: str
    session_id: str
    route: RouteType
    rewritten_query: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    trace: list[AgentStep] = Field(default_factory=list)
    verification: VerificationResult | None = None
    cache_hit: bool = False
    prompt_cache_hit: bool = False
    total_latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


# =============================================================================
# 4. Long-Document Summarization Schemas
# =============================================================================


class SummarizeRequest(BaseModel):
    """Request payload for long-document summarization."""

    doc_id: str
    mode: SummarizationMode = SummarizationMode.MAP_REDUCE
    focus_query: str | None = Field(
        default=None,
        description="Optional topic/question for Query-Focused Summarization.",
    )
    max_words: int = Field(default=600, ge=100, le=3000)


class SectionSummary(BaseModel):
    """Summary of one logical batch/section of a long document with page anchors."""

    section_title: str
    page_range: str  # e.g., "p. 1-3"
    summary: str
    key_points: list[str] = Field(default_factory=list)


class SummarizeResponse(BaseModel):
    """Structured long-document summary with citations and processing telemetry."""

    doc_id: str
    document_name: str
    mode: SummarizationMode
    executive_summary: str
    key_takeaways: list[str] = Field(default_factory=list)
    section_summaries: list[SectionSummary] = Field(default_factory=list)
    mermaid_diagram: str | None = None
    markdown_report: str
    chunks_processed: int
    total_tokens_processed: int
    duration_ms: float = 0.0


# =============================================================================
# 5. RAG Evaluation (RAGAS-style) Schemas
# =============================================================================


class EvalSample(BaseModel):
    """One benchmark test case for evaluating the RAG pipeline."""

    question: str
    expected_answer: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_doc_name: str | None = None


class EvalRequest(BaseModel):
    """Run evaluation on custom samples or the built-in RAG benchmark suite."""

    samples: list[EvalSample] | None = None
    config: RetrievalConfig = Field(default_factory=RetrievalConfig)


class EvalSampleResult(BaseModel):
    """Per-question evaluation metrics across both Retrieval and Generation."""

    question: str
    generated_answer: str
    recall_at_k: float
    mrr: float  # Mean Reciprocal Rank
    ndcg_at_k: float  # Normalized Discounted Cumulative Gain
    faithfulness: float  # Groundedness of answer in retrieved context
    answer_relevance: float  # How directly answer addresses question
    context_precision: float  # Signal-to-noise ratio of retrieved chunks
    citation_accuracy: float  # Fraction of cited markers pointing to valid chunks
    latency_ms: float


class EvalReport(BaseModel):
    """Aggregate RAGAS-style evaluation report across all benchmark questions."""

    sample_count: int
    avg_recall_at_k: float
    avg_mrr: float
    avg_ndcg_at_k: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_context_precision: float
    avg_citation_accuracy: float
    avg_latency_ms: float
    results: list[EvalSampleResult]


# =============================================================================
# 6. Authentication & User Account Schemas
# =============================================================================


class UserRecord(BaseModel):
    """Internal user record stored in Neon PostgreSQL (never returned directly)."""

    user_id: str
    email: str
    full_name: str
    password_hash: str | None = None
    auth_provider: Literal["email", "github"] = "email"
    github_id: str | None = None
    avatar_url: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class UserPublic(BaseModel):
    """Safe user profile returned to the frontend (zero secret fields)."""

    user_id: str
    email: str
    full_name: str
    auth_provider: Literal["email", "github"] = "email"
    avatar_url: str | None = None
    created_at: str


class SignupRequest(BaseModel):
    """Account registration payload."""

    full_name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    """Email/password sign-in payload."""

    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class RefreshTokenRequest(BaseModel):
    """Refresh JWT token payload."""

    refresh_token: str = Field(..., min_length=10)


class UpdateProfileRequest(BaseModel):
    """Profile & password update payload for `/api/auth/me`."""

    full_name: str | None = Field(default=None, min_length=2, max_length=100)
    current_password: str | None = Field(default=None, min_length=1, max_length=128)
    new_password: str | None = Field(default=None, min_length=8, max_length=128)


class AuthResponse(BaseModel):
    """Authenticated session payload returned by signup, login, and refresh."""

    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


class AuthProvidersResponse(BaseModel):
    """Enabled login methods advertised to the login/signup UI."""

    email: bool = True
    github: bool = False


# =============================================================================
# 7. Universal Pluggable MCP Host & GitHub Repository Schemas
# =============================================================================

MCPTransport = Literal["builtin", "streamable_http", "sse", "stdio"]


class MCPToolDefinition(BaseModel):
    """Standardized tool schema discovered from any MCP server."""

    server_id: str
    server_name: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


class MCPServerRecord(BaseModel):
    """Internal persisted MCP server configuration (includes secret headers/env)."""

    server_id: str
    owner_id: str | None = None
    name: str
    description: str = ""
    transport: MCPTransport = "streamable_http"
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    is_builtin: bool = False
    cached_tools: list[MCPToolDefinition] = Field(default_factory=list)
    status: Literal["connected", "configured", "error", "disabled"] = "configured"
    last_error: str | None = None
    created_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class MCPServerPublic(BaseModel):
    """Safe API view of an MCP server (secret values are NEVER echoed back)."""

    server_id: str
    name: str
    description: str = ""
    transport: MCPTransport
    url: str | None = None
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    header_keys: list[str] = Field(default_factory=list)
    env_keys: list[str] = Field(default_factory=list)
    has_credentials: bool = False
    enabled: bool = True
    is_builtin: bool = False
    tools: list[MCPToolDefinition] = Field(default_factory=list)
    status: Literal["connected", "configured", "error", "disabled"] = "configured"
    last_error: str | None = None
    created_at: str
    updated_at: str


class CreateMCPServerRequest(BaseModel):
    """Register any external MCP server (Streamable HTTP, SSE, or local Stdio)."""

    name: str = Field(..., min_length=2, max_length=80)
    description: str = Field(default="", max_length=400)
    transport: Literal["streamable_http", "sse", "stdio"] = "streamable_http"
    url: str | None = Field(default=None, max_length=1000)
    command: str | None = Field(default=None, max_length=240)
    args: list[str] = Field(default_factory=list, max_length=32)
    headers: dict[str, str] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    discover_tools: bool = True


class UpdateMCPServerRequest(BaseModel):
    """Update an existing MCP server configuration or toggle its state."""

    name: str | None = Field(default=None, min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=400)
    url: str | None = Field(default=None, max_length=1000)
    command: str | None = Field(default=None, max_length=240)
    args: list[str] | None = None
    headers: dict[str, str] | None = None
    env: dict[str, str] | None = None
    enabled: bool | None = None


class MCPToolCallRequest(BaseModel):
    """Direct tool invocation payload for testing or explicit connector calls."""

    tool_name: str = Field(..., min_length=1, max_length=160)
    arguments: dict[str, Any] = Field(default_factory=dict)


class MCPToolCallResponse(BaseModel):
    """Normalized MCP tool execution response."""

    server_id: str
    server_name: str
    tool_name: str
    is_error: bool = False
    content: str = ""
    duration_ms: float = 0.0
    source_url: str | None = None


class GitHubInspectRequest(BaseModel):
    """Inspect a public or private GitHub repository via the GitHub MCP Server."""

    repo_url: str = Field(..., min_length=3, max_length=500)
    ref: str | None = Field(default=None, max_length=120)
    github_token: str | None = Field(default=None, max_length=300)
    force_refresh: bool = False


class GitHubFileEntry(BaseModel):
    """One readable text/code file inside a GitHub repository."""

    path: str
    directory: str
    filename: str
    language: str
    size_bytes: int
    line_count: int
    blob_url: str


class GitHubRepoOverviewResponse(BaseModel):
    """Full structural overview & file tree of a GitHub repository."""

    owner: str
    repo: str
    full_name: str
    ref: str
    html_url: str
    description: str = ""
    total_files: int
    skipped_files: int
    total_lines: int
    languages: dict[str, int] = Field(default_factory=dict)
    readme_preview: str = ""
    files: list[GitHubFileEntry] = Field(default_factory=list)
    from_cache: bool = False


class GitHubFileReadRequest(BaseModel):
    """Read and optionally AI-explain a single file in a GitHub repository."""

    repo_url: str = Field(..., min_length=3, max_length=500)
    file_path: str = Field(..., min_length=1, max_length=500)
    ref: str | None = Field(default=None, max_length=120)
    github_token: str | None = Field(default=None, max_length=300)
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=500, ge=1, le=5000)
    explain: bool = False


class GitHubFileReadResponse(BaseModel):
    """File source code + optional deep AI explanation."""

    repo_full_name: str
    ref: str
    file_path: str
    language: str
    total_lines: int
    start_line: int
    end_line: int
    truncated: bool = False
    blob_url: str
    content: str
    explanation: str | None = None


class GitHubExplainRepoRequest(BaseModel):
    """Explain EVERY readable file in a GitHub repository using batched Map-Reduce."""

    repo_url: str = Field(..., min_length=3, max_length=500)
    ref: str | None = Field(default=None, max_length=120)
    github_token: str | None = Field(default=None, max_length=300)
    path_prefix: str | None = Field(default=None, max_length=300)
    max_files: int = Field(default=120, ge=1, le=300)


class GitHubFileExplanation(BaseModel):
    """Structured explanation of a single file within a repository."""

    path: str
    directory: str
    language: str
    line_count: int
    blob_url: str
    role: str
    summary: str
    key_symbols: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)


class GitHubExplainRepoResponse(BaseModel):
    """Complete repository architecture overview + per-file explanations."""

    repo_full_name: str
    ref: str
    html_url: str
    architecture_overview: str
    files_explained: int
    total_repo_files: int
    explanations: list[GitHubFileExplanation] = Field(default_factory=list)
    duration_ms: float = 0.0


class GitHubIndexRepoRequest(BaseModel):
    """Index a GitHub repository into DocChat AI's Hybrid RAG Knowledge Base."""

    repo_url: str = Field(..., min_length=3, max_length=500)
    ref: str | None = Field(default=None, max_length=120)
    github_token: str | None = Field(default=None, max_length=300)
    path_prefix: str | None = Field(default=None, max_length=300)
    max_files: int = Field(default=120, ge=1, le=300)
    force_reindex: bool = False


class GitHubIndexRepoResponse(BaseModel):
    """Result of indexing a GitHub repository into Qdrant + BM25 + Neon Postgres."""

    repo_full_name: str
    ref: str
    files_indexed: int
    document: DocumentRecord
    deduplicated: bool = False
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


IssueSeverity = Literal["low", "medium", "high", "critical"]


class DiagnoseFileIssueRequest(BaseModel):
    """Ask AI to analyze a code snippet / error note and draft an AutoOps issue report."""

    repo_full_name: str = Field(default="", max_length=300)
    repo_url: str = Field(default="", max_length=500)
    ref: str = Field(default="main", max_length=120)
    file_path: str = Field(..., min_length=1, max_length=500)
    language: str = Field(default="Text", max_length=80)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    code_snippet: str = Field(default="", max_length=20000)
    user_note: str = Field(default="", max_length=6000)


class DiagnoseFileIssueResponse(BaseModel):
    """Structured AI diagnosis ready to dispatch to AutoOps AI (or any MCP server)."""

    title: str
    severity: IssueSeverity = "high"
    error_description: str
    suspected_root_cause: str = ""
    suggested_fix: str = ""


class DispatchFileIssueRequest(BaseModel):
    """Send a file error/issue directly to AutoOps AI (or any connected external MCP server)."""

    server_id: str | None = Field(default=None, max_length=120)
    tool_name: str | None = Field(default=None, max_length=160)
    title: str = Field(..., min_length=2, max_length=300)
    error_description: str = Field(..., min_length=2, max_length=12000)
    severity: IssueSeverity = "high"
    repo_full_name: str = Field(default="", max_length=300)
    repo_url: str = Field(default="", max_length=500)
    ref: str = Field(default="main", max_length=120)
    file_path: str = Field(default="", max_length=500)
    language: str = Field(default="", max_length=80)
    blob_url: str = Field(default="", max_length=800)
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    code_snippet: str = Field(default="", max_length=20000)
    file_explanation: str | None = Field(default=None, max_length=6000)
    override_arguments: dict[str, Any] | None = None
    dry_run: bool = False


class DispatchFileIssueResponse(BaseModel):
    """Result of schema-mapping and/or dispatching a file issue to an MCP server."""

    dispatched: bool = True
    server_id: str
    server_name: str
    tool_name: str
    mapped_arguments: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    content: str = ""
    source_url: str | None = None
    duration_ms: float = 0.0
