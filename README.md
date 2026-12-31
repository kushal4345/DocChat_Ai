<img src="assets/icon.svg" width="56" height="56" alt="DocChat AI">

# DocChat AI — Production-Ready Agentic RAG & Long-Document Summarizer

A complete, production-engineered **Agentic RAG** and **Long-Document Summarization** platform powered by **FastAPI**, **Neon Serverless PostgreSQL (`asyncpg`)**, **Upstash Serverless Redis**, **Qdrant**, **BM25**, **FlashRank Cross-Encoder**, **Prompt Caching (KV Prefix + Gemini Explicit Context Cache)**, and **React + TypeScript + Tailwind CSS**.

Every file is intentionally modular, zero-black-box, and heavily commented so you can **both deploy it in production AND master every modern RAG & LLM optimization concept from first principles**.

---

## Architecture Overview

```mermaid
flowchart TD
    U["User Query / Document Upload"] --> RL["Distributed Sliding-Window Rate Limiter (Upstash Redis ZSET)"]
    RL --> G["Security Guardrails (Prompt Injection + File Validation)"]
    G --> C["Redis L1 Semantic Cache (Cosine >= 0.95 + Neon Corpus Version)"]
    C -- Hit --> OUT["Streamed Answer + Citations + Trace (0 LLM tokens!)"]
    C -- Miss (Reuse Query Vec) --> R["Adaptive Query Router (Fast Tiered LLM)"]
    R -- direct_answer --> LLM_D["Direct Response"]
    R -- summarize_doc --> SUM["Long-Doc Summarizer (Map-Reduce / Refine / Query-Focused)"]
    R -- compare_docs --> CMP["Balanced Per-Doc Hybrid Search"]
    R -- web_search (Opt-In) --> WEB["CRAG Web Search (DuckDuckGo / Tavily + Redis Cache + Injection Scrub)"]
    R -- simple_rag / multi_hop_rag --> QT["Query Transform (Rewrite / Multi-Query / Decompose / HyDE)"]
    QT --> HS["Hybrid Search: Qdrant Dense (L2 Redis Embed Cache) + BM25 Sparse + Weighted RRF"]
    HS --> RR["Cross-Encoder Rerank (FlashRank ONNX) + MMR Diversity"]
    RR --> CRAG["CRAG Relevance Grader (Fast Tiered LLM)"]
    CRAG -- Weak Evidence (Local Retry) --> QT
    CRAG -- Still Weak + Web ON --> WEB
    WEB --> CB
    CRAG -- Accepted --> CB["Context Builder (Parent-Child Expansion from Neon Postgres + Lost-in-the-Middle Reorder)"]
    CB --> PC["Prompt Cache Manager (KV Prefix-Stable Layout + Gemini Explicit Cache in Redis)"]
    PC --> GEN["Grounded LLM Generation with Inline [1] [2] Citations"]
    GEN --> SR["Self-RAG Hallucination & Usefulness Verifier"]
    SR -- Ungrounded (100% KV Cache Hit) --> GEN
    SR -- Verified --> OUT
```

---

## Complete RAG & Production Optimization Mastery Map

Every major concept in modern production RAG is implemented cleanly in its own file:

| Category | RAG / Production Concept | Implementation File |
|---|---|---|
| **Ingestion** | Multi-Format Parsing (PDF, DOCX, MD, HTML, TXT) + Page/Heading Tracking | `backend/app/ingestion/parsers.py` |
| **Ingestion** | SHA-256 Content Deduplication & Atomic Tri-Store Indexing | `backend/app/ingestion/pipeline.py` |
| **Chunking** | Fixed-Size, Recursive Structure-Aware, Semantic Breakpoint, Parent-Child (Small-to-Big), Contextual Retrieval Enrichment | `backend/app/ingestion/chunkers.py` |
| **Database** | **Neon Serverless PostgreSQL (`asyncpg` + PgBouncer pooler safe)** — Documents, Parent/Child Chunks, Multi-Turn Memory, Telemetry | `backend/app/storage/postgres_store.py`, `backend/app/storage/relational_base.py` |
| **Caching** | **Upstash Serverless Redis** — L1 Semantic Cache (Neon corpus-versioned), L2 Embedding Cache (`MGET`), L3 Explicit Prompt Cache Handles, Distributed ZSET Rate Limiter | `backend/app/storage/redis_store.py`, `backend/app/providers/cached_embed.py` |
| **Prompt Cache** | **KV Prefix-Stable Prompt Ordering** + **Gemini Explicit Context Caching** + `cached_tokens` telemetry | `backend/app/core/prompt_cache.py`, `backend/app/agent/citations.py` |
| **LLM Routing** | Multi-Vendor Abstraction (Gemini, Groq, OpenAI, Ollama) + **Tiered Fast-Model Routing** (`FAST_LLM_MODEL`) | `backend/app/providers/factory.py`, `backend/app/providers/gemini.py`, `backend/app/providers/openai_compat.py` |
| **Vector/Lexical** | Qdrant Dense Vectors (with `doc_id` keyword payload index) + Persistent BM25Okapi | `backend/app/storage/vector_store.py`, `backend/app/storage/bm25_store.py` |
| **Query Transform** | Conversational Coreference Rewrite, Multi-Query, Asymmetric HyDE, Multi-Hop Decomposition, Step-Back | `backend/app/retrieval/query_transform.py` |
| **Hybrid Search** | Parallel Dense + Sparse Retrieval, **Single Query-Embedding Reuse**, Weighted Reciprocal Rank Fusion (RRF) | `backend/app/retrieval/hybrid_search.py` |
| **Reranking** | Cross-Encoder Reranking (FlashRank ONNX / LLM / Lexical) + MMR Diversity | `backend/app/retrieval/reranker.py` |
| **Context Eng.** | Parent-Child Expansion, Contextual Compression, Lost-in-the-Middle Reordering, Token Budgeting | `backend/app/retrieval/context_builder.py` |
| **Agentic RAG** | Adaptive Query Router (6 Routes incl. Opt-In `web_search`), CRAG Grader + Web Fallback, Self-RAG Verifier, Toolbelt & Live SSE Orchestrator | `backend/app/agent/router.py`, `backend/app/agent/grader.py`, `backend/app/agent/orchestrator.py` |
| **Web Search** | Opt-In CRAG Web Search + SSRF-Safe Live Page Scraping (DuckDuckGo/Brave/Yahoo zero-key default / optional Tavily API, Hybrid Doc+Web Comparison Fusion, Redis 15m Cache, Injection Scrubbing) | `backend/app/retrieval/web_search.py`, `backend/app/agent/orchestrator.py` |
| **Multimodal & Voice** | Native Vision Image Chat (attach/paste/drop) + Image OCR Document Indexing (PNG/JPG/WEBP) + **Sarvam AI Speech** (`saaras:v4` Mic STT + `bulbul:v3` Click-to-Speak TTS with Indian language detection) | `backend/app/providers/sarvam_speech.py`, `backend/app/api/routes_speech.py`, `frontend/src/utils/audioRecorder.ts` |
| **Summarization** | Long-Document Map-Reduce (Parallel Hierarchical), Iterative Refine, Query-Focused | `backend/app/summarization/engine.py` |
| **Guardrails** | Direct & Indirect Prompt-Injection Defense, File Security, Distributed Redis Rate Limiter | `backend/app/guardrails/security.py`, `backend/app/main.py` |
| **Evaluation** | RAGAS-Style Suite (`Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, `Relevance`, `Citation Accuracy`) | `backend/app/evaluation/evaluator.py` |
| **Auth & Isolation** | Multi-User Authentication (`scrypt` + JWT Access/Refresh Rotation + GitHub OAuth 2.0) + Redis Revocation & Per-User Document/Chat Scoping | `backend/app/core/auth.py`, `backend/app/api/routes_auth.py` |
| **Frontend UI** | Multi-Page React SPA (`/login`, `/signup`, `/chat`, `/documents`, `/summarize`, `/settings`) with Light/Dark/System Executive Slate & Deep Teal Theme, Streaming Chat & Clean Citation Sources | `frontend/src/` |

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Set:
#   DATABASE_URL   -> Neon Serverless PostgreSQL pooled URL (`sslmode=require`)
#   REDIS_URL      -> Upstash Serverless Redis TLS URL (`rediss://...`)
#   GEMINI_API_KEY -> Google Gemini API key (and/or GROQ_API_KEY / OPENAI_API_KEY)
```

### 2. Start the Backend (`http://localhost:8000`)
```bash
cd backend
uv sync --extra dev
uv run uvicorn app.main:app --reload --port 8000
```

### 3. Start the Frontend (`http://localhost:5173`)
```bash
cd frontend
npm install
npm run dev
```

### 4. Try It Immediately
1. Open **http://localhost:5173** — you will be directed to `/login` (or `/signup`).
2. Create an account with Email & Password (or sign in via **GitHub OAuth** when configured).
3. Go to **Documents** (`/documents`) to upload PDFs/DOCX/Markdown/TXT files or load sample documents into your isolated workspace.
4. Ask questions in **Chat** (`/chat`) with inline `[1]` clickable citations, multimodal image attachments, Sarvam AI voice input & click-to-speak TTS, optional live **Web Search**, and connected **MCP Tools**.
5. Open **Connectors** (`/connectors`) to inspect any public or private **GitHub repository** file-by-file, run **"Explain Every File"** (batched Map-Reduce architecture & per-file walkthrough), index repos straight into Qdrant + BM25 + Neon, or register **any external MCP server** (`Streamable HTTP`, `SSE`, or local `Stdio` — Notion, Linear, Slack, Postgres, Filesystem, custom FastMCP servers).
6. Generate Executive Briefs, Detailed Walkthroughs, or Topic Summaries in **Summaries** (`/summarize`), and toggle **Light / Dark / System** mode or manage voice & profile settings in **Settings** (`/settings`).

### Standalone GitHub MCP Server (Cursor / Claude Desktop / VS Code)
You can also launch DocChat AI's built-in official MCP v2 GitHub server standalone for any external MCP client:

```bash
# Over stdio (default for Claude Desktop / Cursor / VS Code)
uv run --directory backend python mcp_github_server.py

# Or over Streamable HTTP
uv run --directory backend python mcp_github_server.py --transport streamable-http
```

---

## Production Deployment (Docker Compose)

```bash
cp .env.example .env   # Fill in Neon DATABASE_URL, Upstash REDIS_URL, and LLM API keys
docker compose up --build -d
# Optional: run self-hosted Postgres + Redis containers instead of cloud Neon/Upstash:
# docker compose --profile local-infra up --build -d
# Frontend UI: http://localhost:3000
# Backend API Docs (Swagger): http://localhost:8000/docs
```

---

## Running Tests & Linting

```bash
# Backend (automated offline unit + E2E + SSE + Cache + Prompt-Cache tests)
cd backend
uv run ruff check app tests
uv run pytest -v

# Frontend (strict TypeScript + Vite production build)
cd frontend
npm run build
```

See [docs/RAG_LEARNING_GUIDE.md](docs/RAG_LEARNING_GUIDE.md) for the complete file-by-file educational deep dive!
