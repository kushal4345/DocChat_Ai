<img src="assets/icon.svg" width="56" height="56" alt="DocChat AI">

# DocChat AI — Production-Ready Agentic RAG & Long-Document Summarizer

A complete, production-engineered **Agentic RAG** and **Long-Document Summarization** platform built with **FastAPI**, **Qdrant**, **BM25**, **FlashRank Cross-Encoder**, **SQLite**, and **React + TypeScript + Tailwind CSS**.

Every file is intentionally modular, zero-black-box, and heavily commented so you can **both deploy it in production AND master every modern RAG concept from first principles**.

---

## Architecture Overview

```mermaid
flowchart TD
    U["User Query / Document Upload"] --> G["Security Guardrails (Prompt Injection + Validation)"]
    G --> C["Semantic Cache (Cosine >= 0.95 + Corpus Version)"]
    C -- Hit --> OUT["Streamed Answer + Citations + Trace"]
    C -- Miss --> R["Adaptive Query Router"]
    R -- direct_answer --> LLM_D["Direct Response"]
    R -- summarize_doc --> SUM["Long-Doc Summarizer (Map-Reduce / Refine / Query-Focused)"]
    R -- compare_docs --> CMP["Balanced Per-Doc Hybrid Search"]
    R -- simple_rag / multi_hop_rag --> QT["Query Transform (Rewrite / Multi-Query / Decompose / HyDE)"]
    QT --> HS["Hybrid Search: Qdrant Dense + BM25 Sparse + Weighted RRF"]
    HS --> RR["Cross-Encoder Rerank (FlashRank ONNX) + MMR Diversity"]
    RR --> CRAG["CRAG Relevance Grader"]
    CRAG -- Weak Evidence --> QT
    CRAG -- Accepted --> CB["Context Builder (Parent-Child Expansion + Compression + Lost-in-the-Middle Reorder)"]
    CB --> GEN["Grounded LLM Generation with Inline [1] [2] Citations"]
    GEN --> SR["Self-RAG Hallucination & Usefulness Verifier"]
    SR -- Ungrounded --> GEN
    SR -- Verified --> OUT
```

---

## Complete RAG Concept Mastery Map

Every major concept in modern production RAG is implemented cleanly in its own file:

| Category | RAG Concept | Implementation File |
|---|---|---|
| **Ingestion** | Multi-Format Parsing (PDF, DOCX, MD, HTML, TXT) + Page/Heading Tracking | `backend/app/ingestion/parsers.py` |
| **Ingestion** | SHA-256 Content Deduplication & Tri-Store Atomic Indexing | `backend/app/ingestion/pipeline.py` |
| **Chunking** | Fixed-Size, Recursive Structure-Aware, Semantic Breakpoint, Parent-Child (Small-to-Big), Contextual Retrieval Enrichment | `backend/app/ingestion/chunkers.py` |
| **Storage** | Dense Vector Store (Qdrant Embedded Local + Production Cluster) | `backend/app/storage/vector_store.py` |
| **Storage** | Sparse Lexical Index (Persistent BM25Okapi + Technical Tokenizer) | `backend/app/storage/bm25_store.py` |
| **Storage** | Relational Parent Store, Multi-Turn Memory, Semantic Cache, Telemetry | `backend/app/storage/sqlite_store.py` |
| **Query Transform** | Conversational Coreference Rewrite, Multi-Query, HyDE, Multi-Hop Decomposition, Step-Back | `backend/app/retrieval/query_transform.py` |
| **Hybrid Search** | Parallel Dense + Sparse Retrieval & Weighted Reciprocal Rank Fusion (RRF) | `backend/app/retrieval/hybrid_search.py` |
| **Reranking** | Cross-Encoder Reranking (FlashRank ONNX / LLM / Lexical) + MMR Diversity | `backend/app/retrieval/reranker.py` |
| **Context Eng.** | Parent-Child Expansion, Contextual Compression, Lost-in-the-Middle Reordering, Token Budgeting | `backend/app/retrieval/context_builder.py` |
| **Agentic RAG** | Adaptive Query Router (5 Routes) | `backend/app/agent/router.py` |
| **Agentic RAG** | CRAG Relevance Grader & Self-RAG Hallucination/Usefulness Verifier | `backend/app/agent/grader.py` |
| **Agentic RAG** | Agent Toolbelt & Explicit State-Machine Orchestrator with Live SSE Trace | `backend/app/agent/tools.py`, `backend/app/agent/orchestrator.py` |
| **Citations** | Strict `[1]`/`[2]` Grounding, Hallucinated-Citation Sanitizer, Source Attribution | `backend/app/agent/citations.py` |
| **Summarization** | Long-Document Map-Reduce (Parallel Hierarchical), Iterative Refine, Query-Focused | `backend/app/summarization/engine.py` |
| **Production** | Direct & Indirect Prompt-Injection Defense, File Security, Sliding-Window Rate Limiter | `backend/app/guardrails/security.py`, `backend/app/main.py` |
| **Production** | Embedding Semantic Cache with Automatic Corpus-Version Invalidation | `backend/app/guardrails/semantic_cache.py` |
| **Evaluation** | RAGAS-Style Suite (`Recall@K`, `MRR`, `NDCG@K`, `Faithfulness`, `Relevance`, `Citation Accuracy`) | `backend/app/evaluation/evaluator.py` |
| **Frontend UI** | Real-Time SSE Streaming Chat, Clickable Citations, Source Score Drawer, RAG Lab, Summarizer, Eval Dashboard | `frontend/src/` |

---

## Quick Start (Local Development — Zero External Services Needed!)

DocChat AI runs locally using **embedded on-disk Qdrant**, **SQLite WAL**, and **FlashRank ONNX** — no Docker required to get started!

### 1. Configure Environment
```bash
cp .env.example .env
# Add your GEMINI_API_KEY (recommended) or OPENAI_API_KEY (or set LLM_PROVIDER=ollama)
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
1. Open **http://localhost:5173**
2. Click **Samples** in the left sidebar to ingest the two built-in technical handbooks (`production_rag_handbook.md` and `long_document_summarization_guide.md`).
3. Ask a question in **Agentic Chat**, click **RAG Lab** to toggle Hybrid vs Dense vs BM25, Reranker, HyDE, CRAG, or Self-RAG, and click any **`[1]`** citation pill to inspect its exact Dense/BM25/RRF/Rerank score breakdown!
4. Open **Long-Doc Summarizer** to test Map-Reduce, Iterative Refine, and Query-Focused summarization.
5. Open **RAGAS Eval & Telemetry** and click **Run RAGAS Benchmark**!

---

## Production Deployment (Docker Compose + Dedicated Qdrant)

```bash
cp .env.example .env   # Add your API key
docker compose up --build -d
# Frontend UI: http://localhost:3000
# Backend API Docs (Swagger): http://localhost:8000/docs
# Qdrant Dashboard: http://localhost:6333/dashboard
```

---

## Running Tests & Linting

```bash
# Backend (21 automated unit + E2E + SSE tests — runs completely offline!)
cd backend
uv run ruff check app tests
uv run pytest -v

# Frontend (strict TypeScript + Vite build)
cd frontend
npm run build
```

See [docs/RAG_LEARNING_GUIDE.md](docs/RAG_LEARNING_GUIDE.md) for the complete file-by-file educational deep dive!
