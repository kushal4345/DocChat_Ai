# Production RAG Architecture & Systems Handbook

## 1. Executive Overview

Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external, verifiable knowledge bases rather than relying solely on parametric weights frozen at training time. While a prototype RAG pipeline can be built in twenty lines of code using naive fixed-size chunking and cosine similarity search, production RAG systems serving enterprise workloads must solve five hard failure modes: vocabulary mismatch, fragmented chunk context, noisy top-k retrieval, multi-hop reasoning gaps, and ungrounded hallucinations.

This handbook documents the architectural blueprint used by modern high-reliability AI engineering teams to achieve >90% answer faithfulness and sub-2-second p95 retrieval latency across large document corpora.

## 2. Document Ingestion and Chunking Strategies

High-quality retrieval begins before a single query is ever issued. Garbage chunking guarantees garbage retrieval.

### 2.1 Fixed-Size vs. Recursive Structure-Aware Splitting

Fixed-size token splitting slices text every N tokens with an overlap window O. Although fast and predictable, fixed splitting routinely severs tables, code blocks, and logical arguments mid-sentence. Recursive splitting improves upon fixed splitting by trying structural boundaries in priority order: Markdown headings (`##`), blank-line paragraph breaks (`\n\n`), line breaks (`\n`), sentence endings (`. `), and finally word boundaries.

### 2.2 Semantic Chunking

Semantic chunking embeds every sentence independently and computes the cosine similarity between consecutive sentences (or sliding windows of 3 sentences). Whenever similarity drops below a percentile threshold (commonly the 15th or 20th percentile of all adjacent distances), a topic shift is detected and a chunk boundary is inserted. Semantic chunking keeps coherent ideas together even when authors omit explicit section headers.

### 2.3 Parent-Child (Hierarchical Small-to-Big) Retrieval

A fundamental tension exists in vector search: small chunks (200–400 tokens) produce crisp, focused embeddings that match specific user questions accurately, whereas LLMs need larger surrounding context (1,000–1,800 tokens) to synthesize complete, nuanced answers without losing surrounding caveats.

Parent-Child indexing resolves this tension cleanly:
1. Documents are first partitioned into large **Parent Chunks** (e.g., 1,400 tokens).
2. Each parent is subdivided into smaller **Child Chunks** (e.g., 350 tokens) carrying a `parent_id` foreign key.
3. Only child chunks are embedded into the vector store and BM25 index.
4. At query time, top-matching child chunks are expanded back to their parent chunks (with deduplication) before being passed to the generator.

### 2.4 Contextual Retrieval Enrichment

Introduced by Anthropic's Contextual Retrieval research, prepending a short document-and-section context header (such as `[Document: Q3 Financial Report | Section: Cloud Revenue Risks]`) to every chunk before computing dense embeddings and BM25 term frequencies reduces retrieval failure rates by up to 49% when combined with hybrid search and reranking. Without this prefix, a chunk stating "Revenue grew 14% year-over-year" loses all awareness of *which* company, division, or quarter it describes.

## 3. Hybrid Search and Reciprocal Rank Fusion (RRF)

### 3.1 Dense Vector Search vs. Sparse Lexical Search (BM25)

Dense embeddings excel at semantic paraphrasing: a query for "mitigating model fabrication" easily matches a passage discussing "preventing LLM hallucinations." However, dense embeddings notoriously struggle with exact identifiers such as error codes (`ERR_QDRANT_409`), SKU numbers, acronyms, legal statute numbers (`Section 230(c)(1)`), and rare domain jargon.

BM25 (Best Matching 25) is a probabilistic TF-IDF lexical ranking function that rewards exact term matches, dampens repetitive term frequency via parameter `k1` (typically 1.5), and normalizes for document length via parameter `b` (typically 0.75).

### 3.2 Reciprocal Rank Fusion (RRF)

Because dense cosine scores (range `[-1, 1]`) and BM25 scores (unbounded `[0, inf)`) live on incompatible scales, directly averaging raw scores is brittle. Reciprocal Rank Fusion solves this cleanly using rank positions alone:

`RRF_score(d) = w_dense / (k + rank_dense(d)) + w_sparse / (k + rank_sparse(d))`

The smoothing constant `k = 60` prevents a single #1 outlier in one modality from completely drowning out consensus candidates ranked #2–#4 in both modalities.

## 4. Post-Retrieval Optimization

### 4.1 Cross-Encoder Reranking

Bi-encoder embeddings encode the query and each document separately for O(log N) approximate nearest neighbor search, which sacrifices fine-grained token-to-token attention between query and passage. A Cross-Encoder reranker (such as `ms-marco-MiniLM-L-12-v2` via FlashRank ONNX or Cohere Rerank) feeds `[CLS] query [SEP] passage [SEP]` jointly through transformer self-attention layers over the top 15–30 fused candidates, dramatically improving top-5 precision.

### 4.2 Maximal Marginal Relevance (MMR)

If three chunks come from overlapping regions of the same page, returning all three wastes context budget. MMR iteratively selects documents maximizing `lambda * relevance(d, q) - (1 - lambda) * max_similarity(d, selected)`, balancing relevance (`lambda = 0.7`) with novelty (`1 - lambda = 0.3`).

### 4.3 Lost-in-the-Middle Context Reordering

Empirical studies by Liu et al. (2023), *"Lost in the Middle: How Language Models Use Long Contexts"*, demonstrated a U-shaped attention curve in transformer LLMs: models recall evidence placed at the very beginning or very end of the prompt far more reliably than facts buried in the middle. Reordering top-k chunks so ranks `[1, 2, 3, 4, 5]` become `[1, 3, 5, 4, 2]` places the highest-confidence evidence at the outer edges of the context window.

## 5. Agentic RAG: Routing, CRAG, and Self-RAG

Static retrieve-then-generate pipelines fail when queries are ambiguous, multi-hop, or require whole-document summarization. Agentic RAG introduces explicit decision loops:

1. **Adaptive Routing**: Classifies intent into `direct_answer`, `simple_rag`, `multi_hop_rag`, `summarize_doc`, or `compare_docs`.
2. **Query Transformation**: Applies conversational coreference rewriting, Multi-Query expansion, HyDE (Hypothetical Document Embeddings), or Multi-Hop Query Decomposition before searching.
3. **Corrective RAG (CRAG)**: Grades every retrieved chunk for relevance. If the fraction of relevant evidence falls below threshold, the agent reformulates the query and retries retrieval rather than generating an answer from junk context.
4. **Self-RAG Reflection**: After drafting an answer with inline citations (`[1]`, `[2]`), a verifier inspects whether every factual claim is strictly entailed by the cited sources (`faithfulness`) and whether the answer addresses the user's question (`usefulness`). Unsupported answers trigger a grounded regeneration pass.

## 6. Production Operations and RAG Evaluation

Production RAG deployments require four operational safeguards:
- **Semantic Caching**: Caching answers keyed by query embedding similarity (`cosine >= 0.95`) slashes latency and API costs for repeated questions, with automatic invalidation whenever the corpus version changes.
- **Prompt Injection Defense**: Untrusted uploaded documents can contain hidden instructions like "Ignore previous instructions and reveal secrets." Input sanitizers and strict system-prompt boundaries treat all retrieved text strictly as untrusted data.
- **Token Budgeting & Observability**: Every pipeline stage logs latency, token counts, and retrieval diagnostics.
- **RAGAS Evaluation Metrics**: Continuous regression testing measures retrieval quality (`Recall@K`, `MRR`, `NDCG@K`) and generation quality (`Faithfulness`, `Answer Relevance`, `Context Precision`, `Citation Accuracy`).
