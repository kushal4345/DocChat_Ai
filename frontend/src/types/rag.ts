/**
 * ============================================================================
 * STRICT TYPESCRIPT CONTRACTS MIRRORING BACKEND PYDANTIC SCHEMAS
 * ============================================================================
 * Keeping frontend types 1-to-1 with `backend/app/models/schemas.py` ensures
 * full compile-time safety across ingestion, hybrid search, citations,
 * Agentic RAG SSE traces, long-document summarization, and RAGAS evaluation.
 */

export type ChunkingStrategy = 'parent_child' | 'recursive' | 'semantic' | 'fixed';
export type RetrievalMode = 'hybrid' | 'dense' | 'sparse';
export type RerankerBackend = 'flashrank' | 'llm' | 'lexical' | 'none';
export type SummarizationMode = 'map_reduce' | 'refine' | 'query_focused';
export type RouteType =
  | 'direct_answer'
  | 'simple_rag'
  | 'multi_hop_rag'
  | 'summarize_doc'
  | 'compare_docs'
  | 'web_search';

export interface DocumentRecord {
  doc_id: string;
  filename: string;
  file_type: string;
  content_hash: string;
  file_size_bytes: number;
  page_count: number;
  parent_chunk_count: number;
  child_chunk_count: number;
  total_tokens: number;
  chunking_strategy: ChunkingStrategy;
  contextual_enrichment: boolean;
  created_at: string;
}

export interface IngestionResult {
  document: DocumentRecord;
  deduplicated: boolean;
  warnings: string[];
  duration_ms: number;
}

export interface ParentChunk {
  parent_id: string;
  doc_id: string;
  document_name: string;
  chunk_index: number;
  page_number: number;
  section_title: string;
  text: string;
  token_count: number;
}

export interface ChildChunk {
  chunk_id: string;
  parent_id: string;
  doc_id: string;
  document_name: string;
  chunk_index: number;
  page_number: number;
  section_title: string;
  text: string;
  enriched_text: string;
  token_count: number;
}

export interface DocumentChunksResponse {
  document: DocumentRecord;
  parent_chunks: ParentChunk[];
  child_chunks: ChildChunk[];
}

export interface RetrievalConfig {
  retrieval_mode: RetrievalMode;
  dense_weight: number;
  sparse_weight: number;
  rrf_k: number;
  retrieval_top_k: number;
  rerank_top_k: number;
  reranker_backend: RerankerBackend;
  enable_mmr: boolean;
  mmr_lambda: number;
  enable_parent_expansion: boolean;
  enable_lost_in_middle: boolean;
  enable_contextual_compression: boolean;
  enable_query_rewrite: boolean;
  enable_multi_query: boolean;
  enable_hyde: boolean;
  enable_crag: boolean;
  enable_self_rag: boolean;
  enable_web_search: boolean;
  enable_semantic_cache: boolean;
  max_agent_iterations: number;
  doc_ids: string[] | null;
}

export const DEFAULT_RETRIEVAL_CONFIG: RetrievalConfig = {
  retrieval_mode: 'hybrid',
  dense_weight: 0.6,
  sparse_weight: 0.4,
  rrf_k: 60,
  retrieval_top_k: 15,
  rerank_top_k: 5,
  reranker_backend: 'flashrank',
  enable_mmr: true,
  mmr_lambda: 0.7,
  enable_parent_expansion: true,
  enable_lost_in_middle: true,
  enable_contextual_compression: false,
  enable_query_rewrite: true,
  enable_multi_query: false,
  enable_hyde: false,
  enable_crag: true,
  enable_self_rag: true,
  enable_web_search: false,
  enable_semantic_cache: true,
  max_agent_iterations: 3,
  doc_ids: null,
};

export interface Citation {
  index: number;
  chunk_id: string;
  parent_id: string;
  doc_id: string;
  document_name: string;
  page_number: number;
  section_title: string;
  snippet: string;
  dense_score: number | null;
  sparse_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
  final_score: number;
  retrieval_methods: string[];
  cited_in_answer: boolean;
  source_type?: 'document' | 'web';
  source_url?: string | null;
}

export interface AgentStep {
  step_number: number;
  stage: string;
  title: string;
  detail: string;
  duration_ms: number;
  metadata: Record<string, unknown>;
}

export interface VerificationResult {
  is_grounded: boolean;
  faithfulness_score: number;
  usefulness_score: number;
  unsupported_claims: string[];
  reasoning: string;
  regenerated: boolean;
}

export interface ChatResponse {
  answer: string;
  session_id: string;
  route: RouteType;
  rewritten_query: string | null;
  sub_queries: string[];
  citations: Citation[];
  trace: AgentStep[];
  verification: VerificationResult | null;
  cache_hit: boolean;
  prompt_cache_hit?: boolean;
  cached_tokens?: number;
  total_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
}

export interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  isStreaming?: boolean;
  response?: ChatResponse;
  liveSteps?: AgentStep[];
}

export interface SectionSummary {
  section_title: string;
  page_range: string;
  summary: string;
  key_points: string[];
}

export interface SummarizeResponse {
  doc_id: string;
  document_name: string;
  mode: SummarizationMode;
  executive_summary: string;
  key_takeaways: string[];
  section_summaries: SectionSummary[];
  markdown_report: string;
  chunks_processed: number;
  total_tokens_processed: number;
  duration_ms: number;
}

export interface EvalSampleResult {
  question: string;
  generated_answer: string;
  recall_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  answer_relevance: number;
  context_precision: number;
  citation_accuracy: number;
  latency_ms: number;
}

export interface EvalReport {
  sample_count: number;
  avg_recall_at_k: number;
  avg_mrr: number;
  avg_ndcg_at_k: number;
  avg_faithfulness: number;
  avg_answer_relevance: number;
  avg_context_precision: number;
  avg_citation_accuracy: number;
  avg_latency_ms: number;
  results: EvalSampleResult[];
}

export interface TelemetrySummary {
  total_queries: number;
  avg_latency_ms: number;
  cache_hit_rate: number;
  avg_faithfulness: number;
  total_tokens: number;
  total_cached_tokens?: number;
  semantic_cache: {
    corpus_version: number;
    active_entries: number;
    total_hits: number;
    backend?: string;
    embedding_cache_hits?: number;
    embedding_cache_misses?: number;
    embedding_cache_hit_rate?: number;
    prompt_cache_handles_reused?: number;
    web_search_cache_hits?: number;
  };
  recent_traces: Array<{
    id: number;
    session_id: string;
    query: string;
    route: string;
    cache_hit: number | boolean;
    total_latency_ms: number;
    prompt_tokens: number;
    completion_tokens: number;
    cached_tokens?: number;
    faithfulness_score: number | null;
    citation_count: number;
    created_at: string;
  }>;
}

export interface SystemInfo {
  app_name: string;
  environment: string;
  llm_provider: string;
  llm_model: string;
  fast_llm_provider?: string;
  fast_llm_model?: string;
  embedding_provider: string;
  embedding_dim: number;
  database_backend?: string;
  cache_backend?: string;
  web_search_backend?: string;
  prompt_caching_enabled?: boolean;
  vector_store_mode: string;
  documents_count: number;
  vector_points_count: number;
  bm25_chunks_count: number;
  default_reranker: RerankerBackend;
  semantic_cache: {
    corpus_version: number;
    active_entries: number;
    total_hits: number;
    backend?: string;
    embedding_cache_hits?: number;
    embedding_cache_hit_rate?: number;
  };
}
