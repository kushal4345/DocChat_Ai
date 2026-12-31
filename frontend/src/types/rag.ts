/**
 * ============================================================================
 * STRICT TYPESCRIPT CONTRACTS FOR DOCCHAT AI WORKSPACE & AUTHENTICATION
 * ============================================================================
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

export type AnswerStyle = 'balanced' | 'thorough' | 'concise';

export interface UserPreferences {
  answerStyle: AnswerStyle;
  defaultWebSearch: boolean;
  voiceSpeaker: string;
  voiceLanguage: string;
  autoSendVoice: boolean;
}

export const DEFAULT_USER_PREFERENCES: UserPreferences = {
  answerStyle: 'balanced',
  defaultWebSearch: false,
  voiceSpeaker: 'shubh',
  voiceLanguage: 'auto',
  autoSendVoice: true,
};

export interface ImageAttachment {
  filename: string;
  mime_type: string;
  data_base64: string;
}

export interface ChatImagePreview extends ImageAttachment {
  previewUrl: string;
}

export interface STTResponse {
  transcript: string;
  language_code: string;
  language_probability: number | null;
  backend: string;
}

export interface SpeechStatusResponse {
  enabled: boolean;
  backend: string;
  stt_model: string;
  tts_model: string;
  default_speaker: string;
  default_language: string;
  speakers: Array<{ id: string; label: string; gender: string }>;
  languages: Array<{ code: string; label: string }>;
}

export interface UserPublic {
  user_id: string;
  email: string;
  full_name: string;
  auth_provider: 'email' | 'github';
  avatar_url: string | null;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  user: UserPublic;
}

export interface AuthProvidersResponse {
  email: boolean;
  github: boolean;
}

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
  owner_id?: string | null;
  created_at: string;
}

export interface IngestionResult {
  document: DocumentRecord;
  deduplicated: boolean;
  warnings: string[];
  duration_ms: number;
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

/**
 * Translate human-friendly user preferences into an optimal production RAG
 * configuration without exposing internal ML hyperparameters in the UI.
 */
export function buildRetrievalConfig(
  prefs: UserPreferences,
  options: { enableWebSearch: boolean; docIds: string[] },
): RetrievalConfig {
  const base: RetrievalConfig = {
    ...DEFAULT_RETRIEVAL_CONFIG,
    enable_web_search: options.enableWebSearch,
    doc_ids: options.docIds.length > 0 ? options.docIds : null,
  };

  if (prefs.answerStyle === 'thorough') {
    return {
      ...base,
      rerank_top_k: 7,
      enable_multi_query: true,
      enable_crag: true,
      enable_self_rag: true,
    };
  }

  if (prefs.answerStyle === 'concise') {
    return {
      ...base,
      rerank_top_k: 4,
      enable_crag: false,
      enable_self_rag: false,
    };
  }

  return base;
}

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
  images?: ChatImagePreview[];
  isStreaming?: boolean;
  statusLabel?: string;
  response?: ChatResponse;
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
