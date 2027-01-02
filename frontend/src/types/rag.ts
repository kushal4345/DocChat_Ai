/**
 * ============================================================================
 * STRICT TYPESCRIPT CONTRACTS FOR DOCCHAT AI WORKSPACE & AUTHENTICATION
 * ============================================================================
 */

export type ChunkingStrategy = 'parent_child' | 'recursive' | 'semantic' | 'fixed';
export type RetrievalMode = 'hybrid' | 'dense' | 'sparse';
export type RerankerBackend = 'flashrank' | 'llm' | 'lexical' | 'none';
export type SummarizationMode = 'map_reduce' | 'refine' | 'query_focused' | 'study_roadmap';
export type RouteType =
  | 'direct_answer'
  | 'simple_rag'
  | 'multi_hop_rag'
  | 'summarize_doc'
  | 'compare_docs'
  | 'web_search'
  | 'mcp_tools';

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
  enable_mcp_tools: boolean;
  mcp_server_ids: string[] | null;
  github_repo_url: string | null;
  github_ref: string | null;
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
  enable_mcp_tools: true,
  mcp_server_ids: null,
  github_repo_url: null,
  github_ref: null,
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
  options: {
    enableWebSearch: boolean;
    docIds: string[];
    enableMcpTools?: boolean;
    githubRepoUrl?: string | null;
    githubRef?: string | null;
  },
): RetrievalConfig {
  const base: RetrievalConfig = {
    ...DEFAULT_RETRIEVAL_CONFIG,
    enable_web_search: options.enableWebSearch,
    enable_mcp_tools: options.enableMcpTools ?? true,
    github_repo_url: options.githubRepoUrl ?? null,
    github_ref: options.githubRef ?? null,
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
  source_type?: 'document' | 'web' | 'mcp';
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
  mermaid_diagram?: string | null;
  markdown_report: string;
  chunks_processed: number;
  total_tokens_processed: number;
  duration_ms: number;
}

// ============================================================================
// Universal Pluggable MCP Host & GitHub Repository Explorer Contracts
// ============================================================================

export type MCPTransport = 'builtin' | 'streamable_http' | 'sse' | 'stdio';

export interface MCPToolDefinition {
  server_id: string;
  server_name: string;
  name: string;
  description: string;
  input_schema: Record<string, unknown>;
}

export interface MCPServerPublic {
  server_id: string;
  name: string;
  description: string;
  transport: MCPTransport;
  url: string | null;
  command: string | null;
  args: string[];
  header_keys: string[];
  env_keys: string[];
  has_credentials: boolean;
  enabled: boolean;
  is_builtin: boolean;
  tools: MCPToolDefinition[];
  status: 'connected' | 'configured' | 'error' | 'disabled';
  last_error: string | null;
  created_at: string;
  updated_at: string;
}

export interface CreateMCPServerPayload {
  name: string;
  description?: string;
  transport: 'streamable_http' | 'sse' | 'stdio';
  url?: string;
  command?: string;
  args?: string[];
  headers?: Record<string, string>;
  env?: Record<string, string>;
  enabled?: boolean;
  discover_tools?: boolean;
}

export interface UpdateMCPServerPayload {
  name?: string;
  description?: string;
  url?: string;
  command?: string;
  args?: string[];
  headers?: Record<string, string>;
  env?: Record<string, string>;
  enabled?: boolean;
}

export interface MCPToolCallResponse {
  server_id: string;
  server_name: string;
  tool_name: string;
  is_error: boolean;
  content: string;
  duration_ms: number;
  source_url: string | null;
}

export interface GitHubFileEntry {
  path: string;
  directory: string;
  filename: string;
  language: string;
  size_bytes: number;
  line_count: number;
  blob_url: string;
}

export interface GitHubRepoOverviewResponse {
  owner: string;
  repo: string;
  full_name: string;
  ref: string;
  html_url: string;
  description: string;
  total_files: number;
  skipped_files: number;
  total_lines: number;
  languages: Record<string, number>;
  readme_preview: string;
  files: GitHubFileEntry[];
  from_cache: boolean;
}

export interface GitHubFileReadResponse {
  repo_full_name: string;
  ref: string;
  file_path: string;
  language: string;
  total_lines: number;
  start_line: number;
  end_line: number;
  truncated: boolean;
  blob_url: string;
  content: string;
  explanation: string | null;
}

export interface GitHubFileExplanation {
  path: string;
  directory: string;
  language: string;
  line_count: number;
  blob_url: string;
  role: string;
  summary: string;
  key_symbols: string[];
  dependencies: string[];
}

export interface GitHubExplainRepoResponse {
  repo_full_name: string;
  ref: string;
  html_url: string;
  architecture_overview: string;
  files_explained: number;
  total_repo_files: number;
  explanations: GitHubFileExplanation[];
  duration_ms: number;
}

export interface GitHubIndexRepoResponse {
  repo_full_name: string;
  ref: string;
  files_indexed: number;
  document: DocumentRecord;
  deduplicated: boolean;
  warnings: string[];
  duration_ms: number;
}

export interface ActiveGitHubRepoContext {
  url: string;
  fullName: string;
  ref: string;
}

export type IssueSeverity = 'low' | 'medium' | 'high' | 'critical';

export interface DiagnoseFileIssuePayload {
  repo_full_name?: string;
  repo_url?: string;
  ref?: string;
  file_path: string;
  language?: string;
  start_line?: number;
  end_line?: number;
  code_snippet?: string;
  user_note?: string;
}

export interface DiagnoseFileIssueResponse {
  title: string;
  severity: IssueSeverity;
  error_description: string;
  suspected_root_cause: string;
  suggested_fix: string;
}

export interface DispatchFileIssuePayload {
  server_id?: string;
  tool_name?: string;
  title: string;
  error_description: string;
  severity: IssueSeverity;
  repo_full_name?: string;
  repo_url?: string;
  ref?: string;
  file_path?: string;
  language?: string;
  blob_url?: string;
  start_line?: number;
  end_line?: number;
  code_snippet?: string;
  file_explanation?: string;
  override_arguments?: Record<string, unknown>;
  dry_run?: boolean;
}

export interface DispatchFileIssueResponse {
  dispatched: boolean;
  server_id: string;
  server_name: string;
  tool_name: string;
  mapped_arguments: Record<string, unknown>;
  is_error: boolean;
  content: string;
  source_url: string | null;
  duration_ms: number;
}
