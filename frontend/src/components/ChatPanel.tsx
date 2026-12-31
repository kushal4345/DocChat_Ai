/**
 * ============================================================================
 * EDITORIAL RESEARCH STUDIO CHAT DESK (Typeset Citations + Live Trace + Deck)
 * ============================================================================
 * Features:
 * - Editorial hero landing state with interactive live RAG pipeline ribbon
 *   and numbered archival prompt specimen cards
 * - Lightweight Markdown + interactive Vermilion `[1]` citation pill renderer
 * - Physical provenance & cache stamps (Self-RAG, Redis Semantic Cache, KV Cache)
 * - Floating architectural composer deck with scope indicator & RAG Lab trigger
 */

import { useEffect, useRef, useState, type ReactNode } from 'react';
import {
  ArrowRight,
  ArrowUp,
  BookOpen,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  CornerDownLeft,
  Globe,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Zap,
} from 'lucide-react';
import type { ChatTurn, Citation, DocumentRecord, RetrievalConfig } from '../types/rag';
import { AgentTraceView } from './AgentTraceView';

interface ChatPanelProps {
  turns: ChatTurn[];
  isStreaming: boolean;
  documents: DocumentRecord[];
  selectedDocIds: string[];
  config: RetrievalConfig;
  webSearchBackend?: string;
  onSend: (query: string) => void;
  onClearChat: () => void;
  onInspectCitation: (citations: Citation[], index: number) => void;
  onOpenRagLab: () => void;
  onToggleWebSearch: () => void;
}

const PROMPT_SPECIMENS = [
  {
    num: '01',
    kicker: 'HYBRID FUSION',
    prompt: 'How does Reciprocal Rank Fusion (RRF) combine BM25 and dense vectors, and why is k=60 used?',
  },
  {
    num: '02',
    kicker: 'SMALL-TO-BIG CHUNKING',
    prompt: 'Explain Parent-Child chunking and how Contextual Retrieval enrichment boosts recall.',
  },
  {
    num: '03',
    kicker: 'LONG-DOC PRESS',
    prompt: 'Compare Map-Reduce vs Iterative Refine summarization in terms of latency and citation accuracy.',
  },
  {
    num: '04',
    kicker: 'HALLUCINATION DEFENSE',
    prompt: 'What is Lost-in-the-Middle reordering and how does Self-RAG verify groundedness?',
  },
];

/**
 * Render inline markdown (`**bold**`, `` `code` ``) and interactive `[N]`
 * archival citation markers cleanly with zero external markdown bloat.
 */
function renderInlineSegments(
  line: string,
  citations: Citation[],
  onClickCitation: (index: number) => void,
): ReactNode[] {
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    const citeMatch = /^\[(\d+)\]$/.exec(part);
    if (citeMatch) {
      const num = Number(citeMatch[1]);
      const cite = citations.find((c) => c.index === num);
      if (cite) {
        const isWeb = cite.source_type === 'web';
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onClickCitation(num)}
            title={
              isWeb
                ? `LIVE WEB · ${cite.document_name} · ${cite.section_title}`
                : `${cite.document_name} · ${cite.section_title} (p.${cite.page_number})`
            }
            className="inline-flex items-center justify-center mx-0.5 px-1.5 py-[1px] rounded font-mono-tech text-[10.5px] font-bold align-baseline transition-transform hover:-translate-y-[1px] cursor-pointer"
            style={
              isWeb
                ? {
                    backgroundColor: 'var(--marine-soft)',
                    color: 'var(--marine)',
                    border: '1px solid var(--marine-border)',
                  }
                : {
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--border-accent)',
                  }
            }
          >
            {num}
          </button>
        );
      }
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={idx}
          className="font-mono-tech text-[12px] px-1.5 py-0.5 rounded"
          style={{
            backgroundColor: 'var(--bg-code)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--ink-primary)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    return <span key={idx}>{part}</span>;
  });
}

function TypesetAnswer({
  text,
  citations,
  onClickCitation,
}: {
  text: string;
  citations: Citation[];
  onClickCitation: (index: number) => void;
}) {
  const lines = text.split('\n');
  return (
    <div className="space-y-2 text-[14.5px] leading-[1.72]" style={{ color: 'var(--ink-primary)' }}>
      {lines.map((line, idx) => {
        const trimmed = line.trim();
        if (!trimmed) return <div key={idx} className="h-1" />;

        if (trimmed.startsWith('### ')) {
          return (
            <h4 key={idx} className="font-serif-display text-xl pt-2" style={{ color: 'var(--ink-primary)' }}>
              {renderInlineSegments(trimmed.slice(4), citations, onClickCitation)}
            </h4>
          );
        }
        if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
          const content = trimmed.replace(/^#{1,2}\s+/, '');
          return (
            <h3 key={idx} className="font-serif-display text-2xl pt-2" style={{ color: 'var(--ink-primary)' }}>
              {renderInlineSegments(content, citations, onClickCitation)}
            </h3>
          );
        }

        if (/^[-*•]\s+/.test(trimmed)) {
          return (
            <div key={idx} className="flex items-start gap-2.5 pl-1">
              <span
                className="mt-[9px] w-1.5 h-1.5 rounded-full shrink-0"
                style={{ backgroundColor: 'var(--accent)' }}
              />
              <p className="flex-1">
                {renderInlineSegments(trimmed.replace(/^[-*•]\s+/, ''), citations, onClickCitation)}
              </p>
            </div>
          );
        }

        return <p key={idx}>{renderInlineSegments(line, citations, onClickCitation)}</p>;
      })}
    </div>
  );
}

export function ChatPanel({
  turns,
  isStreaming,
  documents,
  selectedDocIds,
  config,
  webSearchBackend,
  onSend,
  onClearChat,
  onInspectCitation,
  onOpenRagLab,
  onToggleWebSearch,
}: ChatPanelProps) {
  const [input, setInput] = useState('');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns]);

  const submit = (text?: string) => {
    const q = (text ?? input).trim();
    if (!q || isStreaming) return;
    setInput('');
    onSend(q);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1500);
    } catch {
      // Clipboard API unavailable
    }
  };

  const pipelineNodes = [
    { label: 'Redis L1', active: config.enable_semantic_cache, tone: 'var(--ochre)' },
    { label: `${config.retrieval_mode.toUpperCase()} RRF`, active: true, tone: 'var(--marine)' },
    { label: config.reranker_backend.toUpperCase(), active: config.reranker_backend !== 'none', tone: 'var(--accent)' },
    { label: 'CRAG', active: config.enable_crag, tone: 'var(--ochre)' },
    { label: 'Web CRAG', active: config.enable_web_search, tone: 'var(--marine)' },
    { label: 'KV Prefix', active: true, tone: 'var(--marine)' },
    { label: 'Self-RAG', active: config.enable_self_rag, tone: 'var(--pine)' },
  ];

  const baseScope =
    selectedDocIds.length > 0
      ? `Scoped to ${selectedDocIds.length} doc${selectedDocIds.length > 1 ? 's' : ''}`
      : documents.length > 0
        ? `Searching all ${documents.length} archived doc${documents.length > 1 ? 's' : ''}`
        : 'No documents indexed yet';
  const scopeLabel = config.enable_web_search
    ? `${baseScope} · + Live Web`
    : baseScope;

  return (
    <div className="flex-1 flex flex-col min-w-0 h-full">
      {/* Main Scrollable Reading Canvas */}
      <div className="flex-1 overflow-y-auto px-6 md:px-10 py-8">
        {turns.length === 0 ? (
          <div className="max-w-3xl mx-auto pt-4 md:pt-8 space-y-8 animate-rise">
            {/* Editorial Masthead Hero */}
            <div className="space-y-4">
              <div className="inline-flex items-center gap-2 font-mono-tech text-[10.5px] uppercase tracking-[0.16em]" style={{ color: 'var(--accent)' }}>
                <span className="w-5 h-px" style={{ backgroundColor: 'var(--accent)' }} />
                Neon Postgres · Upstash Redis · Prompt Caching
              </div>

              <h2 className="font-serif-display text-4xl md:text-[52px] leading-[1.05] tracking-tight">
                Interrogate your archive{' '}
                <span className="italic" style={{ color: 'var(--accent)' }}>
                  with verifiable provenance.
                </span>
              </h2>

              <p className="text-sm md:text-[15px] leading-relaxed max-w-2xl" style={{ color: 'var(--ink-secondary)' }}>
                {documents.length > 0
                  ? 'Every claim is grounded in parent-expanded passages, cross-encoder reranked, checked by Self-RAG, and clickable down to its exact dense, BM25, and RRF score.'
                  : 'Upload PDF, DOCX, or Markdown documents in the left folio drawer — or click Samples to load our built-in technical monographs.'}
              </p>
            </div>

            {/* Interactive Live Architecture Ribbon */}
            <button
              type="button"
              onClick={onOpenRagLab}
              className="w-full paper-card rounded-2xl p-4 text-left transition-all cursor-pointer group"
              title="Click to tune RAG Lab pipeline switches"
            >
              <div className="flex items-center justify-between mb-3">
                <span
                  className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.15em]"
                  style={{ color: 'var(--ink-muted)' }}
                >
                  Active Execution Graph
                </span>
                <span
                  className="inline-flex items-center gap-1 font-mono-tech text-[10.5px] font-semibold"
                  style={{ color: 'var(--accent)' }}
                >
                  <SlidersHorizontal className="w-3 h-3" />
                  Tune in RAG Lab
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {pipelineNodes.map((node, i) => (
                  <div key={node.label} className="inline-flex items-center gap-2">
                    <span
                      className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg font-mono-tech text-[11px] font-semibold"
                      style={{
                        backgroundColor: node.active ? 'var(--bg-surface-2)' : 'transparent',
                        border: `1px solid ${node.active ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
                        color: node.active ? 'var(--ink-primary)' : 'var(--ink-faint)',
                        opacity: node.active ? 1 : 0.65,
                      }}
                    >
                      <span
                        className="w-1.5 h-1.5 rounded-full"
                        style={{
                          backgroundColor: node.active ? node.tone : 'var(--ink-faint)',
                        }}
                      />
                      {node.label}
                    </span>
                    {i < pipelineNodes.length - 1 && (
                      <ArrowRight className="w-3 h-3" style={{ color: 'var(--ink-faint)' }} />
                    )}
                  </div>
                ))}
              </div>
            </button>

            {/* 2x2 Editorial Prompt Specimens */}
            <div className="space-y-3">
              <div
                className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.16em]"
                style={{ color: 'var(--ink-muted)' }}
              >
                Curated Research Prompts
              </div>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
                {PROMPT_SPECIMENS.map((item) => (
                  <button
                    key={item.num}
                    type="button"
                    onClick={() => submit(item.prompt)}
                    className="paper-card rounded-2xl p-4 text-left transition-all hover:-translate-y-0.5 cursor-pointer group"
                    onMouseEnter={(e) => {
                      e.currentTarget.style.borderColor = 'var(--accent)';
                    }}
                    onMouseLeave={(e) => {
                      e.currentTarget.style.borderColor = 'var(--border-subtle)';
                    }}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <span
                        className="font-mono-tech text-[10px] font-bold tracking-[0.14em]"
                        style={{ color: 'var(--accent)' }}
                      >
                        {item.num} · {item.kicker}
                      </span>
                      <ArrowRight
                        className="w-3.5 h-3.5 transition-transform group-hover:translate-x-1"
                        style={{ color: 'var(--ink-muted)' }}
                      />
                    </div>
                    <p className="text-[13px] leading-relaxed font-medium" style={{ color: 'var(--ink-primary)' }}>
                      {item.prompt}
                    </p>
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="max-w-3xl mx-auto space-y-6 pb-4">
            {turns.map((turn) => {
              const isUser = turn.role === 'user';
              const resp = turn.response;
              const steps = resp?.trace ?? turn.liveSteps ?? [];
              const citations = resp?.citations ?? [];

              if (isUser) {
                return (
                  <div key={turn.id} className="flex justify-end animate-rise">
                    <div
                      className="max-w-xl rounded-2xl rounded-br-sm px-5 py-3.5 text-[14px] font-medium leading-relaxed"
                      style={{
                        backgroundColor: 'var(--ink-primary)',
                        color: 'var(--bg-surface)',
                        boxShadow: 'var(--shadow-card)',
                      }}
                    >
                      {turn.content}
                    </div>
                  </div>
                );
              }

              return (
                <article
                  key={turn.id}
                  className="paper-card rounded-2xl p-6 animate-rise"
                >
                  {/* Editorial Card Header */}
                  <div
                    className="flex items-center justify-between pb-3 mb-4"
                    style={{ borderBottom: '1px solid var(--border-subtle)' }}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="w-2 h-2 rounded-full"
                        style={{
                          backgroundColor: turn.isStreaming ? 'var(--accent)' : 'var(--pine)',
                        }}
                      />
                      <span
                        className="font-mono-tech text-[10.5px] font-semibold uppercase tracking-[0.14em]"
                        style={{ color: 'var(--ink-muted)' }}
                      >
                        {turn.isStreaming ? 'Synthesizing Response' : 'Verified Research Brief'}
                      </span>
                      {resp && (
                        <span
                          className="font-mono-tech text-[10px] px-2 py-0.5 rounded"
                          style={{
                            backgroundColor: 'var(--marine-soft)',
                            color: 'var(--marine)',
                          }}
                        >
                          {resp.route}
                        </span>
                      )}
                    </div>

                    {turn.content && !turn.isStreaming && (
                      <button
                        type="button"
                        onClick={() => handleCopy(turn.id, turn.content)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded-lg font-mono-tech text-[10.5px] transition-colors cursor-pointer"
                        style={{ color: 'var(--ink-muted)' }}
                        onMouseEnter={(e) => {
                          e.currentTarget.style.backgroundColor = 'var(--bg-surface-hover)';
                        }}
                        onMouseLeave={(e) => {
                          e.currentTarget.style.backgroundColor = 'transparent';
                        }}
                      >
                        {copiedId === turn.id ? (
                          <>
                            <Check className="w-3 h-3" style={{ color: 'var(--pine)' }} />
                            <span style={{ color: 'var(--pine)' }}>Copied</span>
                          </>
                        ) : (
                          <>
                            <Copy className="w-3 h-3" />
                            <span>Copy</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>

                  {/* Live or Completed Pipeline Trace */}
                  <AgentTraceView steps={steps} isStreaming={turn.isStreaming} />

                  {/* Typeset Answer Body */}
                  {turn.content ? (
                    <TypesetAnswer
                      text={turn.content}
                      citations={citations}
                      onClickCitation={(idx) => onInspectCitation(citations, idx)}
                    />
                  ) : (
                    <div
                      className="flex items-center gap-2 py-2 font-mono-tech text-xs"
                      style={{ color: 'var(--ink-muted)' }}
                    >
                      <span
                        className="w-2 h-2 rounded-full live-dot"
                        style={{ backgroundColor: 'var(--accent)' }}
                      />
                      Querying Neon Postgres, Qdrant &amp; BM25...
                    </div>
                  )}

                  {/* Provenance Sources & Telemetry Stamps */}
                  {resp && (
                    <div
                      className="mt-5 pt-4 space-y-3"
                      style={{ borderTop: '1px solid var(--border-subtle)' }}
                    >
                      {citations.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className="font-mono-tech text-[10px] uppercase tracking-[0.12em] mr-1 inline-flex items-center gap-1"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            <BookOpen className="w-3 h-3" />
                            Citations
                          </span>
                          {citations.map((c) => {
                            const isWeb = c.source_type === 'web';
                            return (
                              <button
                                key={`${c.chunk_id}-${c.index}`}
                                type="button"
                                onClick={() => onInspectCitation(citations, c.index)}
                                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-[11px] transition-all cursor-pointer"
                                style={{
                                  backgroundColor: isWeb ? 'var(--marine-soft)' : 'var(--bg-surface-2)',
                                  border: `1px solid ${isWeb ? 'var(--marine-border)' : 'var(--border-subtle)'}`,
                                  color: 'var(--ink-primary)',
                                }}
                                onMouseEnter={(e) => {
                                  e.currentTarget.style.borderColor = isWeb ? 'var(--marine)' : 'var(--accent)';
                                }}
                                onMouseLeave={(e) => {
                                  e.currentTarget.style.borderColor = isWeb ? 'var(--marine-border)' : 'var(--border-subtle)';
                                }}
                              >
                                <span
                                  className="font-mono-tech font-bold text-[10.5px]"
                                  style={{ color: isWeb ? 'var(--marine)' : 'var(--accent)' }}
                                >
                                  [{c.index}]
                                </span>
                                {isWeb && (
                                  <Globe className="w-3 h-3 shrink-0" style={{ color: 'var(--marine)' }} />
                                )}
                                <span className="max-w-[150px] truncate font-medium">
                                  {c.document_name}
                                </span>
                                <span
                                  className="font-mono-tech text-[10px]"
                                  style={{ color: isWeb ? 'var(--marine)' : 'var(--ink-muted)' }}
                                >
                                  {isWeb ? 'WEB' : `p.${c.page_number}`}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center gap-2 text-[11px]">
                        {resp.cache_hit && (
                          <span
                            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full font-mono-tech text-[10.5px] font-semibold"
                            style={{
                              backgroundColor: 'var(--ochre-soft)',
                              color: 'var(--ochre)',
                              border: '1px solid var(--ochre-border)',
                            }}
                          >
                            <Zap className="w-3 h-3" />
                            Redis L1 Semantic Hit
                          </span>
                        )}

                        {(resp.cached_tokens ?? 0) > 0 && (
                          <span
                            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full font-mono-tech text-[10.5px] font-semibold"
                            style={{
                              backgroundColor: 'var(--marine-soft)',
                              color: 'var(--marine)',
                              border: '1px solid var(--marine-border)',
                            }}
                          >
                            <Sparkles className="w-3 h-3" />
                            KV Cache: {(resp.cached_tokens ?? 0).toLocaleString()} tok saved
                          </span>
                        )}

                        {resp.verification && (
                          <span
                            className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full font-mono-tech text-[10.5px] font-semibold"
                            style={
                              resp.verification.is_grounded
                                ? {
                                    backgroundColor: 'var(--pine-soft)',
                                    color: 'var(--pine)',
                                    border: '1px solid var(--pine-border)',
                                  }
                                : {
                                    backgroundColor: 'var(--crimson-soft)',
                                    color: 'var(--crimson)',
                                    border: '1px solid rgba(180, 35, 44, 0.3)',
                                  }
                            }
                          >
                            <CheckCircle2 className="w-3 h-3" />
                            Faithfulness {(resp.verification.faithfulness_score * 100).toFixed(0)}%
                            {resp.verification.regenerated ? ' · Self-Corrected' : ''}
                          </span>
                        )}

                        <span
                          className="inline-flex items-center gap-1 font-mono-tech text-[10.5px] ml-auto"
                          style={{ color: 'var(--ink-muted)' }}
                        >
                          <Clock className="w-3 h-3" />
                          {resp.total_latency_ms.toFixed(0)} ms ·{' '}
                          {(resp.prompt_tokens + resp.completion_tokens).toLocaleString()} tok
                        </span>
                      </div>
                    </div>
                  )}
                </article>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      {/* Floating Architectural Composer Deck */}
      <div className="px-6 md:px-10 pb-5 pt-2 shrink-0">
        <div className="max-w-3xl mx-auto paper-elevated rounded-2xl p-2.5 space-y-2">
          {/* Micro Telemetry Bar inside Composer */}
          <div className="flex items-center justify-between px-2 pt-0.5 text-[10.5px] font-mono-tech">
            <span style={{ color: 'var(--ink-muted)' }}>{scopeLabel}</span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onToggleWebSearch}
                title={
                  config.enable_web_search
                    ? `Live Web Search ON (${webSearchBackend || 'duckduckgo'}) — enables CRAG web fallback & direct web queries`
                    : 'Web Search OFF (privacy-first local docs only) — click to enable live web search & CRAG fallback'
                }
                className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md transition-all cursor-pointer"
                style={
                  config.enable_web_search
                    ? {
                        backgroundColor: 'var(--marine-soft)',
                        color: 'var(--marine)',
                        border: '1px solid var(--marine-border)',
                      }
                    : {
                        backgroundColor: 'var(--bg-tray)',
                        color: 'var(--ink-muted)',
                        border: '1px solid transparent',
                      }
                }
              >
                <Globe className="w-2.5 h-2.5" />
                <span>{config.enable_web_search ? 'Web ON' : 'Web Off'}</span>
              </button>
              <button
                type="button"
                onClick={onOpenRagLab}
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md transition-colors cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-tray)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <SlidersHorizontal className="w-2.5 h-2.5" style={{ color: 'var(--accent)' }} />
                {config.retrieval_mode} · {config.reranker_backend}
              </button>
              {turns.length > 0 && (
                <button
                  type="button"
                  onClick={onClearChat}
                  disabled={isStreaming}
                  title="Clear session memory"
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md transition-colors disabled:opacity-40 cursor-pointer"
                  style={{ color: 'var(--crimson)' }}
                >
                  <Trash2 className="w-3 h-3" />
                  Clear
                </button>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              placeholder="Ask anything across your archive — supports comparisons, multi-hop queries & summaries..."
              className="flex-1 bg-transparent px-3 py-2 text-sm focus:outline-none"
              style={{ color: 'var(--ink-primary)' }}
            />
            <button
              type="button"
              onClick={() => submit()}
              disabled={!input.trim() || isStreaming}
              className="px-4 py-2.5 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-all disabled:opacity-35 cursor-pointer shrink-0"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-ink)',
              }}
            >
              <span>Ask</span>
              {isStreaming ? (
                <ArrowUp className="w-3.5 h-3.5 animate-bounce" />
              ) : (
                <CornerDownLeft className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
