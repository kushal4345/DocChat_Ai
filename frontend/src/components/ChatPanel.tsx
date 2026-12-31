/**
 * ============================================================================
 * STREAMING AGENTIC RAG CHAT PANEL WITH CLICKABLE INLINE CITATIONS `[1]`
 * ============================================================================
 * Renders the multi-turn conversation, live AgentTraceView, interactive `[1]`
 * citation pills (clicking opens & focuses that exact source in SourceDrawer),
 * Self-RAG Faithfulness badge, Cache Hit badge, and latency/token telemetry!
 */

import { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Bot,
  CheckCircle2,
  Clock,
  Send,
  Sparkles,
  Trash2,
  User,
  Zap,
} from 'lucide-react';
import type { ChatTurn, Citation } from '../types/rag';
import { AgentTraceView } from './AgentTraceView';

interface ChatPanelProps {
  turns: ChatTurn[];
  isStreaming: boolean;
  hasDocuments: boolean;
  onSend: (query: string) => void;
  onClearChat: () => void;
  onInspectCitation: (citations: Citation[], index: number) => void;
}

const STARTER_PROMPTS = [
  'How does Reciprocal Rank Fusion (RRF) combine BM25 and dense vectors, and why is k=60 used?',
  'Explain Parent-Child (Small-to-Big) chunking and Contextual Retrieval enrichment.',
  'Compare Map-Reduce vs Iterative Refine summarization in terms of latency and citation accuracy.',
  'What is Lost-in-the-Middle reordering and how does Self-RAG prevent hallucinations?',
];

/**
 * Render assistant text turning every `[1]`, `[2]` marker into a clickable
 * glowing citation badge linked straight to the corresponding Citation object!
 */
function CitedMessageText({
  text,
  citations,
  onClickCitation,
}: {
  text: string;
  citations: Citation[];
  onClickCitation: (index: number) => void;
}) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <div className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap break-words">
      {parts.map((part, idx) => {
        const match = /^\[(\d+)\]$/.exec(part);
        if (match) {
          const num = Number(match[1]);
          const cite = citations.find((c) => c.index === num);
          if (cite) {
            return (
              <button
                key={idx}
                type="button"
                onClick={() => onClickCitation(num)}
                title={`${cite.document_name} · ${cite.section_title} (p.${cite.page_number})`}
                className="inline-flex items-center mx-0.5 px-1.5 py-0.2 rounded bg-indigo-500/20 hover:bg-indigo-500/40 border border-indigo-400/40 text-indigo-300 font-mono text-[11px] font-semibold transition-colors cursor-pointer align-baseline"
              >
                [{num}]
              </button>
            );
          }
        }
        return <span key={idx}>{part}</span>;
      })}
    </div>
  );
}

export function ChatPanel({
  turns,
  isStreaming,
  hasDocuments,
  onSend,
  onClearChat,
  onInspectCitation,
}: ChatPanelProps) {
  const [input, setInput] = useState('');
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

  return (
    <div className="flex-1 flex flex-col min-w-0 h-full">
      {/* Message stream */}
      <div className="flex-1 overflow-y-auto px-6 py-5 space-y-6">
        {turns.length === 0 ? (
          <div className="max-w-2xl mx-auto pt-10 space-y-6">
            <div className="text-center space-y-2">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 text-xs font-medium">
                <Sparkles className="w-3.5 h-3.5" />
                Agentic RAG · Hybrid Search · Cross-Encoder Rerank · CRAG · Self-RAG
              </div>
              <h2 className="text-2xl font-bold text-slate-100">
                Chat with Your Documents — With Full Provenance
              </h2>
              <p className="text-sm text-slate-400">
                {hasDocuments
                  ? 'Ask any question below and inspect every retrieval step, score, and clickable citation.'
                  : 'Load the built-in sample documents or upload your own PDF/DOCX/MD files in the sidebar to begin.'}
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  onClick={() => submit(prompt)}
                  className="text-left p-3.5 rounded-xl border border-slate-800 bg-slate-900/60 hover:bg-slate-900 hover:border-indigo-500/50 text-xs text-slate-300 leading-relaxed transition-all cursor-pointer"
                >
                  {prompt}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn) => {
            const isUser = turn.role === 'user';
            const resp = turn.response;
            const steps = resp?.trace ?? turn.liveSteps ?? [];
            const citations = resp?.citations ?? [];

            return (
              <div key={turn.id} className={`flex gap-3 max-w-4xl mx-auto ${isUser ? 'justify-end' : ''}`}>
                {!isUser && (
                  <div className="w-8 h-8 rounded-xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center shrink-0 mt-1">
                    <Bot className="w-4 h-4 text-indigo-400" />
                  </div>
                )}

                <div className={`min-w-0 ${isUser ? 'max-w-xl' : 'flex-1'}`}>
                  {isUser ? (
                    <div className="rounded-2xl rounded-tr-sm bg-indigo-600 text-white px-4 py-3 text-sm leading-relaxed">
                      {turn.content}
                    </div>
                  ) : (
                    <div className="rounded-2xl rounded-tl-sm border border-slate-800 bg-slate-900/60 p-4">
                      {/* Live or completed Agentic Pipeline Trace */}
                      <AgentTraceView steps={steps} isStreaming={turn.isStreaming} />

                      {/* Answer Body with Interactive [1] Citations */}
                      {turn.content ? (
                        <CitedMessageText
                          text={turn.content}
                          citations={citations}
                          onClickCitation={(idx) => onInspectCitation(citations, idx)}
                        />
                      ) : (
                        <div className="text-xs text-slate-400 animate-pulse">
                          Executing Agentic RAG pipeline...
                        </div>
                      )}

                      {/* Footer Metadata Badges & Source Pills */}
                      {resp && (
                        <div className="mt-4 pt-3 border-t border-slate-800/80 space-y-2.5">
                          {citations.length > 0 && (
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="text-[11px] text-slate-500 mr-1 inline-flex items-center gap-1">
                                <BookOpen className="w-3 h-3" /> Sources:
                              </span>
                              {citations.map((c) => (
                                <button
                                  key={`${c.chunk_id}-${c.index}`}
                                  type="button"
                                  onClick={() => onInspectCitation(citations, c.index)}
                                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md bg-slate-950 hover:bg-indigo-500/15 border border-slate-800 hover:border-indigo-500/40 text-[11px] text-slate-300 transition-colors cursor-pointer"
                                >
                                  <span className="font-mono font-bold text-indigo-400">[{c.index}]</span>
                                  <span className="max-w-[160px] truncate">{c.document_name}</span>
                                  <span className="text-slate-500">p.{c.page_number}</span>
                                </button>
                              ))}
                            </div>
                          )}

                          <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400">
                            <span className="px-2 py-0.5 rounded bg-slate-800 font-mono text-sky-300">
                              route: {resp.route}
                            </span>
                            {resp.cache_hit && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30">
                                <Zap className="w-3 h-3" />
                                Redis Semantic Cache Hit
                              </span>
                            )}
                            {(resp.cached_tokens ?? 0) > 0 && (
                              <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-violet-500/15 text-violet-300 border border-violet-500/30 font-mono">
                                <Sparkles className="w-3 h-3" />
                                Prompt Cache: {(resp.cached_tokens ?? 0).toLocaleString()} tok saved
                              </span>
                            )}
                            {resp.verification && (
                              <span
                                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded border ${
                                  resp.verification.is_grounded
                                    ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                                    : 'bg-rose-500/10 text-rose-300 border-rose-500/30'
                                }`}
                              >
                                <CheckCircle2 className="w-3 h-3" />
                                Faithfulness {(resp.verification.faithfulness_score * 100).toFixed(0)}%
                                {resp.verification.regenerated ? ' (Self-Corrected)' : ''}
                              </span>
                            )}
                            <span className="inline-flex items-center gap-1 font-mono text-slate-500 ml-auto">
                              <Clock className="w-3 h-3" />
                              {resp.total_latency_ms.toFixed(0)} ms ·{' '}
                              {(resp.prompt_tokens + resp.completion_tokens).toLocaleString()} tok
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {isUser && (
                  <div className="w-8 h-8 rounded-xl bg-slate-800 border border-slate-700 flex items-center justify-center shrink-0 mt-1">
                    <User className="w-4 h-4 text-slate-300" />
                  </div>
                )}
              </div>
            );
          })
        )}
        <div ref={bottomRef} />
      </div>

      {/* Bottom Composer */}
      <div className="border-t border-slate-800 bg-slate-900/70 px-6 py-3.5">
        <div className="max-w-4xl mx-auto flex items-center gap-2">
          {turns.length > 0 && (
            <button
              type="button"
              onClick={onClearChat}
              disabled={isStreaming}
              title="Clear conversation memory"
              className="p-2.5 rounded-xl border border-slate-800 bg-slate-950 text-slate-400 hover:text-rose-400 hover:border-rose-500/40 disabled:opacity-40 transition-colors cursor-pointer"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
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
            placeholder="Ask a question across your documents (supports multi-hop, comparison, and citations)..."
            className="flex-1 rounded-xl bg-slate-950 border border-slate-800 px-4 py-2.5 text-sm text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
          />
          <button
            type="button"
            onClick={() => submit()}
            disabled={!input.trim() || isStreaming}
            className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-sm font-semibold text-white inline-flex items-center gap-1.5 transition-colors cursor-pointer"
          >
            <Send className="w-4 h-4" />
            Send
          </button>
        </div>
      </div>
    </div>
  );
}
