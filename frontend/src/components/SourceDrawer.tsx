/**
 * ============================================================================
 * SOURCE ATTRIBUTION DOSSIER DRAWER (Precision Score Instrument)
 * ============================================================================
 * Inspects every cited passage with:
 * - Automatic scroll-into-view when clicking `[N]` citations in ChatPanel
 * - Hybrid Consensus & Cited-in-Answer verification seals
 * - Verbatim archival quote block
 * - Dense Cosine / BM25 Lexical / RRF Fusion / Cross-Encoder Rerank score bars
 */

import { useEffect, useRef } from 'react';
import { BookOpen, CheckCircle2, ExternalLink, FileText, Globe, X } from 'lucide-react';
import type { Citation } from '../types/rag';

interface SourceDrawerProps {
  citations: Citation[];
  activeCitationIndex: number | null;
  onSelectIndex: (idx: number) => void;
  onClose: () => void;
}

function ScoreMeter({
  label,
  value,
  max = 1,
  color,
}: {
  label: string;
  value: number | null;
  max?: number;
  color: string;
}) {
  if (value === null || value === undefined) return null;
  const pct = Math.max(4, Math.min(100, Math.round((value / max) * 100)));
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[10.5px]">
        <span style={{ color: 'var(--ink-secondary)' }}>{label}</span>
        <span className="font-mono-tech font-semibold" style={{ color: 'var(--ink-primary)' }}>
          {value.toFixed(4)}
        </span>
      </div>
      <div
        className="h-1.5 rounded-full overflow-hidden"
        style={{ backgroundColor: 'var(--bg-tray)' }}
      >
        <div
          className="h-full rounded-full transition-all duration-300"
          style={{ width: `${pct}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
}

export function SourceDrawer({
  citations,
  activeCitationIndex,
  onSelectIndex,
  onClose,
}: SourceDrawerProps) {
  const cardRefs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    if (activeCitationIndex !== null && cardRefs.current[activeCitationIndex]) {
      cardRefs.current[activeCitationIndex]?.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
      });
    }
  }, [activeCitationIndex]);

  if (citations.length === 0) return null;

  return (
    <aside
      className="w-[400px] flex flex-col h-full shrink-0"
      style={{
        backgroundColor: 'var(--bg-tray)',
        borderLeft: '1px solid var(--border-subtle)',
      }}
    >
      {/* Dossier Header */}
      <div
        className="px-5 py-4 flex items-center justify-between"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2.5">
          <BookOpen className="w-4 h-4" style={{ color: 'var(--accent)' }} />
          <div>
            <h2 className="font-serif-display text-xl leading-none">Source Dossier</h2>
            <p className="font-mono-tech text-[10px] mt-1 uppercase tracking-[0.12em]" style={{ color: 'var(--ink-muted)' }}>
              {citations.length} Grounded Passage{citations.length > 1 ? 's' : ''}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1.5 rounded-lg transition-colors cursor-pointer"
          style={{
            backgroundColor: 'var(--bg-tray)',
            color: 'var(--ink-secondary)',
          }}
          aria-label="Close source dossier"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Passage Dossier Cards */}
      <div className="flex-1 overflow-y-auto p-3.5 space-y-3.5">
        {citations.map((cite) => {
          const isSelected = activeCitationIndex === cite.index;
          const isWeb = cite.source_type === 'web';
          const isHybrid =
            cite.retrieval_methods.includes('dense') && cite.retrieval_methods.includes('bm25');

          return (
            <div
              key={`${cite.chunk_id}-${cite.index}`}
              ref={(el) => {
                cardRefs.current[cite.index] = el;
              }}
              onClick={() => onSelectIndex(cite.index)}
              className="paper-card rounded-2xl p-4 cursor-pointer transition-all"
              style={{
                borderColor: isSelected
                  ? isWeb
                    ? 'var(--marine)'
                    : 'var(--accent)'
                  : 'var(--border-subtle)',
                boxShadow: isSelected ? 'var(--shadow-elevated)' : 'var(--shadow-card)',
              }}
            >
              {/* Stamp & Document/Web Anchor */}
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-start gap-2.5 min-w-0">
                  <span
                    className="w-7 h-7 rounded-lg font-mono-tech text-xs font-bold flex items-center justify-center shrink-0"
                    style={
                      isSelected
                        ? {
                            backgroundColor: isWeb ? 'var(--marine)' : 'var(--accent)',
                            color: 'var(--accent-ink)',
                          }
                        : isWeb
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
                    {String(cite.index).padStart(2, '0')}
                  </span>

                  <div className="min-w-0">
                    {isWeb && cite.source_url ? (
                      <>
                        <a
                          href={cite.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          className="flex items-center gap-1.5 text-xs font-semibold hover:underline"
                          style={{ color: 'var(--marine)' }}
                        >
                          <Globe className="w-3.5 h-3.5 shrink-0" />
                          <span className="truncate">{cite.section_title || cite.document_name}</span>
                          <ExternalLink className="w-3 h-3 shrink-0 opacity-75" />
                        </a>
                        <p
                          className="font-mono-tech text-[10.5px] truncate mt-0.5"
                          style={{ color: 'var(--ink-muted)' }}
                          title={cite.source_url}
                        >
                          {cite.document_name} · {cite.source_url.replace(/^https?:\/\/(www\.)?/, '')}
                        </p>
                      </>
                    ) : (
                      <>
                        <div
                          className="flex items-center gap-1.5 text-xs font-semibold truncate"
                          style={{ color: 'var(--ink-primary)' }}
                        >
                          <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                          <span className="truncate">{cite.document_name}</span>
                        </div>
                        <p
                          className="font-mono-tech text-[10.5px] truncate mt-0.5"
                          style={{ color: 'var(--ink-muted)' }}
                        >
                          {cite.section_title} · p.{cite.page_number}
                        </p>
                      </>
                    )}
                  </div>
                </div>

                {cite.cited_in_answer && (
                  <span
                    title="Cited directly in the generated answer"
                    className="inline-flex items-center gap-1 font-mono-tech text-[9.5px] font-semibold px-2 py-0.5 rounded-full shrink-0"
                    style={{
                      backgroundColor: 'var(--pine-soft)',
                      color: 'var(--pine)',
                      border: '1px solid var(--pine-border)',
                    }}
                  >
                    <CheckCircle2 className="w-3 h-3" />
                    CITED
                  </span>
                )}
              </div>

              {/* Modality & Confidence Pills */}
              <div className="flex flex-wrap gap-1.5 mt-3">
                {isWeb ? (
                  <span
                    className="inline-flex items-center gap-1 font-mono-tech text-[10px] font-semibold px-2 py-0.5 rounded-md"
                    style={{
                      backgroundColor: 'var(--marine-soft)',
                      color: 'var(--marine)',
                      border: '1px solid var(--marine-border)',
                    }}
                  >
                    <Globe className="w-3 h-3" />
                    LIVE WEB
                  </span>
                ) : isHybrid ? (
                  <span
                    className="font-mono-tech text-[10px] font-semibold px-2 py-0.5 rounded-md"
                    style={{
                      backgroundColor: 'var(--marine-soft)',
                      color: 'var(--marine)',
                      border: '1px solid var(--marine-border)',
                    }}
                  >
                    Hybrid Consensus · Dense + BM25
                  </span>
                ) : (
                  cite.retrieval_methods.map((m) => (
                    <span
                      key={m}
                      className="font-mono-tech text-[10px] font-semibold px-2 py-0.5 rounded-md uppercase"
                      style={{
                        backgroundColor: 'var(--bg-tray)',
                        color: 'var(--ink-secondary)',
                      }}
                    >
                      {m}
                    </span>
                  ))
                )}

                <span
                  className="font-mono-tech text-[10px] font-semibold px-2 py-0.5 rounded-md ml-auto"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  {(cite.final_score * 100).toFixed(0)}% Match
                </span>
              </div>

              {/* Verbatim Archival Quote */}
              <blockquote
                className="mt-3.5 px-3 py-2.5 rounded-r-xl text-[12px] leading-relaxed whitespace-pre-wrap"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  borderLeft: `3px solid ${isWeb ? 'var(--marine)' : 'var(--accent)'}`,
                  color: 'var(--ink-secondary)',
                }}
              >
                {cite.snippet}
              </blockquote>

              {/* Transparent Retrieval Score Meters */}
              <div
                className="mt-3.5 pt-3 space-y-2"
                style={{ borderTop: '1px solid var(--border-subtle)' }}
              >
                {isWeb ? (
                  <ScoreMeter label="Web Rank Score" value={cite.final_score} max={1} color="var(--marine)" />
                ) : (
                  <>
                    <ScoreMeter label="Dense Cosine" value={cite.dense_score} max={1} color="var(--marine)" />
                    <ScoreMeter label="BM25 Lexical" value={cite.sparse_score} max={15} color="var(--ochre)" />
                    <ScoreMeter label="RRF Fusion" value={cite.rrf_score} max={0.03} color="var(--accent)" />
                    <ScoreMeter label="Cross-Encoder Rerank" value={cite.rerank_score} max={1} color="var(--pine)" />
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
