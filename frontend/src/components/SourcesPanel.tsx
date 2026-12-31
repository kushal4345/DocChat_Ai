import { useEffect, useRef } from 'react';
import { BookOpen, ExternalLink, FileText, Globe, Plug, X } from 'lucide-react';
import type { Citation } from '../types/rag';

interface SourcesPanelProps {
  citations: Citation[];
  activeIndex: number | null;
  onSelect: (index: number) => void;
  onClose: () => void;
}

export function SourcesPanel({
  citations,
  activeIndex,
  onSelect,
  onClose,
}: SourcesPanelProps) {
  const refs = useRef<Record<number, HTMLDivElement | null>>({});

  useEffect(() => {
    if (activeIndex !== null && refs.current[activeIndex]) {
      refs.current[activeIndex]?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [activeIndex]);

  if (citations.length === 0) return null;

  return (
    <aside
      className="w-full sm:w-[360px] flex flex-col h-full shrink-0"
      style={{
        backgroundColor: 'var(--bg-sidebar)',
        borderLeft: '1px solid var(--border-subtle)',
      }}
    >
      <div
        className="px-5 py-4 flex items-center justify-between shrink-0"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2.5">
          <BookOpen className="w-4 h-4" style={{ color: 'var(--accent)' }} />
          <div>
            <h2 className="font-display text-sm font-bold">Sources</h2>
            <p className="text-xs" style={{ color: 'var(--ink-muted)' }}>
              {citations.length} referenced {citations.length === 1 ? 'passage' : 'passages'}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1.5 rounded-lg transition-colors cursor-pointer"
          style={{ color: 'var(--ink-secondary)' }}
          aria-label="Close sources"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3.5 space-y-3">
        {citations.map((cite) => {
          const isSelected = activeIndex === cite.index;
          const isWeb = cite.source_type === 'web';
          const isMcp = cite.source_type === 'mcp';

          return (
            <div
              key={`${cite.chunk_id}-${cite.index}`}
              ref={(el) => {
                refs.current[cite.index] = el;
              }}
              onClick={() => onSelect(cite.index)}
              className="surface-card rounded-xl p-4 space-y-3 cursor-pointer transition-all"
              style={{
                borderColor: isSelected
                  ? isWeb
                    ? 'var(--info)'
                    : 'var(--accent)'
                  : 'var(--border-subtle)',
              }}
            >
              <div className="flex items-start gap-2.5">
                <span
                  className="w-6 h-6 rounded-md font-mono-tech text-[11px] font-semibold flex items-center justify-center shrink-0 mt-0.5"
                  style={
                    isSelected
                      ? {
                          backgroundColor: isWeb ? 'var(--info)' : 'var(--accent)',
                          color: isWeb ? '#FFFFFF' : 'var(--accent-ink)',
                        }
                      : {
                          backgroundColor: isWeb ? 'var(--info-soft)' : 'var(--accent-soft)',
                          color: isWeb ? 'var(--info)' : 'var(--accent)',
                        }
                  }
                >
                  {cite.index}
                </span>

                <div className="min-w-0 flex-1">
                  {isWeb && cite.source_url ? (
                    <>
                      <a
                        href={cite.source_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        onClick={(e) => e.stopPropagation()}
                        className="inline-flex items-center gap-1.5 text-xs font-semibold hover:underline max-w-full"
                        style={{ color: 'var(--info)' }}
                      >
                        <Globe className="w-3.5 h-3.5 shrink-0" />
                        <span className="truncate">{cite.section_title || cite.document_name}</span>
                        <ExternalLink className="w-3 h-3 shrink-0 opacity-75" />
                      </a>
                      <p className="text-[11px] truncate mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                        {cite.document_name}
                      </p>
                    </>
                  ) : isMcp ? (
                    <>
                      {cite.source_url ? (
                        <a
                          href={cite.source_url}
                          target="_blank"
                          rel="noopener noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          className="inline-flex items-center gap-1.5 text-xs font-semibold hover:underline max-w-full"
                          style={{ color: 'var(--accent)' }}
                        >
                          <Plug className="w-3.5 h-3.5 shrink-0" />
                          <span className="truncate">{cite.section_title || cite.document_name}</span>
                          <ExternalLink className="w-3 h-3 shrink-0 opacity-75" />
                        </a>
                      ) : (
                        <div className="flex items-center gap-1.5 text-xs font-semibold" style={{ color: 'var(--accent)' }}>
                          <Plug className="w-3.5 h-3.5 shrink-0" />
                          <span className="truncate">{cite.section_title || cite.document_name}</span>
                        </div>
                      )}
                      <p className="text-[11px] truncate mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                        {cite.document_name}
                      </p>
                    </>
                  ) : (
                    <>
                      <div className="flex items-center gap-1.5 text-xs font-semibold">
                        <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                        <span className="truncate">{cite.document_name}</span>
                      </div>
                      <p className="text-[11px] truncate mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                        {cite.section_title} · Page {cite.page_number}
                      </p>
                    </>
                  )}
                </div>
              </div>

              <blockquote
                className="text-xs leading-relaxed pl-3 py-1 whitespace-pre-wrap"
                style={{
                  borderLeft: `2px solid ${isWeb ? 'var(--info)' : 'var(--accent)'}`,
                  color: 'var(--ink-secondary)',
                }}
              >
                {cite.snippet}
              </blockquote>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
