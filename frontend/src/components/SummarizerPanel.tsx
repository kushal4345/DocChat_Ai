/**
 * ============================================================================
 * LONG-DOC PRESS — EDITORIAL MONOGRAPH SUMMARIZATION ENGINE
 * ============================================================================
 * Visual architecture selector cards (Map-Reduce, Iterative Refine, Query-Focused)
 * + Monograph-grade Executive Summary, numbered Key Takeaways, page-anchored
 * Section Cards, and one-click Markdown report download!
 */

import { useState } from 'react';
import {
  Compass,
  Download,
  FileStack,
  FileText,
  GitMerge,
  Loader2,
  Repeat,
  Sparkles,
} from 'lucide-react';
import { api } from '../api/client';
import type { DocumentRecord, SummarizationMode, SummarizeResponse } from '../types/rag';

interface SummarizerPanelProps {
  documents: DocumentRecord[];
}

const ARCH_CARDS: Array<{
  id: SummarizationMode;
  title: string;
  tag: string;
  desc: string;
  icon: typeof GitMerge;
}> = [
  {
    id: 'map_reduce',
    title: 'Map-Reduce',
    tag: 'PARALLEL · FAST',
    desc: 'Maps section batches concurrently, then hierarchically tree-reduces into a cited Executive Monograph.',
    icon: GitMerge,
  },
  {
    id: 'refine',
    title: 'Iterative Refine',
    tag: 'NARRATIVE FLOW',
    desc: 'Walks sections sequentially, evolving a single cohesive draft with unbroken continuity.',
    icon: Repeat,
  },
  {
    id: 'query_focused',
    title: 'Query-Focused',
    tag: 'HYBRID FILTERED',
    desc: 'Retrieves only passages matching your focus topic via Hybrid RRF before synthesis.',
    icon: Compass,
  },
];

export function SummarizerPanel({ documents }: SummarizerPanelProps) {
  const [docId, setDocId] = useState<string>(documents[0]?.doc_id ?? '');
  const [mode, setMode] = useState<SummarizationMode>('map_reduce');
  const [focusQuery, setFocusQuery] = useState('');
  const [maxWords, setMaxWords] = useState(600);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummarizeResponse | null>(null);

  const effectiveDocId = docId || documents[0]?.doc_id || '';

  const runSummary = async () => {
    if (!effectiveDocId) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.summarizeDocument({
        doc_id: effectiveDocId,
        mode,
        focus_query: focusQuery.trim() || undefined,
        max_words: maxWords,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Summarization failed');
    } finally {
      setLoading(false);
    }
  };

  const downloadMarkdown = () => {
    if (!result) return;
    const blob = new Blob([result.markdown_report], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.document_name}_summary_${result.mode}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex-1 overflow-y-auto px-6 md:px-10 py-8">
      <div className="max-w-4xl mx-auto space-y-7 animate-rise">
        {/* Editorial Header */}
        <div className="space-y-2">
          <div
            className="inline-flex items-center gap-2 font-mono-tech text-[10.5px] uppercase tracking-[0.16em]"
            style={{ color: 'var(--accent)' }}
          >
            <FileStack className="w-3.5 h-3.5" />
            Hierarchical Token-Budgeted Synthesis
          </div>
          <h2 className="font-serif-display text-4xl leading-none">Long-Document Press</h2>
          <p className="text-sm max-w-2xl" style={{ color: 'var(--ink-secondary)' }}>
            Distill arbitrarily long manuscripts into structured monographs with verifiable page
            ranges — zero context-window overflow.
          </p>
        </div>

        {/* Configuration Desk */}
        <div className="paper-card rounded-2xl p-6 space-y-5">
          {/* 3 Visual Architecture Selector Cards */}
          <div className="space-y-2">
            <span
              className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.15em]"
              style={{ color: 'var(--ink-muted)' }}
            >
              01 · Select Synthesis Architecture
            </span>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              {ARCH_CARDS.map((card) => {
                const Icon = card.icon;
                const active = mode === card.id;
                return (
                  <button
                    key={card.id}
                    type="button"
                    onClick={() => setMode(card.id)}
                    className="p-4 rounded-xl text-left transition-all cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-surface-2)',
                      border: `1.5px solid ${active ? 'var(--accent)' : 'var(--border-subtle)'}`,
                    }}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <Icon
                        className="w-4 h-4"
                        style={{ color: active ? 'var(--accent)' : 'var(--ink-muted)' }}
                      />
                      <span
                        className="font-mono-tech text-[9.5px] font-bold tracking-[0.1em]"
                        style={{ color: active ? 'var(--accent)' : 'var(--ink-muted)' }}
                      >
                        {card.tag}
                      </span>
                    </div>
                    <div className="text-sm font-bold" style={{ color: 'var(--ink-primary)' }}>
                      {card.title}
                    </div>
                    <p className="text-[11.5px] leading-relaxed mt-1" style={{ color: 'var(--ink-secondary)' }}>
                      {card.desc}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Document & Length Controls */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <label className="md:col-span-2 space-y-1.5">
              <span
                className="block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em]"
                style={{ color: 'var(--ink-muted)' }}
              >
                02 · Source Manuscript
              </span>
              <select
                value={effectiveDocId}
                onChange={(e) => setDocId(e.target.value)}
                className="w-full rounded-xl px-3.5 py-2.5 text-xs font-medium focus:outline-none cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              >
                {documents.length === 0 ? (
                  <option value="">No documents archived yet — load Samples in the sidebar</option>
                ) : (
                  documents.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename} ({d.page_count} sections · {d.total_tokens.toLocaleString()} tokens)
                    </option>
                  ))
                )}
              </select>
            </label>

            <label className="space-y-1.5">
              <div className="flex justify-between font-mono-tech text-[10px] uppercase tracking-[0.12em]">
                <span style={{ color: 'var(--ink-muted)' }}>03 · Word Target</span>
                <span className="font-bold" style={{ color: 'var(--accent)' }}>
                  {maxWords} w
                </span>
              </div>
              <div
                className="rounded-xl px-3.5 py-3 flex items-center"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <input
                  type="range"
                  min={200}
                  max={1500}
                  step={100}
                  value={maxWords}
                  onChange={(e) => setMaxWords(Number(e.target.value))}
                  className="w-full studio-slider"
                />
              </div>
            </label>
          </div>

          <label className="block space-y-1.5">
            <span
              className="block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.14em]"
              style={{ color: 'var(--ink-muted)' }}
            >
              04 · Editorial Focus Lens {mode === 'query_focused' ? '(Required)' : '(Optional)'}
            </span>
            <input
              type="text"
              value={focusQuery}
              onChange={(e) => setFocusQuery(e.target.value)}
              placeholder="e.g., Focus on latency benchmarks, citation accuracy, and production tradeoffs..."
              className="w-full rounded-xl px-3.5 py-2.5 text-xs focus:outline-none"
              style={{
                backgroundColor: 'var(--bg-surface-2)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            />
          </label>

          <div className="flex items-center justify-end pt-1">
            <button
              type="button"
              disabled={!effectiveDocId || loading}
              onClick={runSummary}
              className="px-5 py-2.5 rounded-xl text-xs font-semibold inline-flex items-center gap-2 transition-all disabled:opacity-35 cursor-pointer"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-ink)',
              }}
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
              {loading ? 'Composing Monograph...' : 'Generate Monograph'}
            </button>
          </div>

          {error && (
            <p
              className="text-xs rounded-xl p-3"
              style={{
                backgroundColor: 'var(--crimson-soft)',
                color: 'var(--crimson)',
                border: '1px solid rgba(180, 35, 44, 0.3)',
              }}
            >
              {error}
            </p>
          )}
        </div>

        {/* Printed Monograph Output */}
        {result && (
          <div className="space-y-6 animate-rise">
            <article className="paper-elevated rounded-2xl p-7 space-y-5">
              {/* Colophon Bar */}
              <div
                className="flex flex-wrap items-start justify-between gap-4 pb-4"
                style={{ borderBottom: '1px solid var(--border-subtle)' }}
              >
                <div>
                  <div
                    className="flex flex-wrap items-center gap-2 font-mono-tech text-[10.5px]"
                    style={{ color: 'var(--accent)' }}
                  >
                    <FileText className="w-3.5 h-3.5" />
                    <span className="font-semibold">{result.document_name}</span>
                    <span>·</span>
                    <span className="uppercase">{result.mode}</span>
                    <span>·</span>
                    <span>
                      {result.chunks_processed} sections ({result.total_tokens_processed.toLocaleString()} tok)
                    </span>
                    <span>·</span>
                    <span>{result.duration_ms.toFixed(0)} ms</span>
                  </div>
                  <h3 className="font-serif-display text-3xl mt-1.5">Executive Summary</h3>
                </div>

                <button
                  type="button"
                  onClick={downloadMarkdown}
                  className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 shrink-0 transition-all cursor-pointer"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-strong)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  <Download className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
                  Export Markdown
                </button>
              </div>

              <p
                className="text-[15px] leading-[1.78] whitespace-pre-wrap"
                style={{ color: 'var(--ink-primary)' }}
              >
                {result.executive_summary}
              </p>

              {result.key_takeaways.length > 0 && (
                <div
                  className="pt-5 space-y-3"
                  style={{ borderTop: '1px solid var(--border-subtle)' }}
                >
                  <h4
                    className="font-mono-tech text-[10.5px] font-bold uppercase tracking-[0.16em]"
                    style={{ color: 'var(--ink-muted)' }}
                  >
                    Key Takeaways
                  </h4>
                  <ul className="space-y-2.5">
                    {result.key_takeaways.map((item, idx) => (
                      <li key={idx} className="flex items-start gap-3 text-[13.5px] leading-relaxed">
                        <span
                          className="font-mono-tech text-[10.5px] font-bold px-1.5 py-0.5 rounded mt-0.5 shrink-0"
                          style={{
                            backgroundColor: 'var(--accent-soft)',
                            color: 'var(--accent)',
                          }}
                        >
                          {String(idx + 1).padStart(2, '0')}
                        </span>
                        <span style={{ color: 'var(--ink-primary)' }}>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </article>

            {/* Section-by-Section Index */}
            <div className="space-y-3">
              <h4
                className="font-mono-tech text-[10.5px] font-bold uppercase tracking-[0.16em]"
                style={{ color: 'var(--ink-muted)' }}
              >
                Section-by-Section Index ({result.section_summaries.length} batches)
              </h4>
              <div className="grid grid-cols-1 gap-3">
                {result.section_summaries.map((sec, idx) => (
                  <div key={idx} className="paper-card rounded-2xl p-5 space-y-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <h5 className="font-serif-display text-xl" style={{ color: 'var(--ink-primary)' }}>
                        {sec.section_title}
                      </h5>
                      <span
                        className="font-mono-tech text-[10.5px] font-semibold px-2.5 py-0.5 rounded-full shrink-0"
                        style={{
                          backgroundColor: 'var(--pine-soft)',
                          color: 'var(--pine)',
                          border: '1px solid var(--pine-border)',
                        }}
                      >
                        {sec.page_range}
                      </span>
                    </div>
                    <p className="text-[13px] leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                      {sec.summary}
                    </p>
                    {sec.key_points.length > 0 && (
                      <ul className="pt-1.5 space-y-1">
                        {sec.key_points.map((pt, j) => (
                          <li key={j} className="text-xs flex gap-2" style={{ color: 'var(--ink-muted)' }}>
                            <span style={{ color: 'var(--accent)' }}>—</span>
                            <span>{pt}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
