/**
 * ============================================================================
 * LONG-DOCUMENT SUMMARIZER WORKSPACE
 * ============================================================================
 * Drives the backend SummarizationEngine across all 3 production architectures:
 * - Map-Reduce (Parallel section map + hierarchical tree reduce)
 * - Iterative Refine (Sequential rolling draft for narrative continuity)
 * - Query-Focused (Hybrid retrieval filtering + targeted synthesis)
 * Includes one-click Markdown report download!
 */

import { useState } from 'react';
import { Download, FileText, Layers, Loader2, Sparkles } from 'lucide-react';
import { api } from '../api/client';
import type { DocumentRecord, SummarizationMode, SummarizeResponse } from '../types/rag';

interface SummarizerPanelProps {
  documents: DocumentRecord[];
}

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
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-4xl mx-auto space-y-6">
        <div>
          <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
            <Layers className="w-5 h-5 text-indigo-400" />
            Long-Document Summarization Engine
          </h2>
          <p className="text-xs text-slate-400 mt-1">
            Handles arbitrarily long documents without context overflow using token-budgeted batching and page citations.
          </p>
        </div>

        {/* Configuration Card */}
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <label className="space-y-1.5 text-xs text-slate-300">
              <span>Target Document</span>
              <select
                value={effectiveDocId}
                onChange={(e) => setDocId(e.target.value)}
                className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
              >
                {documents.length === 0 ? (
                  <option value="">No documents uploaded yet</option>
                ) : (
                  documents.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename} ({d.page_count} sections · {d.total_tokens.toLocaleString()} tok)
                    </option>
                  ))
                )}
              </select>
            </label>

            <label className="space-y-1.5 text-xs text-slate-300">
              <span>Summarization Architecture</span>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as SummarizationMode)}
                className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
              >
                <option value="map_reduce">Map-Reduce (Parallel Hierarchical)</option>
                <option value="refine">Iterative Refine (Rolling Narrative)</option>
                <option value="query_focused">Query-Focused (Hybrid + Map-Reduce)</option>
              </select>
            </label>

            <label className="space-y-1.5 text-xs text-slate-300">
              <div className="flex justify-between">
                <span>Target Max Words</span>
                <span className="font-mono text-indigo-300">{maxWords}</span>
              </div>
              <input
                type="range"
                min={200}
                max={1500}
                step={100}
                value={maxWords}
                onChange={(e) => setMaxWords(Number(e.target.value))}
                className="w-full accent-indigo-500 mt-2"
              />
            </label>
          </div>

          <label className="block space-y-1.5 text-xs text-slate-300">
            <span>Optional Focus Topic (required for Query-Focused mode, optional for others)</span>
            <input
              type="text"
              value={focusQuery}
              onChange={(e) => setFocusQuery(e.target.value)}
              placeholder="e.g., Focus on latency benchmarks, citation accuracy, and production tradeoffs..."
              className="w-full rounded-lg bg-slate-950 border border-slate-800 px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-indigo-500"
            />
          </label>

          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-slate-500">
              {mode === 'map_reduce' && 'Maps batches concurrently -> recursively reduces into Executive Summary + citations.'}
              {mode === 'refine' && 'Walks sections sequentially, evolving one coherent rolling summary draft.'}
              {mode === 'query_focused' && 'Filters sections via Hybrid Search first, then synthesizes focused findings.'}
            </span>
            <button
              type="button"
              disabled={!effectiveDocId || loading}
              onClick={runSummary}
              className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white inline-flex items-center gap-2 cursor-pointer"
            >
              {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
              Generate Summary
            </button>
          </div>

          {error && (
            <p className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-lg p-2.5">
              {error}
            </p>
          )}
        </div>

        {/* Summary Output */}
        {result && (
          <div className="space-y-5">
            <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 space-y-4">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <div className="flex items-center gap-2 text-xs font-mono text-indigo-300">
                    <FileText className="w-3.5 h-3.5" />
                    <span>{result.document_name}</span>
                    <span>·</span>
                    <span>{result.mode}</span>
                    <span>·</span>
                    <span>{result.chunks_processed} sections ({result.total_tokens_processed.toLocaleString()} tok)</span>
                    <span>·</span>
                    <span>{result.duration_ms.toFixed(0)} ms</span>
                  </div>
                  <h3 className="text-lg font-bold text-slate-100 mt-1">Executive Summary</h3>
                </div>
                <button
                  type="button"
                  onClick={downloadMarkdown}
                  className="px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export .md
                </button>
              </div>

              <p className="text-sm text-slate-200 leading-relaxed whitespace-pre-wrap">
                {result.executive_summary}
              </p>

              {result.key_takeaways.length > 0 && (
                <div className="pt-3 border-t border-slate-800 space-y-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Key Takeaways
                  </h4>
                  <ul className="space-y-1.5">
                    {result.key_takeaways.map((item, idx) => (
                      <li key={idx} className="text-sm text-slate-300 flex gap-2">
                        <span className="text-indigo-400 font-bold">•</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {/* Section-by-Section Breakdown */}
            <div className="space-y-3">
              <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Section-by-Section Breakdown ({result.section_summaries.length} batches)
              </h4>
              {result.section_summaries.map((sec, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <h5 className="text-sm font-semibold text-slate-100">{sec.section_title}</h5>
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 shrink-0">
                      {sec.page_range}
                    </span>
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{sec.summary}</p>
                  {sec.key_points.length > 0 && (
                    <ul className="pt-1 space-y-1">
                      {sec.key_points.map((pt, j) => (
                        <li key={j} className="text-xs text-slate-400 flex gap-1.5">
                          <span className="text-slate-600">–</span>
                          <span>{pt}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
