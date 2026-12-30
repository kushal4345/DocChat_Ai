/**
 * ============================================================================
 * SOURCE ATTRIBUTION & RETRIEVAL SCORE INSPECTOR DRAWER
 * ============================================================================
 * When a user clicks any `[1]`, `[2]` citation inside an answer (or opens
 * Sources), this drawer displays:
 * - Exact document filename, page number, and section heading
 * - Retrieval modality badges (Dense Vector, Sparse BM25, or Hybrid Consensus!)
 * - Side-by-side score breakdown (Dense Cosine, BM25, RRF, Cross-Encoder Rerank)
 * - Exact verbatim text snippet from the source document
 */

import { BookOpen, CheckCircle2, FileText, X } from 'lucide-react';
import type { Citation } from '../types/rag';

interface SourceDrawerProps {
  citations: Citation[];
  activeCitationIndex: number | null;
  onSelectIndex: (idx: number) => void;
  onClose: () => void;
}

function ScoreBar({ label, value, max = 1, accent }: { label: string; value: number | null; max?: number; accent: string }) {
  if (value === null || value === undefined) return null;
  const pct = Math.max(4, Math.min(100, Math.round((value / max) * 100)));
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-[11px] text-slate-400">
        <span>{label}</span>
        <span className="font-mono text-slate-200">{value.toFixed(4)}</span>
      </div>
      <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
        <div className={`h-full rounded-full ${accent}`} style={{ width: `${pct}%` }} />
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
  if (citations.length === 0) return null;

  return (
    <aside className="w-96 border-l border-slate-800 bg-slate-900/90 flex flex-col h-full shrink-0">
      <div className="px-4 py-3.5 border-b border-slate-800 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-indigo-400" />
          <h2 className="text-sm font-semibold text-slate-100">
            Cited Sources ({citations.length})
          </h2>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded-lg text-slate-400 hover:text-slate-100 hover:bg-slate-800"
          aria-label="Close source inspector"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3 space-y-3">
        {citations.map((cite) => {
          const isSelected = activeCitationIndex === cite.index;
          const isHybrid =
            cite.retrieval_methods.includes('dense') && cite.retrieval_methods.includes('bm25');

          return (
            <div
              key={`${cite.chunk_id}-${cite.index}`}
              onClick={() => onSelectIndex(cite.index)}
              className={`rounded-xl border p-3.5 cursor-pointer transition-all ${
                isSelected
                  ? 'border-indigo-500 bg-indigo-500/10 shadow-lg shadow-indigo-950/50'
                  : 'border-slate-800 bg-slate-950/70 hover:border-slate-700'
              }`}
            >
              {/* Header row */}
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <span className="px-2 py-0.5 rounded-md bg-indigo-500/20 border border-indigo-500/40 text-indigo-300 font-mono text-xs font-bold shrink-0">
                    [{cite.index}]
                  </span>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-100 truncate">
                      <FileText className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      <span className="truncate">{cite.document_name}</span>
                    </div>
                    <p className="text-[11px] text-slate-400 truncate mt-0.5">
                      {cite.section_title} · Page {cite.page_number}
                    </p>
                  </div>
                </div>
                {cite.cited_in_answer && (
                  <span
                    title="Explicitly cited in the generated answer"
                    className="inline-flex items-center gap-1 text-[10px] px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 shrink-0"
                  >
                    <CheckCircle2 className="w-3 h-3" />
                    Cited
                  </span>
                )}
              </div>

              {/* Modality Badges */}
              <div className="flex flex-wrap gap-1.5 mt-2.5">
                {isHybrid ? (
                  <span className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-violet-500/15 text-violet-300 border border-violet-500/30">
                    Hybrid Consensus (Dense + BM25)
                  </span>
                ) : (
                  cite.retrieval_methods.map((m) => (
                    <span
                      key={m}
                      className="text-[10px] font-medium px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700 uppercase"
                    >
                      {m}
                    </span>
                  ))
                )}
                <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-800/80 text-slate-300">
                  Final: {(cite.final_score * 100).toFixed(0)}%
                </span>
              </div>

              {/* Verbatim Supporting Snippet */}
              <blockquote className="mt-3 pl-2.5 border-l-2 border-indigo-500/50 text-xs text-slate-300 leading-relaxed whitespace-pre-wrap">
                {cite.snippet}
              </blockquote>

              {/* Transparent Retrieval Score Breakdown */}
              <div className="mt-3 pt-2.5 border-t border-slate-800/80 space-y-2">
                <ScoreBar label="Dense Cosine" value={cite.dense_score} max={1} accent="bg-sky-500" />
                <ScoreBar label="BM25 Lexical" value={cite.sparse_score} max={15} accent="bg-amber-500" />
                <ScoreBar label="RRF Fusion" value={cite.rrf_score} max={0.03} accent="bg-violet-500" />
                <ScoreBar label="Cross-Encoder Rerank" value={cite.rerank_score} max={1} accent="bg-emerald-500" />
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
