/**
 * ============================================================================
 * RAG LAB HYPERPARAMETER CONTROL PANEL
 * ============================================================================
 * Interactive learning cockpit letting you toggle EVERY production RAG concept
 * live (Hybrid vs Dense vs BM25, RRF weights, Cross-Encoder Reranker, MMR,
 * Parent-Child Expansion, Lost-in-the-Middle, Contextual Compression,
 * Multi-Query, HyDE, CRAG, Self-RAG, Semantic Cache) and immediately observe
 * the difference in the Agentic Trace & Source Inspector!
 */

import { SlidersHorizontal } from 'lucide-react';
import type { RerankerBackend, RetrievalConfig, RetrievalMode } from '../types/rag';

interface RagLabPanelProps {
  config: RetrievalConfig;
  onChange: (next: RetrievalConfig) => void;
}

function Toggle({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <label className="flex items-start justify-between gap-2 p-2 rounded-lg bg-slate-950/60 border border-slate-800/80 hover:border-slate-700 cursor-pointer">
      <div>
        <div className="text-xs font-medium text-slate-200">{label}</div>
        <div className="text-[11px] text-slate-500">{hint}</div>
      </div>
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        className="mt-0.5 accent-indigo-500 w-4 h-4 rounded cursor-pointer"
      />
    </label>
  );
}

export function RagLabPanel({ config, onChange }: RagLabPanelProps) {
  const update = <K extends keyof RetrievalConfig>(key: K, value: RetrievalConfig[K]) => {
    onChange({ ...config, [key]: value });
  };

  return (
    <div className="border-b border-slate-800 bg-slate-900/80 px-5 py-4 space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <SlidersHorizontal className="w-4 h-4 text-indigo-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
            RAG Lab — Live Pipeline Controls
          </h3>
        </div>
        <span className="text-[11px] text-slate-500">
          Toggle any RAG technique below to inspect its impact in the live trace
        </span>
      </div>

      {/* Row 1: Retrieval Mode, RRF Weights, Reranker Backend, Top-K */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
        <div className="space-y-1">
          <label className="text-[11px] font-medium text-slate-400">Retrieval Mode</label>
          <select
            value={config.retrieval_mode}
            onChange={(e) => update('retrieval_mode', e.target.value as RetrievalMode)}
            className="w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
          >
            <option value="hybrid">Hybrid (Dense + BM25 + RRF)</option>
            <option value="dense">Dense Vector Only (Qdrant)</option>
            <option value="sparse">Sparse Lexical Only (BM25)</option>
          </select>
        </div>

        <div className="space-y-1">
          <label className="text-[11px] font-medium text-slate-400">Reranker Engine</label>
          <select
            value={config.reranker_backend}
            onChange={(e) => update('reranker_backend', e.target.value as RerankerBackend)}
            className="w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
          >
            <option value="flashrank">FlashRank Cross-Encoder (ONNX)</option>
            <option value="llm">LLM-as-Reranker</option>
            <option value="lexical">Lexical Overlap Reranker</option>
            <option value="none">None (Raw RRF Order)</option>
          </select>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>Dense / BM25 Weight</span>
            <span className="font-mono text-indigo-300">
              {config.dense_weight.toFixed(1)} / {config.sparse_weight.toFixed(1)}
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.1}
            value={config.dense_weight}
            onChange={(e) => {
              const d = Number(e.target.value);
              onChange({
                ...config,
                dense_weight: Number(d.toFixed(1)),
                sparse_weight: Number((1 - d).toFixed(1)),
              });
            }}
            className="w-full accent-indigo-500"
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px] text-slate-400">
            <span>Final Top-K Sources</span>
            <span className="font-mono text-indigo-300">{config.rerank_top_k}</span>
          </div>
          <input
            type="range"
            min={2}
            max={10}
            step={1}
            value={config.rerank_top_k}
            onChange={(e) => update('rerank_top_k', Number(e.target.value))}
            className="w-full accent-indigo-500"
          />
        </div>
      </div>

      {/* Row 2: All Agentic & Post-Retrieval Concept Toggles */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
        <Toggle
          label="CRAG Grader"
          hint="Self-correct weak chunks"
          checked={config.enable_crag}
          onChange={(v) => update('enable_crag', v)}
        />
        <Toggle
          label="Self-RAG Verify"
          hint="Hallucination check"
          checked={config.enable_self_rag}
          onChange={(v) => update('enable_self_rag', v)}
        />
        <Toggle
          label="Parent Expansion"
          hint="Small-to-Big context"
          checked={config.enable_parent_expansion}
          onChange={(v) => update('enable_parent_expansion', v)}
        />
        <Toggle
          label="MMR Diversity"
          hint="De-duplicate hits"
          checked={config.enable_mmr}
          onChange={(v) => update('enable_mmr', v)}
        />
        <Toggle
          label="Lost-in-Middle"
          hint="Edge-first reorder"
          checked={config.enable_lost_in_middle}
          onChange={(v) => update('enable_lost_in_middle', v)}
        />
        <Toggle
          label="Query Rewrite"
          hint="Resolve follow-ups"
          checked={config.enable_query_rewrite}
          onChange={(v) => update('enable_query_rewrite', v)}
        />
        <Toggle
          label="Multi-Query"
          hint="3x query expansion"
          checked={config.enable_multi_query}
          onChange={(v) => update('enable_multi_query', v)}
        />
        <Toggle
          label="HyDE"
          hint="Hypothetical doc embed"
          checked={config.enable_hyde}
          onChange={(v) => update('enable_hyde', v)}
        />
        <Toggle
          label="Compression"
          hint="Prune filler sentences"
          checked={config.enable_contextual_compression}
          onChange={(v) => update('enable_contextual_compression', v)}
        />
        <Toggle
          label="Semantic Cache"
          hint="Cosine >= 0.95 reuse"
          checked={config.enable_semantic_cache}
          onChange={(v) => update('enable_semantic_cache', v)}
        />
      </div>
    </div>
  );
}
