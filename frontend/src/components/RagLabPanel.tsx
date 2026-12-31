/**
 * ============================================================================
 * RAG LAB STUDIO CONSOLE (Braun / Teenage Engineering Precision Deck)
 * ============================================================================
 * Tactile hardware-inspired cockpit featuring:
 * - 4 one-click RAG Preset Profiles (Balanced Prod, Max Recall, Ultra-Fast, BM25 Exact)
 * - Dual-tone Dense vs BM25 RRF visual proportion meter + custom studio sliders
 * - Physical sliding toggle switches for all 10 production RAG techniques
 */

import { SlidersHorizontal, X } from 'lucide-react';
import {
  DEFAULT_RETRIEVAL_CONFIG,
  type RerankerBackend,
  type RetrievalConfig,
  type RetrievalMode,
} from '../types/rag';

interface RagLabPanelProps {
  config: RetrievalConfig;
  onChange: (next: RetrievalConfig) => void;
  onClose?: () => void;
}

const PRESETS: Array<{ name: string; tag: string; patch: Partial<RetrievalConfig> }> = [
  {
    name: 'Balanced Prod',
    tag: 'Recommended',
    patch: { ...DEFAULT_RETRIEVAL_CONFIG },
  },
  {
    name: 'Docs + Web',
    tag: 'CRAG Web',
    patch: {
      ...DEFAULT_RETRIEVAL_CONFIG,
      enable_web_search: true,
      enable_crag: true,
      enable_self_rag: true,
    },
  },
  {
    name: 'Max Recall',
    tag: 'HyDE + 3x Q',
    patch: {
      retrieval_mode: 'hybrid',
      dense_weight: 0.6,
      sparse_weight: 0.4,
      rerank_top_k: 7,
      enable_multi_query: true,
      enable_hyde: true,
      enable_crag: true,
      enable_self_rag: true,
      enable_parent_expansion: true,
      enable_mmr: true,
      enable_lost_in_middle: true,
    },
  },
  {
    name: 'Ultra-Fast',
    tag: 'Low Latency',
    patch: {
      retrieval_mode: 'hybrid',
      reranker_backend: 'lexical',
      rerank_top_k: 4,
      enable_multi_query: false,
      enable_hyde: false,
      enable_crag: false,
      enable_self_rag: false,
      enable_semantic_cache: true,
    },
  },
  {
    name: 'BM25 Exact',
    tag: 'Codes & IDs',
    patch: {
      retrieval_mode: 'sparse',
      dense_weight: 0.0,
      sparse_weight: 1.0,
      rerank_top_k: 6,
      enable_hyde: false,
      enable_mmr: false,
    },
  },
];

function StudioSwitch({
  label,
  hint,
  checked,
  onChange,
  activeColor = 'var(--accent)',
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  activeColor?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className="flex items-center justify-between gap-2.5 p-2.5 rounded-xl text-left transition-all cursor-pointer"
      style={{
        backgroundColor: checked ? 'var(--bg-surface)' : 'var(--bg-surface-2)',
        border: `1px solid ${checked ? 'var(--border-strong)' : 'var(--border-subtle)'}`,
      }}
    >
      <div className="min-w-0">
        <div
          className="text-[11.5px] font-semibold truncate"
          style={{ color: checked ? 'var(--ink-primary)' : 'var(--ink-secondary)' }}
        >
          {label}
        </div>
        <div className="text-[10px] truncate mt-0.5" style={{ color: 'var(--ink-muted)' }}>
          {hint}
        </div>
      </div>

      {/* Tactile Hardware Pill Switch */}
      <div
        className="w-8 h-[18px] rounded-full p-[2px] transition-colors shrink-0 flex items-center"
        style={{
          backgroundColor: checked ? activeColor : 'var(--border-strong)',
          justifyContent: checked ? 'flex-end' : 'flex-start',
        }}
      >
        <span
          className="w-3.5 h-3.5 rounded-full block shadow-sm transition-transform"
          style={{ backgroundColor: '#FFFDF9' }}
        />
      </div>
    </button>
  );
}

export function RagLabPanel({ config, onChange, onClose }: RagLabPanelProps) {
  const update = <K extends keyof RetrievalConfig>(key: K, value: RetrievalConfig[K]) => {
    onChange({ ...config, [key]: value });
  };

  const densePct = Math.round(config.dense_weight * 100);
  const sparsePct = Math.round(config.sparse_weight * 100);

  return (
    <section
      className="px-6 py-4 space-y-4 shrink-0 animate-rise"
      style={{
        backgroundColor: 'var(--bg-tray)',
        borderBottom: '1px solid var(--border-subtle)',
      }}
    >
      {/* Console Masthead & One-Click Presets */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div
            className="w-7 h-7 rounded-lg flex items-center justify-center"
            style={{
              backgroundColor: 'var(--accent-soft)',
              color: 'var(--accent)',
              border: '1px solid var(--border-accent)',
            }}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
          </div>
          <div>
            <h3
              className="font-mono-tech text-[11px] font-bold uppercase tracking-[0.16em]"
              style={{ color: 'var(--ink-primary)' }}
            >
              RAG Lab · Pipeline Console
            </h3>
            <p className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>
              Adjust retrieval weights, rerankers, and agentic verification live
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {PRESETS.map((preset) => (
            <button
              key={preset.name}
              type="button"
              onClick={() => onChange({ ...config, ...preset.patch })}
              className="px-2.5 py-1 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1.5 transition-all cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.borderColor = 'var(--accent)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.borderColor = 'var(--border-subtle)';
              }}
            >
              <span>{preset.name}</span>
              <span className="font-mono-tech text-[9.5px]" style={{ color: 'var(--ink-muted)' }}>
                {preset.tag}
              </span>
            </button>
          ))}

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              className="p-1.5 rounded-lg ml-1 cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
              aria-label="Close RAG Lab"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Row 1: Core Knobs */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
        <div
          className="p-3 rounded-xl space-y-1.5"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <label
            className="block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.12em]"
            style={{ color: 'var(--ink-muted)' }}
          >
            Retrieval Mode
          </label>
          <select
            value={config.retrieval_mode}
            onChange={(e) => update('retrieval_mode', e.target.value as RetrievalMode)}
            className="w-full rounded-lg px-2.5 py-1.5 text-xs font-medium focus:outline-none cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            <option value="hybrid">Hybrid (Dense + BM25 + RRF)</option>
            <option value="dense">Dense Vector Only (Qdrant)</option>
            <option value="sparse">Sparse Lexical Only (BM25)</option>
          </select>
        </div>

        <div
          className="p-3 rounded-xl space-y-1.5"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <label
            className="block font-mono-tech text-[10px] font-semibold uppercase tracking-[0.12em]"
            style={{ color: 'var(--ink-muted)' }}
          >
            Cross-Encoder Reranker
          </label>
          <select
            value={config.reranker_backend}
            onChange={(e) => update('reranker_backend', e.target.value as RerankerBackend)}
            className="w-full rounded-lg px-2.5 py-1.5 text-xs font-medium focus:outline-none cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            <option value="flashrank">FlashRank Cross-Encoder (ONNX)</option>
            <option value="llm">LLM-as-Reranker</option>
            <option value="lexical">Lexical Overlap Reranker</option>
            <option value="none">None (Raw RRF Order)</option>
          </select>
        </div>

        <div
          className="p-3 rounded-xl space-y-2"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex justify-between items-center font-mono-tech text-[10px]">
            <span className="font-semibold" style={{ color: 'var(--marine)' }}>
              DENSE {densePct}%
            </span>
            <span className="font-semibold" style={{ color: 'var(--ochre)' }}>
              BM25 {sparsePct}%
            </span>
          </div>

          {/* Dual-Tone Visual Proportion Meter */}
          <div className="h-1.5 rounded-full overflow-hidden flex gap-[2px]">
            <div style={{ width: `${densePct}%`, backgroundColor: 'var(--marine)' }} />
            <div style={{ width: `${sparsePct}%`, backgroundColor: 'var(--ochre)' }} />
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
            className="w-full studio-slider"
          />
        </div>

        <div
          className="p-3 rounded-xl space-y-2"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex justify-between items-center font-mono-tech text-[10px]">
            <span className="uppercase tracking-[0.12em] font-semibold" style={{ color: 'var(--ink-muted)' }}>
              Final Top-K Sources
            </span>
            <span
              className="px-1.5 py-0.5 rounded font-bold"
              style={{
                backgroundColor: 'var(--accent-soft)',
                color: 'var(--accent)',
              }}
            >
              K = {config.rerank_top_k}
            </span>
          </div>
          <input
            type="range"
            min={2}
            max={10}
            step={1}
            value={config.rerank_top_k}
            onChange={(e) => update('rerank_top_k', Number(e.target.value))}
            className="w-full studio-slider mt-1"
          />
        </div>
      </div>

      {/* Row 2: 11 Tactile Technique Switches */}
      <div className="grid grid-cols-2 md:grid-cols-6 gap-2">
        <StudioSwitch
          label="CRAG Web Search"
          hint="Live web fallback & route"
          checked={config.enable_web_search}
          onChange={(v) => update('enable_web_search', v)}
          activeColor="var(--marine)"
        />
        <StudioSwitch
          label="CRAG Grader"
          hint="Self-correct weak hits"
          checked={config.enable_crag}
          onChange={(v) => update('enable_crag', v)}
        />
        <StudioSwitch
          label="Self-RAG Verify"
          hint="Hallucination check"
          checked={config.enable_self_rag}
          onChange={(v) => update('enable_self_rag', v)}
        />
        <StudioSwitch
          label="Parent Expansion"
          hint="Small-to-Big context"
          checked={config.enable_parent_expansion}
          onChange={(v) => update('enable_parent_expansion', v)}
        />
        <StudioSwitch
          label="MMR Diversity"
          hint="De-duplicate chunks"
          checked={config.enable_mmr}
          onChange={(v) => update('enable_mmr', v)}
        />
        <StudioSwitch
          label="Lost-in-Middle"
          hint="Edge-first reorder"
          checked={config.enable_lost_in_middle}
          onChange={(v) => update('enable_lost_in_middle', v)}
        />
        <StudioSwitch
          label="Query Rewrite"
          hint="Resolve follow-ups"
          checked={config.enable_query_rewrite}
          onChange={(v) => update('enable_query_rewrite', v)}
        />
        <StudioSwitch
          label="Multi-Query"
          hint="3x query expansion"
          checked={config.enable_multi_query}
          onChange={(v) => update('enable_multi_query', v)}
        />
        <StudioSwitch
          label="HyDE"
          hint="Hypothetical passage"
          checked={config.enable_hyde}
          onChange={(v) => update('enable_hyde', v)}
        />
        <StudioSwitch
          label="Compression"
          hint="Prune filler sentences"
          checked={config.enable_contextual_compression}
          onChange={(v) => update('enable_contextual_compression', v)}
        />
        <StudioSwitch
          label="Redis Cache"
          hint="Cosine >= 0.95 reuse"
          checked={config.enable_semantic_cache}
          onChange={(v) => update('enable_semantic_cache', v)}
        />
      </div>
    </section>
  );
}
