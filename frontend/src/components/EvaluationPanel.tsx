/**
 * ============================================================================
 * RAGAS EVALUATION & CLOUD TELEMETRY OBSERVATORY
 * ============================================================================
 * Features:
 * - Custom SVG Radial Score Rings for Recall@K, MRR, NDCG@K & Faithfulness
 * - 3-Layer Cache Observatory (Neon Postgres, Redis L1 Semantic, Redis L2
 *   Embedding Cache, and KV Prompt Cache token savings)
 * - Clean archival telemetry ledger with visual latency bars
 */

import { useEffect, useState } from 'react';
import { Activity, Loader2, Play, RefreshCw, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import type { EvalReport, RetrievalConfig, TelemetrySummary } from '../types/rag';

interface EvaluationPanelProps {
  config: RetrievalConfig;
}

function RadialGaugeCard({
  label,
  value,
  display,
  sub,
  color,
}: {
  label: string;
  value: number;
  display: string;
  sub: string;
  color: string;
}) {
  const clamped = Math.max(0, Math.min(1, value));
  const r = 24;
  const circ = 2 * Math.PI * r;
  const offset = circ * (1 - clamped);

  return (
    <div className="paper-card rounded-2xl p-4 flex items-center gap-4">
      <div className="relative w-14 h-14 shrink-0">
        <svg viewBox="0 0 60 60" className="w-full h-full -rotate-90">
          <circle
            cx="30"
            cy="30"
            r={r}
            fill="none"
            stroke="var(--bg-tray)"
            strokeWidth="5"
          />
          <circle
            cx="30"
            cy="30"
            r={r}
            fill="none"
            stroke={color}
            strokeWidth="5"
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={offset}
            className="transition-all duration-500"
          />
        </svg>
        <div
          className="absolute inset-0 flex items-center justify-center font-mono-tech text-[11px] font-bold"
          style={{ color: 'var(--ink-primary)' }}
        >
          {Math.round(clamped * 100)}
        </div>
      </div>

      <div className="min-w-0">
        <div
          className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.12em]"
          style={{ color: 'var(--ink-muted)' }}
        >
          {label}
        </div>
        <div className="font-serif-display text-2xl leading-tight mt-0.5">{display}</div>
        <div className="text-[11px] truncate" style={{ color: 'var(--ink-secondary)' }}>
          {sub}
        </div>
      </div>
    </div>
  );
}

function TelemetryStat({
  label,
  value,
  sub,
  accent,
}: {
  label: string;
  value: string;
  sub?: string;
  accent?: string;
}) {
  return (
    <div className="paper-card rounded-2xl p-4">
      <div
        className="font-mono-tech text-[9.5px] font-semibold uppercase tracking-[0.13em]"
        style={{ color: 'var(--ink-muted)' }}
      >
        {label}
      </div>
      <div
        className="font-mono-tech text-2xl font-bold mt-1.5"
        style={{ color: accent ?? 'var(--ink-primary)' }}
      >
        {value}
      </div>
      {sub && (
        <div className="text-[11px] mt-1 truncate" style={{ color: 'var(--ink-secondary)' }}>
          {sub}
        </div>
      )}
    </div>
  );
}

export function EvaluationPanel({ config }: EvaluationPanelProps) {
  const [telemetry, setTelemetry] = useState<TelemetrySummary | null>(null);
  const [report, setReport] = useState<EvalReport | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadTelemetry = async () => {
    try {
      setTelemetry(await api.getTelemetry());
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load telemetry');
    }
  };

  useEffect(() => {
    loadTelemetry();
  }, []);

  const handleRunEval = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runEvaluation(config);
      setReport(res);
      await loadTelemetry();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation failed');
    } finally {
      setRunning(false);
    }
  };

  const handleClearCache = async () => {
    await api.clearSemanticCache();
    await loadTelemetry();
  };

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

  const maxTraceMs = Math.max(
    1,
    ...(telemetry?.recent_traces.slice(0, 12).map((t) => t.total_latency_ms) ?? [1]),
  );

  return (
    <div className="flex-1 overflow-y-auto px-6 md:px-10 py-8">
      <div className="max-w-5xl mx-auto space-y-7 animate-rise">
        {/* Observatory Header */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <div
              className="inline-flex items-center gap-2 font-mono-tech text-[10.5px] uppercase tracking-[0.16em]"
              style={{ color: 'var(--accent)' }}
            >
              <Activity className="w-3.5 h-3.5" />
              Quantitative RAG Evaluation &amp; Cloud Cache Telemetry
            </div>
            <h2 className="font-serif-display text-4xl leading-none">RAGAS Observatory</h2>
            <p className="text-sm" style={{ color: 'var(--ink-secondary)' }}>
              Benchmark your active RAG Lab config ({config.retrieval_mode} · {config.reranker_backend}) and monitor Neon Postgres, Upstash Redis &amp; KV Prompt Cache savings.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadTelemetry}
              className="px-3 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-all cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
            <button
              type="button"
              onClick={handleClearCache}
              className="px-3 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-all cursor-pointer"
              style={{
                backgroundColor: 'var(--ochre-soft)',
                border: '1px solid var(--ochre-border)',
                color: 'var(--ochre)',
              }}
            >
              <Trash2 className="w-3.5 h-3.5" />
              Flush Redis Cache
            </button>
            <button
              type="button"
              disabled={running}
              onClick={handleRunEval}
              className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-all disabled:opacity-40 cursor-pointer"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-ink)',
              }}
            >
              {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Run RAGAS Suite
            </button>
          </div>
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

        {/* RAGAS Benchmark Gauges */}
        {report && (
          <div className="space-y-4 animate-rise">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
              <RadialGaugeCard
                label="Recall@K"
                value={report.avg_recall_at_k}
                display={pct(report.avg_recall_at_k)}
                sub="Retrieval coverage"
                color="var(--marine)"
              />
              <RadialGaugeCard
                label="MRR"
                value={report.avg_mrr}
                display={report.avg_mrr.toFixed(3)}
                sub="First-hit rank quality"
                color="var(--accent)"
              />
              <RadialGaugeCard
                label="NDCG@K"
                value={report.avg_ndcg_at_k}
                display={report.avg_ndcg_at_k.toFixed(3)}
                sub="Position-weighted rank"
                color="var(--ochre)"
              />
              <RadialGaugeCard
                label="Faithfulness"
                value={report.avg_faithfulness}
                display={pct(report.avg_faithfulness)}
                sub="Hallucination defense"
                color="var(--pine)"
              />
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <TelemetryStat label="Answer Relevance" value={pct(report.avg_answer_relevance)} sub="LLM-as-Judge" />
              <TelemetryStat label="Context Precision" value={pct(report.avg_context_precision)} sub="Signal-to-noise" />
              <TelemetryStat label="Citation Accuracy" value={pct(report.avg_citation_accuracy)} sub="Valid [N] provenance" accent="var(--pine)" />
              <TelemetryStat label="Avg Latency" value={`${report.avg_latency_ms.toFixed(0)} ms`} sub={`${report.sample_count} benchmark samples`} />
            </div>

            <div className="paper-card rounded-2xl overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead
                  className="font-mono-tech text-[10px] uppercase tracking-[0.12em]"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    color: 'var(--ink-muted)',
                    borderBottom: '1px solid var(--border-subtle)',
                  }}
                >
                  <tr>
                    <th className="px-4 py-3">Benchmark Question</th>
                    <th className="px-3 py-3 text-right">Recall</th>
                    <th className="px-3 py-3 text-right">MRR</th>
                    <th className="px-3 py-3 text-right">Faith.</th>
                    <th className="px-3 py-3 text-right">Cite Acc.</th>
                    <th className="px-3 py-3 text-right">Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {report.results.map((r, i) => (
                    <tr
                      key={i}
                      style={{ borderTop: '1px solid var(--border-subtle)' }}
                    >
                      <td className="px-4 py-3 font-medium max-w-md" style={{ color: 'var(--ink-primary)' }}>
                        {r.question}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech font-semibold" style={{ color: 'var(--marine)' }}>
                        {pct(r.recall_at_k)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech font-semibold" style={{ color: 'var(--accent)' }}>
                        {r.mrr.toFixed(2)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech font-semibold" style={{ color: 'var(--pine)' }}>
                        {pct(r.faithfulness)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech font-semibold" style={{ color: 'var(--ochre)' }}>
                        {pct(r.citation_accuracy)}
                      </td>
                      <td className="px-3 py-3 text-right font-mono-tech" style={{ color: 'var(--ink-muted)' }}>
                        {r.latency_ms.toFixed(0)} ms
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Live Cloud Infrastructure & Multi-Layer Cache Telemetry */}
        {telemetry && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h3
                className="font-mono-tech text-[11px] font-bold uppercase tracking-[0.16em]"
                style={{ color: 'var(--ink-muted)' }}
              >
                Live Production Telemetry · Neon Postgres &amp; Upstash Redis
              </h3>
              <span
                className="font-mono-tech text-[10.5px]"
                style={{ color: 'var(--ink-muted)' }}
              >
                Corpus v{telemetry.semantic_cache.corpus_version} · {telemetry.semantic_cache.backend ?? 'upstash_redis'}
              </span>
            </div>

            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
              <TelemetryStat
                label="Total Queries"
                value={String(telemetry.total_queries)}
                sub="Neon PostgreSQL"
              />
              <TelemetryStat
                label="Avg Latency"
                value={`${telemetry.avg_latency_ms.toFixed(0)} ms`}
                sub="End-to-end"
              />
              <TelemetryStat
                label="L1 Semantic Cache"
                value={pct(telemetry.cache_hit_rate)}
                sub={`${telemetry.semantic_cache.active_entries} keys · ${telemetry.semantic_cache.total_hits} hits`}
                accent="var(--ochre)"
              />
              <TelemetryStat
                label="L2 Embed Cache"
                value={pct(telemetry.semantic_cache.embedding_cache_hit_rate ?? 0)}
                sub={`${telemetry.semantic_cache.embedding_cache_hits ?? 0} vectors reused`}
                accent="var(--marine)"
              />
              <TelemetryStat
                label="KV Prompt Saved"
                value={(telemetry.total_cached_tokens ?? 0).toLocaleString()}
                sub="Cached input tok"
                accent="var(--accent)"
              />
              <TelemetryStat
                label="Avg Faithfulness"
                value={pct(telemetry.avg_faithfulness)}
                sub={`${telemetry.total_tokens.toLocaleString()} total tok`}
                accent="var(--pine)"
              />
            </div>

            {/* Trace Ledger */}
            {telemetry.recent_traces.length > 0 && (
              <div className="paper-card rounded-2xl overflow-hidden">
                <table className="w-full text-left text-xs">
                  <thead
                    className="font-mono-tech text-[10px] uppercase tracking-[0.12em]"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      color: 'var(--ink-muted)',
                      borderBottom: '1px solid var(--border-subtle)',
                    }}
                  >
                    <tr>
                      <th className="px-4 py-3">Recent Query Ledger</th>
                      <th className="px-3 py-3">Route</th>
                      <th className="px-3 py-3 text-center">L1 Cache</th>
                      <th className="px-3 py-3 text-right">KV Saved</th>
                      <th className="px-3 py-3 text-right">Cites</th>
                      <th className="px-4 py-3 text-right w-40">Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {telemetry.recent_traces.slice(0, 12).map((t) => {
                      const barW = Math.max(8, Math.round((t.total_latency_ms / maxTraceMs) * 100));
                      return (
                        <tr
                          key={t.id}
                          style={{ borderTop: '1px solid var(--border-subtle)' }}
                        >
                          <td
                            className="px-4 py-3 font-medium max-w-md truncate"
                            style={{ color: 'var(--ink-primary)' }}
                          >
                            {t.query}
                          </td>
                          <td className="px-3 py-3">
                            <span
                              className="font-mono-tech text-[10px] font-semibold px-2 py-0.5 rounded"
                              style={{
                                backgroundColor: 'var(--marine-soft)',
                                color: 'var(--marine)',
                              }}
                            >
                              {t.route}
                            </span>
                          </td>
                          <td className="px-3 py-3 text-center">
                            {t.cache_hit ? (
                              <span
                                className="font-mono-tech text-[10px] font-bold px-2 py-0.5 rounded-full"
                                style={{
                                  backgroundColor: 'var(--ochre-soft)',
                                  color: 'var(--ochre)',
                                  border: '1px solid var(--ochre-border)',
                                }}
                              >
                                HIT
                              </span>
                            ) : (
                              <span style={{ color: 'var(--ink-faint)' }}>—</span>
                            )}
                          </td>
                          <td
                            className="px-3 py-3 text-right font-mono-tech"
                            style={{ color: (t.cached_tokens ?? 0) > 0 ? 'var(--accent)' : 'var(--ink-faint)' }}
                          >
                            {(t.cached_tokens ?? 0) > 0
                              ? (t.cached_tokens ?? 0).toLocaleString()
                              : '—'}
                          </td>
                          <td
                            className="px-3 py-3 text-right font-mono-tech font-semibold"
                            style={{ color: 'var(--ink-secondary)' }}
                          >
                            {t.citation_count}
                          </td>
                          <td className="px-4 py-3">
                            <div className="flex items-center justify-end gap-2">
                              <div
                                className="w-16 h-1.5 rounded-full overflow-hidden hidden sm:block"
                                style={{ backgroundColor: 'var(--bg-tray)' }}
                              >
                                <div
                                  className="h-full rounded-full"
                                  style={{
                                    width: `${barW}%`,
                                    backgroundColor: t.cache_hit ? 'var(--ochre)' : 'var(--accent)',
                                  }}
                                />
                              </div>
                              <span
                                className="font-mono-tech text-[11px] w-14 text-right"
                                style={{ color: 'var(--ink-muted)' }}
                              >
                                {t.total_latency_ms.toFixed(0)} ms
                              </span>
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
