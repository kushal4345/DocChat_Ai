/**
 * ============================================================================
 * RAGAS EVALUATION & PRODUCTION TELEMETRY DASHBOARD
 * ============================================================================
 * Lets you:
 * 1. Run the live RAGAS-style evaluation benchmark against your active RAG Lab
 *    config (compare Hybrid vs Dense vs BM25 or Reranker ON vs OFF quantitatively!)
 * 2. Monitor real-time production metrics: Total Queries, Avg Latency, Semantic
 *    Cache Hit Rate (with one-click cache flush), Avg Faithfulness, and Trace Log.
 */

import { useEffect, useState } from 'react';
import { Activity, BarChart3, Loader2, Play, RefreshCw, Trash2 } from 'lucide-react';
import { api } from '../api/client';
import type { EvalReport, RetrievalConfig, TelemetrySummary } from '../types/rag';

interface EvaluationPanelProps {
  config: RetrievalConfig;
}

function MetricCard({ label, value, sub, color }: { label: string; value: string; sub?: string; color?: string }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="text-[11px] font-medium uppercase tracking-wider text-slate-400">{label}</div>
      <div className={`text-2xl font-bold font-mono mt-1 ${color ?? 'text-slate-100'}`}>{value}</div>
      {sub && <div className="text-[11px] text-slate-500 mt-0.5">{sub}</div>}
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

  return (
    <div className="flex-1 overflow-y-auto p-6">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header & Action Bar */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
              <BarChart3 className="w-5 h-5 text-indigo-400" />
              RAGAS Evaluation & Production Observability
            </h2>
            <p className="text-xs text-slate-400 mt-1">
              Benchmark Retrieval (Recall@K, MRR, NDCG@K) & Generation (Faithfulness, Relevance, Citation Accuracy) using your active RAG Lab config.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={loadTelemetry}
              className="px-3 py-2 rounded-xl border border-slate-800 bg-slate-900 hover:bg-slate-800 text-xs text-slate-300 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Refresh
            </button>
            <button
              type="button"
              onClick={handleClearCache}
              className="px-3 py-2 rounded-xl border border-slate-800 bg-slate-900 hover:bg-slate-800 text-xs text-amber-300 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Flush Cache
            </button>
            <button
              type="button"
              disabled={running}
              onClick={handleRunEval}
              className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-xs font-semibold text-white inline-flex items-center gap-1.5 cursor-pointer"
            >
              {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Run RAGAS Benchmark
            </button>
          </div>
        </div>

        {error && (
          <p className="text-xs text-rose-300 bg-rose-500/10 border border-rose-500/30 rounded-xl p-3">
            {error}
          </p>
        )}

        {/* RAGAS Benchmark Results */}
        {report && (
          <div className="space-y-4">
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <MetricCard label="Recall@K" value={pct(report.avg_recall_at_k)} sub="Retrieval coverage" color="text-sky-400" />
              <MetricCard label="MRR" value={report.avg_mrr.toFixed(3)} sub="Mean Reciprocal Rank" color="text-indigo-400" />
              <MetricCard label="NDCG@K" value={report.avg_ndcg_at_k.toFixed(3)} sub="Ranking quality" color="text-violet-400" />
              <MetricCard label="Faithfulness" value={pct(report.avg_faithfulness)} sub="Hallucination defense" color="text-emerald-400" />
              <MetricCard label="Answer Relevance" value={pct(report.avg_answer_relevance)} sub="LLM-as-Judge" />
              <MetricCard label="Context Precision" value={pct(report.avg_context_precision)} sub="Signal-to-noise" />
              <MetricCard label="Citation Accuracy" value={pct(report.avg_citation_accuracy)} sub="Valid [N] provenance" />
              <MetricCard label="Avg Latency" value={`${report.avg_latency_ms.toFixed(0)} ms`} sub={`${report.sample_count} samples`} />
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-3">Benchmark Question</th>
                    <th className="px-3 py-3 text-right">Recall</th>
                    <th className="px-3 py-3 text-right">MRR</th>
                    <th className="px-3 py-3 text-right">Faith.</th>
                    <th className="px-3 py-3 text-right">Cite Acc.</th>
                    <th className="px-3 py-3 text-right">Latency</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {report.results.map((r, i) => (
                    <tr key={i} className="hover:bg-slate-800/30">
                      <td className="px-4 py-3 text-slate-200 max-w-md">{r.question}</td>
                      <td className="px-3 py-3 text-right font-mono text-sky-300">{pct(r.recall_at_k)}</td>
                      <td className="px-3 py-3 text-right font-mono text-indigo-300">{r.mrr.toFixed(2)}</td>
                      <td className="px-3 py-3 text-right font-mono text-emerald-300">{pct(r.faithfulness)}</td>
                      <td className="px-3 py-3 text-right font-mono text-amber-300">{pct(r.citation_accuracy)}</td>
                      <td className="px-3 py-3 text-right font-mono text-slate-400">{r.latency_ms.toFixed(0)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {/* Live Production Telemetry */}
        {telemetry && (
          <div className="space-y-4">
            <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
              <Activity className="w-4 h-4 text-emerald-400" />
              Live Telemetry & Semantic Cache
            </h3>
            <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
              <MetricCard label="Total Queries" value={String(telemetry.total_queries)} sub="Neon PostgreSQL" />
              <MetricCard label="Avg Latency" value={`${telemetry.avg_latency_ms.toFixed(0)} ms`} />
              <MetricCard
                label="L1 Semantic Cache"
                value={pct(telemetry.cache_hit_rate)}
                sub={`${telemetry.semantic_cache.active_entries} keys · v${telemetry.semantic_cache.corpus_version}`}
                color="text-amber-400"
              />
              <MetricCard
                label="L2 Embed Cache"
                value={pct(telemetry.semantic_cache.embedding_cache_hit_rate ?? 0)}
                sub={`${telemetry.semantic_cache.embedding_cache_hits ?? 0} hits · ${telemetry.semantic_cache.backend ?? 'redis'}`}
                color="text-sky-400"
              />
              <MetricCard
                label="KV Prompt Cached"
                value={(telemetry.total_cached_tokens ?? 0).toLocaleString()}
                sub="Saved input tokens"
                color="text-violet-400"
              />
              <MetricCard label="Avg Faithfulness" value={pct(telemetry.avg_faithfulness)} sub={`${telemetry.total_tokens.toLocaleString()} tot tok`} color="text-emerald-400" />
            </div>

            {telemetry.recent_traces.length > 0 && (
              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
                <table className="w-full text-left text-xs">
                  <thead className="bg-slate-950/80 text-slate-400 border-b border-slate-800">
                    <tr>
                      <th className="px-4 py-2.5">Recent Query</th>
                      <th className="px-3 py-2.5">Route</th>
                      <th className="px-3 py-2.5 text-center">Cache</th>
                      <th className="px-3 py-2.5 text-right">Cites</th>
                      <th className="px-3 py-2.5 text-right">Latency</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {telemetry.recent_traces.slice(0, 12).map((t) => (
                      <tr key={t.id} className="hover:bg-slate-800/30">
                        <td className="px-4 py-2.5 text-slate-200 max-w-md truncate">{t.query}</td>
                        <td className="px-3 py-2.5 font-mono text-sky-300">{t.route}</td>
                        <td className="px-3 py-2.5 text-center">
                          {t.cache_hit ? (
                            <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 font-mono text-[10px]">
                              HIT
                            </span>
                          ) : (
                            <span className="text-slate-600">–</span>
                          )}
                        </td>
                        <td className="px-3 py-2.5 text-right font-mono text-slate-300">{t.citation_count}</td>
                        <td className="px-3 py-2.5 text-right font-mono text-slate-400">
                          {t.total_latency_ms.toFixed(0)} ms
                        </td>
                      </tr>
                    ))}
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
