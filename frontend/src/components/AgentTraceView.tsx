/**
 * ============================================================================
 * LIVE AGENTIC RAG PIPELINE TRACE VISUALIZER
 * ============================================================================
 * Displays each stage executed by the backend AgenticRAGOrchestrator in real
 * time (Guardrail -> Semantic Cache -> Adaptive Router -> Query Transform ->
 * Hybrid Search & Rerank -> CRAG -> Context Engineering -> Generate -> Self-RAG)
 * with per-stage latencies and expandable details so learners can SEE every RAG
 * concept execute step-by-step!
 */

import { useState } from 'react';
import {
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Database,
  FileSearch,
  GitBranch,
  Layers,
  ShieldCheck,
  Sparkles,
  Zap,
} from 'lucide-react';
import type { AgentStep } from '../types/rag';

interface AgentTraceViewProps {
  steps: AgentStep[];
  isStreaming?: boolean;
}

function stageMeta(stage: string): { icon: typeof Brain; color: string } {
  switch (stage) {
    case 'guardrail':
      return { icon: ShieldCheck, color: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30' };
    case 'cache':
      return { icon: Zap, color: 'text-amber-400 bg-amber-500/10 border-amber-500/30' };
    case 'router':
      return { icon: GitBranch, color: 'text-sky-400 bg-sky-500/10 border-sky-500/30' };
    case 'query_transform':
      return { icon: Sparkles, color: 'text-violet-400 bg-violet-500/10 border-violet-500/30' };
    case 'hybrid_search':
    case 'compare_retrieval':
      return { icon: Database, color: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/30' };
    case 'crag':
      return { icon: FileSearch, color: 'text-orange-400 bg-orange-500/10 border-orange-500/30' };
    case 'context_build':
      return { icon: Layers, color: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/30' };
    case 'self_rag':
      return { icon: CheckCircle2, color: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30' };
    default:
      return { icon: Brain, color: 'text-slate-300 bg-slate-800 border-slate-700' };
  }
}

export function AgentTraceView({ steps, isStreaming }: AgentTraceViewProps) {
  const [expanded, setExpanded] = useState(Boolean(isStreaming));

  if (steps.length === 0) return null;

  const totalStepMs = steps.reduce((acc, s) => acc + (s.duration_ms || 0), 0);

  return (
    <div className="mb-3 rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full flex items-center justify-between px-3.5 py-2.5 text-xs hover:bg-slate-800/60 transition-colors"
      >
        <div className="flex items-center gap-2 text-slate-300 font-medium">
          {expanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
          <Brain className="w-3.5 h-3.5 text-indigo-400" />
          <span>Agentic RAG Trace</span>
          <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 font-mono">
            {steps.length} stages
          </span>
          {isStreaming && (
            <span className="inline-flex items-center gap-1 text-indigo-400 animate-pulse">
              <span className="w-1.5 h-1.5 rounded-full bg-indigo-400" />
              Running...
            </span>
          )}
        </div>
        <span className="text-slate-500 font-mono">{totalStepMs.toFixed(0)} ms</span>
      </button>

      {expanded && (
        <div className="px-3.5 pb-3 pt-1 space-y-2 border-t border-slate-800/80">
          {steps.map((step) => {
            const { icon: Icon, color } = stageMeta(step.stage);
            return (
              <div
                key={`${step.step_number}-${step.stage}`}
                className="flex items-start gap-2.5 text-xs"
              >
                <div className={`mt-0.5 p-1 rounded-md border shrink-0 ${color}`}>
                  <Icon className="w-3.5 h-3.5" />
                </div>
                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-200">
                      {step.step_number}. {step.title}
                    </span>
                    <span className="text-[11px] font-mono text-slate-500 shrink-0">
                      {step.duration_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <p className="text-slate-400 leading-relaxed mt-0.5 break-words">{step.detail}</p>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
