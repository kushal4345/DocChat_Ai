/**
 * ============================================================================
 * LIVE AGENTIC RAG PIPELINE TRACE TIMELINE (Proportional Latency Instrument)
 * ============================================================================
 * Displays each stage executed by AgenticRAGOrchestrator in real time with:
 * - Proportional horizontal latency ribbon visible even when collapsed
 * - Architectural vertical timeline rail with stage badges & exact ms timings
 */

import { useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  FileSearch,
  GitBranch,
  Globe,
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

function stageTone(stage: string): {
  icon: typeof Cpu;
  accent: string;
  soft: string;
  border: string;
} {
  switch (stage) {
    case 'guardrail':
    case 'self_rag':
      return {
        icon: stage === 'guardrail' ? ShieldCheck : CheckCircle2,
        accent: 'var(--pine)',
        soft: 'var(--pine-soft)',
        border: 'var(--pine-border)',
      };
    case 'cache':
    case 'crag':
      return {
        icon: stage === 'cache' ? Zap : FileSearch,
        accent: 'var(--ochre)',
        soft: 'var(--ochre-soft)',
        border: 'var(--ochre-border)',
      };
    case 'web_search':
      return {
        icon: Globe,
        accent: 'var(--marine)',
        soft: 'var(--marine-soft)',
        border: 'var(--marine-border)',
      };
    case 'router':
    case 'hybrid_search':
    case 'compare_retrieval':
    case 'context_build':
      return {
        icon:
          stage === 'router'
            ? GitBranch
            : stage === 'context_build'
              ? Layers
              : Database,
        accent: 'var(--marine)',
        soft: 'var(--marine-soft)',
        border: 'var(--marine-border)',
      };
    case 'query_transform':
    case 'generate':
    case 'summarize':
      return {
        icon: Sparkles,
        accent: 'var(--accent)',
        soft: 'var(--accent-soft)',
        border: 'var(--border-accent)',
      };
    default:
      return {
        icon: Cpu,
        accent: 'var(--ink-secondary)',
        soft: 'var(--bg-tray)',
        border: 'var(--border-subtle)',
      };
  }
}

export function AgentTraceView({ steps, isStreaming }: AgentTraceViewProps) {
  const [expanded, setExpanded] = useState(Boolean(isStreaming));

  if (steps.length === 0) return null;

  const totalStepMs = steps.reduce((acc, s) => acc + (s.duration_ms || 0), 0);
  const safeTotal = Math.max(totalStepMs, 1);

  return (
    <div
      className="mb-4 rounded-xl overflow-hidden"
      style={{
        backgroundColor: 'var(--bg-surface-2)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <button
        type="button"
        onClick={() => setExpanded((prev) => !prev)}
        className="w-full px-3.5 py-2.5 flex flex-col gap-2 text-left transition-colors cursor-pointer"
        onMouseEnter={(e) => {
          e.currentTarget.style.backgroundColor = 'var(--bg-surface-hover)';
        }}
        onMouseLeave={(e) => {
          e.currentTarget.style.backgroundColor = 'transparent';
        }}
      >
        <div className="flex items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 font-semibold" style={{ color: 'var(--ink-primary)' }}>
            {expanded ? (
              <ChevronDown className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
            ) : (
              <ChevronRight className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
            )}
            <span className="font-mono-tech text-[10.5px] uppercase tracking-[0.12em]">
              Pipeline Trace
            </span>
            <span
              className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded"
              style={{
                backgroundColor: 'var(--bg-tray)',
                color: 'var(--ink-secondary)',
              }}
            >
              {steps.length} {steps.length === 1 ? 'stage' : 'stages'}
            </span>
            {isStreaming && (
              <span
                className="inline-flex items-center gap-1.5 font-mono-tech text-[10px] font-semibold"
                style={{ color: 'var(--accent)' }}
              >
                <span
                  className="w-1.5 h-1.5 rounded-full live-dot"
                  style={{ backgroundColor: 'var(--accent)' }}
                />
                EXECUTING
              </span>
            )}
          </div>

          <span className="font-mono-tech text-[11px]" style={{ color: 'var(--ink-muted)' }}>
            {totalStepMs.toFixed(0)} ms
          </span>
        </div>

        {/* Mini Proportional Latency Distribution Bar */}
        <div
          className="h-1.5 w-full rounded-full overflow-hidden flex gap-[2px]"
          style={{ backgroundColor: 'var(--bg-tray)' }}
        >
          {steps.map((step) => {
            const tone = stageTone(step.stage);
            const widthPct = Math.max(4, ((step.duration_ms || 1) / safeTotal) * 100);
            return (
              <div
                key={`bar-${step.step_number}-${step.stage}`}
                title={`${step.title}: ${step.duration_ms.toFixed(1)} ms`}
                style={{
                  width: `${widthPct}%`,
                  backgroundColor: tone.accent,
                  opacity: 0.85,
                }}
              />
            );
          })}
        </div>
      </button>

      {expanded && (
        <div
          className="px-4 py-3.5 space-y-3"
          style={{ borderTop: '1px solid var(--border-subtle)' }}
        >
          {steps.map((step, idx) => {
            const tone = stageTone(step.stage);
            const Icon = tone.icon;
            const isLast = idx === steps.length - 1;
            return (
              <div
                key={`${step.step_number}-${step.stage}`}
                className="relative flex items-start gap-3 text-xs"
              >
                {/* Vertical connector rail */}
                {!isLast && (
                  <div
                    className="absolute left-[13px] top-7 bottom-[-14px] w-px"
                    style={{ backgroundColor: 'var(--border-subtle)' }}
                  />
                )}

                <div
                  className="mt-0.5 w-7 h-7 rounded-lg flex items-center justify-center shrink-0 z-10"
                  style={{
                    backgroundColor: tone.soft,
                    border: `1px solid ${tone.border}`,
                    color: tone.accent,
                  }}
                >
                  <Icon className="w-3.5 h-3.5" />
                </div>

                <div className="flex-1 min-w-0 pt-0.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
                      <span
                        className="font-mono-tech text-[10.5px] mr-1.5"
                        style={{ color: 'var(--ink-muted)' }}
                      >
                        {String(step.step_number).padStart(2, '0')}
                      </span>
                      {step.title}
                    </span>
                    <span
                      className="font-mono-tech text-[10.5px] shrink-0"
                      style={{ color: 'var(--ink-muted)' }}
                    >
                      {step.duration_ms.toFixed(1)} ms
                    </span>
                  </div>
                  <p
                    className="text-[11.5px] leading-relaxed mt-0.5 break-words"
                    style={{ color: 'var(--ink-secondary)' }}
                  >
                    {step.detail}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
