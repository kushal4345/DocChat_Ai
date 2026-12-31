import { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Bug,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  ExternalLink,
  Loader2,
  Plug,
  Send,
  Sparkles,
  Wrench,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  DispatchFileIssueResponse,
  IssueSeverity,
  MCPServerPublic,
} from '../types/rag';

export interface IssueFileContext {
  repoFullName: string;
  repoUrl: string;
  ref: string;
  filePath: string;
  language: string;
  blobUrl: string;
  /** Numbered file start line offset for `fileContent` (1-indexed). */
  fileStartLine: number;
  fileTotalLines: number;
  fileContent: string;
  fileExplanation?: string | null;
  initialStartLine?: number | null;
  initialEndLine?: number | null;
}

interface SendIssueModalProps {
  open: boolean;
  context: IssueFileContext | null;
  mcpServers: MCPServerPublic[];
  onClose: () => void;
  onConnectAutoOps: () => void;
}

const SEVERITY_OPTIONS: Array<{
  value: IssueSeverity;
  label: string;
  tone: { bg: string; border: string; color: string };
}> = [
  {
    value: 'low',
    label: 'Low',
    tone: { bg: 'var(--bg-surface-2)', border: 'var(--border-subtle)', color: 'var(--ink-secondary)' },
  },
  {
    value: 'medium',
    label: 'Medium',
    tone: { bg: 'var(--warning-soft)', border: 'var(--border-subtle)', color: 'var(--warning)' },
  },
  {
    value: 'high',
    label: 'High',
    tone: { bg: 'var(--danger-soft)', border: 'var(--danger-border)', color: 'var(--danger)' },
  },
  {
    value: 'critical',
    label: 'Critical',
    tone: { bg: 'var(--danger)', border: 'var(--danger)', color: '#ffffff' },
  },
];

function scoreServerForAutoOps(srv: MCPServerPublic): number {
  const hay = `${srv.name} ${srv.description} ${srv.url ?? ''} ${srv.command ?? ''}`.toLowerCase();
  let score = 0;
  if (hay.includes('autoops') || hay.includes('autops') || hay.includes('auto-ops') || hay.includes('auto_ops')) {
    score += 100;
  }
  for (const kw of ['ops', 'incident', 'triage', 'sentry', 'linear', 'jira', 'alert', 'bug']) {
    if (hay.includes(kw)) score += 10;
  }
  if (srv.tools.length > 0) score += 5;
  return score;
}

function sliceLines(
  content: string,
  contentStartLine: number,
  targetStart: number | null,
  targetEnd: number | null,
): string {
  if (!content) return '';
  const allLines = content.split('\n');
  if (!targetStart) {
    return allLines.slice(0, 60).join('\n');
  }
  const s = Math.max(1, targetStart);
  const e = Math.max(s, targetEnd ?? s);
  // Include +/- 3 lines of context when only a single line is selected so AutoOps AI sees surrounding logic
  const pad = s === e ? 3 : 0;
  const fromIdx = Math.max(0, s - pad - contentStartLine);
  const toIdx = Math.min(allLines.length, e + pad - contentStartLine + 1);
  return allLines
    .slice(fromIdx, toIdx)
    .map((line, i) => `${contentStartLine + fromIdx + i}: ${line}`)
    .join('\n');
}

export function SendIssueModal({
  open,
  context,
  mcpServers,
  onClose,
  onConnectAutoOps,
}: SendIssueModalProps) {
  const externalServers = useMemo(
    () =>
      mcpServers
        .filter((s) => !s.is_builtin && s.enabled)
        .sort((a, b) => scoreServerForAutoOps(b) - scoreServerForAutoOps(a)),
    [mcpServers],
  );

  const [selectedServerId, setSelectedServerId] = useState<string>('');
  const [selectedToolName, setSelectedToolName] = useState<string>('');
  const [title, setTitle] = useState('');
  const [severity, setSeverity] = useState<IssueSeverity>('high');
  const [errorDescription, setErrorDescription] = useState('');
  const [startLineInput, setStartLineInput] = useState<string>('');
  const [endLineInput, setEndLineInput] = useState<string>('');

  const [showSnippet, setShowSnippet] = useState(true);
  const [showPayloadEditor, setShowPayloadEditor] = useState(false);
  const [customPayloadJson, setCustomPayloadJson] = useState('');
  const [useCustomPayload, setUseCustomPayload] = useState(false);

  const [diagnosing, setDiagnosing] = useState(false);
  const [previewing, setPreviewing] = useState(false);
  const [sending, setSending] = useState(false);
  const [copiedPayload, setCopiedPayload] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);
  const [result, setResult] = useState<DispatchFileIssueResponse | null>(null);

  // Reset form cleanly whenever opened for a new file / line range
  useEffect(() => {
    if (!open || !context) return;
    const defaultSrv = externalServers[0]?.server_id ?? '';
    setSelectedServerId(defaultSrv);
    setSelectedToolName('');
    const s = context.initialStartLine ?? null;
    const e = context.initialEndLine ?? s;
    setStartLineInput(s ? String(s) : '');
    setEndLineInput(e ? String(e) : '');
    const lineTag = s ? (e && e !== s ? ` (L${s}-L${e})` : ` (L${s})`) : '';
    setTitle(`Error in ${context.filePath}${lineTag}`);
    setSeverity('high');
    setErrorDescription('');
    setShowPayloadEditor(false);
    setCustomPayloadJson('');
    setUseCustomPayload(false);
    setFormError(null);
    setResult(null);
  }, [open, context, externalServers]);

  // Close on Escape key
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const activeServer = useMemo(
    () => externalServers.find((s) => s.server_id === selectedServerId) ?? externalServers[0] ?? null,
    [externalServers, selectedServerId],
  );

  const parsedStartLine = useMemo(() => {
    const n = parseInt(startLineInput, 10);
    return Number.isFinite(n) && n >= 1 ? n : null;
  }, [startLineInput]);

  const parsedEndLine = useMemo(() => {
    const n = parseInt(endLineInput, 10);
    return Number.isFinite(n) && n >= 1 ? n : parsedStartLine;
  }, [endLineInput, parsedStartLine]);

  const codeSnippet = useMemo(() => {
    if (!context) return '';
    return sliceLines(
      context.fileContent,
      context.fileStartLine,
      parsedStartLine,
      parsedEndLine,
    );
  }, [context, parsedStartLine, parsedEndLine]);

  if (!open || !context) return null;

  const blobPermalink = parsedStartLine
    ? `${context.blobUrl}#L${parsedStartLine}${
        parsedEndLine && parsedEndLine !== parsedStartLine ? `-L${parsedEndLine}` : ''
      }`
    : context.blobUrl;

  const handleAiDiagnose = async () => {
    setDiagnosing(true);
    setFormError(null);
    try {
      const diag = await api.diagnoseFileIssue({
        repo_full_name: context.repoFullName,
        repo_url: context.repoUrl,
        ref: context.ref,
        file_path: context.filePath,
        language: context.language,
        start_line: parsedStartLine ?? undefined,
        end_line: parsedEndLine ?? undefined,
        code_snippet: codeSnippet,
        user_note: errorDescription,
      });
      setTitle(diag.title);
      setSeverity(diag.severity);
      const sections = [diag.error_description];
      if (diag.suspected_root_cause) {
        sections.push(`\nSuspected Root Cause:\n${diag.suspected_root_cause}`);
      }
      if (diag.suggested_fix) {
        sections.push(`\nSuggested Fix:\n${diag.suggested_fix}`);
      }
      setErrorDescription(sections.join('\n').trim());
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'AI diagnosis failed.');
    } finally {
      setDiagnosing(false);
    }
  };

  const buildRequestPayload = (dryRun: boolean) => {
    let overrideArgs: Record<string, unknown> | undefined;
    if (!dryRun && useCustomPayload && customPayloadJson.trim()) {
      overrideArgs = JSON.parse(customPayloadJson) as Record<string, unknown>;
    }
    return {
      server_id: activeServer?.server_id,
      tool_name: selectedToolName || undefined,
      title: title.trim() || `Issue in ${context.filePath}`,
      error_description:
        errorDescription.trim() || `Error encountered while reviewing ${context.filePath}.`,
      severity,
      repo_full_name: context.repoFullName,
      repo_url: context.repoUrl,
      ref: context.ref,
      file_path: context.filePath,
      language: context.language,
      blob_url: blobPermalink,
      start_line: parsedStartLine ?? undefined,
      end_line: parsedEndLine ?? undefined,
      code_snippet: codeSnippet,
      file_explanation: context.fileExplanation ?? undefined,
      override_arguments: overrideArgs,
      dry_run: dryRun,
    };
  };

  const handlePreviewPayload = async () => {
    if (!activeServer) {
      // Even without a connected server, show the standard JSON payload users can copy
      const fallback = {
        title: title.trim() || `Issue in ${context.filePath}`,
        severity,
        error_description: errorDescription.trim(),
        repository: context.repoFullName,
        repo_url: context.repoUrl,
        branch: context.ref,
        file_path: context.filePath,
        start_line: parsedStartLine,
        end_line: parsedEndLine,
        blob_url: blobPermalink,
        language: context.language,
        code_snippet: codeSnippet,
        source: 'docchat_ai',
      };
      setCustomPayloadJson(JSON.stringify(fallback, null, 2));
      setShowPayloadEditor(true);
      return;
    }

    setPreviewing(true);
    setFormError(null);
    try {
      const res = await api.dispatchFileIssue(buildRequestPayload(true));
      setCustomPayloadJson(JSON.stringify(res.mapped_arguments, null, 2));
      if (!selectedToolName && res.tool_name) {
        setSelectedToolName(res.tool_name);
      }
      setShowPayloadEditor(true);
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to map MCP payload.');
    } finally {
      setPreviewing(false);
    }
  };

  const handleCopyPayload = () => {
    const text =
      customPayloadJson.trim() ||
      JSON.stringify(
        {
          title: title.trim(),
          severity,
          error_description: errorDescription.trim(),
          repository: context.repoFullName,
          repo_url: context.repoUrl,
          branch: context.ref,
          file_path: context.filePath,
          start_line: parsedStartLine,
          end_line: parsedEndLine,
          blob_url: blobPermalink,
          language: context.language,
          code_snippet: codeSnippet,
          source: 'docchat_ai',
        },
        null,
        2,
      );
    navigator.clipboard.writeText(text);
    setCopiedPayload(true);
    setTimeout(() => setCopiedPayload(false), 1600);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeServer) {
      setFormError('Connect your AutoOps AI MCP server first to dispatch issues directly.');
      return;
    }
    if (!title.trim() || !errorDescription.trim()) {
      setFormError('Please enter both an issue title and error description (or click AI Auto-Diagnose).');
      return;
    }

    setSending(true);
    setFormError(null);
    setResult(null);
    try {
      const payload = buildRequestPayload(false);
      const res = await api.dispatchFileIssue(payload);
      setResult(res);
      setCustomPayloadJson(JSON.stringify(res.mapped_arguments, null, 2));
    } catch (err) {
      setFormError(err instanceof Error ? err.message : 'Failed to send issue via MCP.');
    } finally {
      setSending(false);
    }
  };

  const targetDisplayName = activeServer?.name || 'AutoOps AI';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-6"
      style={{ backgroundColor: 'rgba(10, 14, 22, 0.62)', backdropFilter: 'blur(4px)' }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="surface-card w-full max-w-2xl max-h-[90vh] rounded-2xl flex flex-col overflow-hidden shadow-2xl"
        style={{ borderColor: 'var(--border-strong)' }}
      >
        {/* Modal Header */}
        <div
          className="px-5 py-4 flex items-start justify-between gap-3 shrink-0"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <div className="flex items-start gap-3 min-w-0">
            <div
              className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0 mt-0.5"
              style={{
                backgroundColor: 'var(--danger-soft)',
                border: '1px solid var(--danger-border)',
                color: 'var(--danger)',
              }}
            >
              <Bug className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <h2 className="font-display text-base font-bold leading-snug">
                Send File Issue to {targetDisplayName}
              </h2>
              <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                Automatically maps this file, line range, and error context to your MCP server&apos;s
                tool schema.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg cursor-pointer"
            style={{ color: 'var(--ink-muted)' }}
            aria-label="Close issue modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Modal Body */}
        <form onSubmit={handleSubmit} className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {/* File Context Banner */}
          <div
            className="rounded-xl p-3 flex flex-wrap items-center justify-between gap-2 text-xs"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <div className="flex flex-wrap items-center gap-2 min-w-0">
              <Code2 className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
              <span className="font-mono-tech font-semibold truncate" style={{ color: 'var(--ink-primary)' }}>
                {context.filePath}
              </span>
              <span className="font-mono-tech text-[11px]" style={{ color: 'var(--ink-muted)' }}>
                {context.repoFullName}@{context.ref}
              </span>
            </div>
            <a
              href={blobPermalink}
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-[11px] font-medium hover:underline shrink-0"
              style={{ color: 'var(--accent)' }}
            >
              <span>Permalink</span>
              <ExternalLink className="w-3 h-3" />
            </a>
          </div>

          {/* Target MCP Server & Tool Picker OR Connect AutoOps AI CTA */}
          {externalServers.length === 0 ? (
            <div
              className="rounded-xl p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
              style={{
                backgroundColor: 'var(--warning-soft)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div className="space-y-1">
                <div
                  className="text-xs font-bold inline-flex items-center gap-1.5"
                  style={{ color: 'var(--warning)' }}
                >
                  <Plug className="w-3.5 h-3.5" />
                  <span>AutoOps AI MCP server not connected yet</span>
                </div>
                <p className="text-xs" style={{ color: 'var(--ink-secondary)' }}>
                  Connect your AutoOps AI (or any issue-triage) MCP server once, and you can send
                  file errors directly from here in one click.
                </p>
              </div>
              <button
                type="button"
                onClick={onConnectAutoOps}
                className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
              >
                <Plug className="w-3.5 h-3.5" />
                <span>Connect AutoOps AI</span>
              </button>
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                  Target MCP Server
                </label>
                <select
                  value={activeServer?.server_id ?? ''}
                  onChange={(e) => {
                    setSelectedServerId(e.target.value);
                    setSelectedToolName('');
                  }}
                  className="w-full px-3 py-2 rounded-xl text-xs font-medium focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  {externalServers.map((srv) => (
                    <option key={srv.server_id} value={srv.server_id}>
                      {srv.name} ({srv.tools.length} tools)
                    </option>
                  ))}
                </select>
              </div>

              <div className="space-y-1">
                <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                  MCP Tool
                </label>
                <select
                  value={selectedToolName}
                  onChange={(e) => setSelectedToolName(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl text-xs font-mono-tech focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  <option value="">Auto-select best issue/error tool</option>
                  {(activeServer?.tools ?? []).map((t) => (
                    <option key={t.name} value={t.name}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}

          {/* Issue Title + Line Range */}
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-3">
            <div className="sm:col-span-8 space-y-1">
              <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                Issue Title
              </label>
              <input
                type="text"
                required
                value={title}
                onChange={(e) => setTitle(e.target.value)}
                placeholder="e.g. Unhandled null pointer in auth callback"
                className="w-full px-3 py-2 rounded-xl text-sm focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </div>

            <div className="sm:col-span-2 space-y-1">
              <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                Start Line
              </label>
              <input
                type="number"
                min={1}
                max={context.fileTotalLines || 99999}
                value={startLineInput}
                onChange={(e) => setStartLineInput(e.target.value)}
                placeholder="All"
                className="w-full px-2.5 py-2 rounded-xl text-xs font-mono-tech focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </div>

            <div className="sm:col-span-2 space-y-1">
              <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                End Line
              </label>
              <input
                type="number"
                min={1}
                max={context.fileTotalLines || 99999}
                value={endLineInput}
                onChange={(e) => setEndLineInput(e.target.value)}
                placeholder="All"
                className="w-full px-2.5 py-2 rounded-xl text-xs font-mono-tech focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </div>
          </div>

          {/* Severity Pills + AI Auto-Diagnose Trigger */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-semibold mr-1" style={{ color: 'var(--ink-secondary)' }}>
                Severity:
              </span>
              {SEVERITY_OPTIONS.map((opt) => {
                const active = severity === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    onClick={() => setSeverity(opt.value)}
                    className="px-2.5 py-1 rounded-lg text-xs font-semibold transition-all cursor-pointer"
                    style={
                      active
                        ? {
                            backgroundColor: opt.tone.bg,
                            border: `1px solid ${opt.tone.border}`,
                            color: opt.tone.color,
                          }
                        : {
                            backgroundColor: 'transparent',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--ink-muted)',
                          }
                    }
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleAiDiagnose}
              disabled={diagnosing}
              className="px-3 py-1.5 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
              style={{
                backgroundColor: 'var(--accent-soft)',
                border: '1px solid var(--border-accent)',
                color: 'var(--accent)',
              }}
              title="Use AI to inspect the selected lines and draft root cause & suggested fix"
            >
              {diagnosing ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              <span>{diagnosing ? 'Diagnosing...' : 'AI Auto-Diagnose'}</span>
            </button>
          </div>

          {/* Error / Bug Details Textarea */}
          <div className="space-y-1">
            <label className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
              Error Details / Stack Trace / Bug Description
            </label>
            <textarea
              rows={5}
              required
              value={errorDescription}
              onChange={(e) => setErrorDescription(e.target.value)}
              placeholder="Paste the error message, stack trace, or describe what's wrong in this file — or click AI Auto-Diagnose above to draft it from the code..."
              className="w-full px-3 py-2.5 rounded-xl text-xs leading-relaxed focus:outline-none"
              style={{
                backgroundColor: 'var(--bg-surface-2)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            />
          </div>

          {/* Attached Code Snippet Preview */}
          {codeSnippet && (
            <div
              className="rounded-xl overflow-hidden"
              style={{
                backgroundColor: 'var(--bg-surface-2)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <button
                type="button"
                onClick={() => setShowSnippet((v) => !v)}
                className="w-full px-3 py-2 flex items-center justify-between text-xs font-semibold cursor-pointer"
                style={{ color: 'var(--ink-secondary)' }}
              >
                <span className="inline-flex items-center gap-1.5">
                  {showSnippet ? (
                    <ChevronDown className="w-3.5 h-3.5" />
                  ) : (
                    <ChevronRight className="w-3.5 h-3.5" />
                  )}
                  <span>
                    Attached Code Context{' '}
                    {parsedStartLine
                      ? `(L${parsedStartLine}${parsedEndLine && parsedEndLine !== parsedStartLine ? `–L${parsedEndLine}` : ''})`
                      : '(top excerpt)'}
                  </span>
                </span>
                <span className="font-mono-tech text-[10.5px]" style={{ color: 'var(--ink-muted)' }}>
                  {context.language}
                </span>
              </button>
              {showSnippet && (
                <pre
                  className="px-3 pb-3 pt-1 font-mono-tech text-[11px] max-h-36 overflow-auto whitespace-pre"
                  style={{
                    color: 'var(--ink-primary)',
                    borderTop: '1px solid var(--border-subtle)',
                  }}
                >
                  {codeSnippet}
                </pre>
              )}
            </div>
          )}

          {/* Optional Mapped MCP Payload Inspector / Editor */}
          {showPayloadEditor && (
            <div
              className="rounded-xl p-3 space-y-2"
              style={{
                backgroundColor: 'var(--bg-surface-2)',
                border: '1px solid var(--border-subtle)',
              }}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold inline-flex items-center gap-1.5">
                  <Wrench className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
                  <span>Mapped MCP Tool Arguments (JSON)</span>
                </span>
                <label className="inline-flex items-center gap-1.5 text-[11px] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useCustomPayload}
                    onChange={(e) => setUseCustomPayload(e.target.checked)}
                  />
                  <span style={{ color: 'var(--ink-secondary)' }}>Send edited JSON as-is</span>
                </label>
              </div>
              <textarea
                rows={7}
                value={customPayloadJson}
                onChange={(e) => {
                  setCustomPayloadJson(e.target.value);
                  setUseCustomPayload(true);
                }}
                className="w-full p-2.5 rounded-lg font-mono-tech text-[11px] focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </div>
          )}

          {/* Error Banner */}
          {formError && (
            <div
              className="flex items-start gap-2 px-3.5 py-2.5 rounded-xl text-xs"
              style={{
                backgroundColor: 'var(--danger-soft)',
                border: '1px solid var(--danger-border)',
                color: 'var(--danger)',
              }}
            >
              <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{formError}</span>
            </div>
          )}

          {/* Dispatch Result Card */}
          {result && (
            <div
              className="rounded-xl p-3.5 space-y-2 text-xs"
              style={{
                backgroundColor: result.is_error ? 'var(--danger-soft)' : 'var(--success-soft)',
                border: `1px solid ${result.is_error ? 'var(--danger-border)' : 'var(--border-subtle)'}`,
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span
                  className="font-semibold inline-flex items-center gap-1.5"
                  style={{ color: result.is_error ? 'var(--danger)' : 'var(--success)' }}
                >
                  {result.is_error ? (
                    <AlertCircle className="w-4 h-4" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4" />
                  )}
                  <span>
                    {result.is_error
                      ? `${result.server_name} returned an error`
                      : `Sent to ${result.server_name} via ${result.tool_name}`}
                  </span>
                </span>
                <span className="font-mono-tech text-[10.5px]" style={{ color: 'var(--ink-muted)' }}>
                  {Math.round(result.duration_ms)} ms
                </span>
              </div>

              {result.content && (
                <pre
                  className="p-2.5 rounded-lg font-mono-tech text-[11px] max-h-40 overflow-auto whitespace-pre-wrap"
                  style={{
                    backgroundColor: 'var(--bg-surface)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  {result.content}
                </pre>
              )}

              {result.source_url && (
                <a
                  href={result.source_url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 font-semibold hover:underline"
                  style={{ color: 'var(--accent)' }}
                >
                  <span>Open in {result.server_name}</span>
                  <ExternalLink className="w-3.5 h-3.5" />
                </a>
              )}
            </div>
          )}

          {/* Modal Footer */}
          <div
            className="pt-3 flex flex-wrap items-center justify-between gap-2"
            style={{ borderTop: '1px solid var(--border-subtle)' }}
          >
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handlePreviewPayload}
                disabled={previewing}
                className="px-3 py-2 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {previewing ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Wrench className="w-3.5 h-3.5" />
                )}
                <span>Preview MCP Payload</span>
              </button>

              <button
                type="button"
                onClick={handleCopyPayload}
                className="px-3 py-2 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                {copiedPayload ? (
                  <Check className="w-3.5 h-3.5" style={{ color: 'var(--success)' }} />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>{copiedPayload ? 'Copied' : 'Copy JSON'}</span>
              </button>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-3.5 py-2 rounded-xl text-xs font-medium cursor-pointer"
                style={{ color: 'var(--ink-secondary)' }}
              >
                Close
              </button>
              <button
                type="submit"
                disabled={sending || !activeServer}
                className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-opacity hover:opacity-92 disabled:opacity-45 cursor-pointer"
                style={{ backgroundColor: 'var(--danger)', color: '#ffffff' }}
              >
                {sending ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Send className="w-3.5 h-3.5" />
                )}
                <span>{sending ? 'Sending...' : `Send to ${targetDisplayName}`}</span>
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
