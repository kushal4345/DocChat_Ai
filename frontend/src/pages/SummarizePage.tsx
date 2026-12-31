import { useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  BookOpen,
  Check,
  Compass,
  Copy,
  Download,
  FileText,
  FolderUp,
  ListChecks,
  Loader2,
  Sparkles,
} from 'lucide-react';
import { api } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';
import type { SummarizationMode, SummarizeResponse } from '../types/rag';

const SUMMARY_STYLES: Array<{
  id: SummarizationMode;
  title: string;
  desc: string;
  icon: typeof ListChecks;
}> = [
  {
    id: 'map_reduce',
    title: 'Executive Brief',
    desc: 'High-level overview with key takeaways across the entire document.',
    icon: ListChecks,
  },
  {
    id: 'refine',
    title: 'Detailed Walkthrough',
    desc: 'Cohesive narrative synthesis that preserves section-to-section flow.',
    icon: BookOpen,
  },
  {
    id: 'query_focused',
    title: 'Topic Summary',
    desc: 'Focused summary highlighting only passages relevant to a specific topic.',
    icon: Compass,
  },
];

const LENGTH_OPTIONS = [
  { label: 'Short', words: 300 },
  { label: 'Standard', words: 600 },
  { label: 'Detailed', words: 1100 },
];

export function SummarizePage() {
  const [searchParams] = useSearchParams();
  const { documents } = useWorkspace();

  const initialDoc = searchParams.get('doc') || documents[0]?.doc_id || '';
  const [docId, setDocId] = useState(initialDoc);
  const [mode, setMode] = useState<SummarizationMode>('map_reduce');
  const [maxWords, setMaxWords] = useState(600);
  const [focusQuery, setFocusQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SummarizeResponse | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const paramDoc = searchParams.get('doc');
    if (paramDoc && documents.some((d) => d.doc_id === paramDoc)) {
      setDocId(paramDoc);
    } else if (!docId && documents.length > 0) {
      setDocId(documents[0].doc_id);
    }
  }, [searchParams, documents, docId]);

  const effectiveDocId = docId || documents[0]?.doc_id || '';

  const handleGenerate = async () => {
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
      setError(err instanceof Error ? err.message : 'Unable to generate summary.');
    } finally {
      setLoading(false);
    }
  };

  const handleCopy = async () => {
    if (!result) return;
    try {
      await navigator.clipboard.writeText(result.markdown_report);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleDownload = () => {
    if (!result) return;
    const blob = new Blob([result.markdown_report], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${result.document_name}_summary.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex-1 overflow-y-auto px-5 md:px-10 py-8">
      <div className="max-w-4xl mx-auto space-y-6 animate-fade-up">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight">Summaries</h1>
          <p className="text-sm mt-1" style={{ color: 'var(--ink-secondary)' }}>
            Generate structured executive briefs and section breakdowns for long documents.
          </p>
        </div>

        {documents.length === 0 ? (
          <div className="surface-card rounded-2xl p-10 text-center space-y-3">
            <FileText className="w-8 h-8 mx-auto" style={{ color: 'var(--ink-faint)' }} />
            <h2 className="text-base font-semibold">No documents available yet</h2>
            <p className="text-sm max-w-sm mx-auto" style={{ color: 'var(--ink-secondary)' }}>
              Upload a PDF, Word file, or Markdown document first to create a summary.
            </p>
            <div className="pt-2">
              <Link
                to="/documents"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-semibold"
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
              >
                <FolderUp className="w-4 h-4" />
                Go to Documents
              </Link>
            </div>
          </div>
        ) : (
          <div className="surface-card rounded-2xl p-6 space-y-5">
            {/* Style Cards */}
            <div className="space-y-2">
              <span className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                Summary style
              </span>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {SUMMARY_STYLES.map(({ id, title, desc, icon: Icon }) => {
                  const active = mode === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setMode(id)}
                      className="p-4 rounded-xl text-left transition-all cursor-pointer"
                      style={{
                        backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-surface-2)',
                        border: `1.5px solid ${active ? 'var(--accent)' : 'var(--border-subtle)'}`,
                      }}
                    >
                      <Icon
                        className="w-4 h-4 mb-2.5"
                        style={{ color: active ? 'var(--accent)' : 'var(--ink-muted)' }}
                      />
                      <div className="text-sm font-semibold">{title}</div>
                      <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        {desc}
                      </p>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Document & Length Row */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <label className="md:col-span-2 space-y-1.5">
                <span className="block text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                  Document
                </span>
                <select
                  value={effectiveDocId}
                  onChange={(e) => setDocId(e.target.value)}
                  className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none cursor-pointer"
                  style={{
                    backgroundColor: 'var(--bg-input)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                >
                  {documents.map((d) => (
                    <option key={d.doc_id} value={d.doc_id}>
                      {d.filename} ({d.page_count} {d.page_count === 1 ? 'section' : 'sections'})
                    </option>
                  ))}
                </select>
              </label>

              <div className="space-y-1.5">
                <span className="block text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                  Length
                </span>
                <div
                  className="grid grid-cols-3 p-1 rounded-xl"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                  }}
                >
                  {LENGTH_OPTIONS.map((opt) => {
                    const active = maxWords === opt.words;
                    return (
                      <button
                        key={opt.label}
                        type="button"
                        onClick={() => setMaxWords(opt.words)}
                        className="py-1.5 rounded-lg text-xs font-semibold transition-colors cursor-pointer"
                        style={
                          active
                            ? {
                                backgroundColor: 'var(--bg-surface)',
                                color: 'var(--accent)',
                                boxShadow: 'var(--shadow-sm)',
                              }
                            : { color: 'var(--ink-secondary)' }
                        }
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Optional Topic Input */}
            <label className="block space-y-1.5">
              <span className="block text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                Focus topic {mode === 'query_focused' ? '(recommended)' : '(optional)'}
              </span>
              <input
                type="text"
                value={focusQuery}
                onChange={(e) => setFocusQuery(e.target.value)}
                placeholder="e.g., Key risks, financial projections, or timeline milestones"
                className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-input)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </label>

            {error && (
              <div
                className="flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-xs"
                style={{
                  backgroundColor: 'var(--danger-soft)',
                  border: '1px solid var(--danger-border)',
                  color: 'var(--danger)',
                }}
              >
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <div className="flex justify-end">
              <button
                type="button"
                disabled={!effectiveDocId || loading}
                onClick={handleGenerate}
                className="px-5 py-2.5 rounded-xl text-sm font-semibold inline-flex items-center gap-2 transition-opacity disabled:opacity-40 cursor-pointer"
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
              >
                {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Sparkles className="w-4 h-4" />}
                {loading ? 'Generating summary...' : 'Generate Summary'}
              </button>
            </div>
          </div>
        )}

        {/* Summary Output */}
        {result && (
          <div className="space-y-5 animate-fade-up">
            <article className="surface-card rounded-2xl p-6 md:p-7 space-y-5">
              <div
                className="flex flex-wrap items-center justify-between gap-3 pb-4"
                style={{ borderBottom: '1px solid var(--border-subtle)' }}
              >
                <div>
                  <p className="text-xs font-medium" style={{ color: 'var(--accent)' }}>
                    {result.document_name}
                  </p>
                  <h2 className="font-display text-xl font-bold mt-0.5">Executive Summary</h2>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleCopy}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  >
                    {copied ? (
                      <>
                        <Check className="w-3.5 h-3.5" style={{ color: 'var(--success)' }} />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={handleDownload}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  >
                    <Download className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
                    Export .md
                  </button>
                </div>
              </div>

              <p className="text-sm leading-[1.78] whitespace-pre-wrap" style={{ color: 'var(--ink-primary)' }}>
                {result.executive_summary}
              </p>

              {result.key_takeaways.length > 0 && (
                <div className="pt-4 space-y-3" style={{ borderTop: '1px solid var(--border-subtle)' }}>
                  <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--ink-muted)' }}>
                    Key Takeaways
                  </h3>
                  <ul className="space-y-2">
                    {result.key_takeaways.map((item, idx) => (
                      <li key={idx} className="flex items-start gap-2.5 text-sm leading-relaxed">
                        <span
                          className="font-mono-tech text-[11px] font-semibold px-1.5 py-0.5 rounded mt-0.5 shrink-0"
                          style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
                        >
                          {idx + 1}
                        </span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </article>

            {result.section_summaries.length > 0 && (
              <div className="space-y-3">
                <h3 className="text-xs font-semibold uppercase tracking-wider" style={{ color: 'var(--ink-muted)' }}>
                  Section Breakdown
                </h3>
                <div className="space-y-3">
                  {result.section_summaries.map((sec, idx) => (
                    <div key={idx} className="surface-card rounded-2xl p-5 space-y-2">
                      <div className="flex items-center justify-between gap-2">
                        <h4 className="text-sm font-bold">{sec.section_title}</h4>
                        <span
                          className="font-mono-tech text-[11px] font-medium px-2 py-0.5 rounded-md shrink-0"
                          style={{
                            backgroundColor: 'var(--bg-surface-2)',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--ink-secondary)',
                          }}
                        >
                          {sec.page_range}
                        </span>
                      </div>
                      <p className="text-xs leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        {sec.summary}
                      </p>
                      {sec.key_points.length > 0 && (
                        <ul className="pt-1 space-y-1">
                          {sec.key_points.map((pt, j) => (
                            <li key={j} className="text-xs flex gap-2" style={{ color: 'var(--ink-muted)' }}>
                              <span style={{ color: 'var(--accent)' }}>•</span>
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
        )}
      </div>
    </div>
  );
}
