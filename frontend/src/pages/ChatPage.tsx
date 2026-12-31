import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUp,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  FileText,
  FolderUp,
  Globe,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import { SourcesPanel } from '../components/SourcesPanel';
import { useAuth } from '../context/AuthContext';
import { useWorkspace } from '../context/WorkspaceContext';
import type { Citation } from '../types/rag';

const STARTER_PROMPTS = [
  'Summarize the key insights across my uploaded documents.',
  'What are the main recommendations or action items mentioned?',
  'Compare the core concepts discussed in these files.',
  'Extract the most important metrics, dates, and definitions.',
];

function getGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return 'Good morning';
  if (hour < 18) return 'Good afternoon';
  return 'Good evening';
}

function renderInline(
  line: string,
  citations: Citation[],
  onClickCitation: (index: number) => void,
): ReactNode[] {
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (match) {
      const num = Number(match[1]);
      const cite = citations.find((c) => c.index === num);
      if (cite) {
        const isWeb = cite.source_type === 'web';
        return (
          <button
            key={idx}
            type="button"
            onClick={() => onClickCitation(num)}
            title={
              isWeb
                ? `${cite.document_name} — ${cite.section_title}`
                : `${cite.document_name} — Page ${cite.page_number}`
            }
            className="inline-flex items-center justify-center mx-0.5 px-1.5 py-[1px] rounded font-mono-tech text-[11px] font-semibold align-baseline transition-opacity hover:opacity-80 cursor-pointer"
            style={
              isWeb
                ? {
                    backgroundColor: 'var(--info-soft)',
                    color: 'var(--info)',
                    border: '1px solid var(--info-border)',
                  }
                : {
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    border: '1px solid var(--border-accent)',
                  }
            }
          >
            [{num}]
          </button>
        );
      }
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={idx}
          className="font-mono-tech text-[12.5px] px-1.5 py-0.5 rounded"
          style={{
            backgroundColor: 'var(--bg-surface-2)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--ink-primary)',
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    return <span key={idx}>{part}</span>;
  });
}

function parseTableRow(line: string): string[] {
  const cleaned = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return cleaned.split('|').map((cell) => cell.trim());
}

function isTableSeparator(line: string): boolean {
  const trimmed = line.trim();
  return /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trimmed);
}

function FormattedAnswer({
  text,
  citations,
  onClickCitation,
}: {
  text: string;
  citations: Citation[];
  onClickCitation: (index: number) => void;
}) {
  const lines = text.split('\n');
  const elements: ReactNode[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      elements.push(<div key={`sp-${i}`} className="h-1" />);
      continue;
    }

    // Markdown Table block: header row + separator row + 1+ body rows
    if (trimmed.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = parseTableRow(trimmed);
      const bodyRows: string[][] = [];
      let j = i + 2;
      while (j < lines.length && lines[j].trim().includes('|') && !isTableSeparator(lines[j])) {
        bodyRows.push(parseTableRow(lines[j]));
        j += 1;
      }
      elements.push(
        <div
          key={`tbl-${i}`}
          className="my-3 overflow-x-auto rounded-xl"
          style={{
            border: '1px solid var(--border-subtle)',
            backgroundColor: 'var(--bg-surface)',
          }}
        >
          <table className="w-full text-left border-collapse text-[13.5px]">
            <thead>
              <tr
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  borderBottom: '1px solid var(--border-subtle)',
                }}
              >
                {headers.map((h, hIdx) => (
                  <th
                    key={hIdx}
                    className="px-3.5 py-2.5 font-semibold whitespace-nowrap"
                    style={{ color: 'var(--ink-primary)' }}
                  >
                    {renderInline(h, citations, onClickCitation)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {bodyRows.map((row, rIdx) => (
                <tr
                  key={rIdx}
                  style={{
                    borderBottom:
                      rIdx < bodyRows.length - 1 ? '1px solid var(--border-subtle)' : 'none',
                  }}
                >
                  {headers.map((_, cIdx) => (
                    <td
                      key={cIdx}
                      className="px-3.5 py-2.5 align-top leading-relaxed"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {renderInline(row[cIdx] ?? '', citations, onClickCitation)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>,
      );
      i = j - 1;
      continue;
    }

    if (trimmed.startsWith('### ')) {
      elements.push(
        <h4 key={`h4-${i}`} className="font-display text-base font-bold pt-2">
          {renderInline(trimmed.slice(4), citations, onClickCitation)}
        </h4>,
      );
      continue;
    }

    if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
      elements.push(
        <h3 key={`h3-${i}`} className="font-display text-lg font-bold pt-2">
          {renderInline(trimmed.replace(/^#{1,2}\s+/, ''), citations, onClickCitation)}
        </h3>,
      );
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      elements.push(
        <div key={`ul-${i}`} className="flex items-start gap-2.5 pl-1">
          <span
            className="mt-[10px] w-1.5 h-1.5 rounded-full shrink-0"
            style={{ backgroundColor: 'var(--accent)' }}
          />
          <p className="flex-1">
            {renderInline(trimmed.replace(/^[-*•]\s+/, ''), citations, onClickCitation)}
          </p>
        </div>,
      );
      continue;
    }

    const orderedMatch = /^(\d+)\.\s+(.*)$/.exec(trimmed);
    if (orderedMatch) {
      elements.push(
        <div key={`ol-${i}`} className="flex items-start gap-2.5 pl-1">
          <span
            className="font-mono-tech text-xs font-semibold mt-[4px] shrink-0"
            style={{ color: 'var(--accent)' }}
          >
            {orderedMatch[1]}.
          </span>
          <p className="flex-1">{renderInline(orderedMatch[2], citations, onClickCitation)}</p>
        </div>,
      );
      continue;
    }

    if (trimmed.startsWith('> ')) {
      elements.push(
        <blockquote
          key={`bq-${i}`}
          className="pl-3.5 py-1 text-[13.5px]"
          style={{
            borderLeft: '2.5px solid var(--accent)',
            color: 'var(--ink-secondary)',
          }}
        >
          {renderInline(trimmed.slice(2), citations, onClickCitation)}
        </blockquote>,
      );
      continue;
    }

    elements.push(<p key={`p-${i}`}>{renderInline(rawLine, citations, onClickCitation)}</p>);
  }

  return (
    <div className="space-y-2.5 text-[14.5px] leading-[1.72]" style={{ color: 'var(--ink-primary)' }}>
      {elements}
    </div>
  );
}

export function ChatPage() {
  const { user } = useAuth();
  const {
    documents,
    selectedDocIds,
    setSelectedDocIds,
    toggleDocScope,
    webSearchEnabled,
    setWebSearchEnabled,
    turns,
    isStreaming,
    activeCitations,
    activeCitationIndex,
    openCitation,
    closeCitations,
    sendMessage,
    startNewChat,
  } = useWorkspace();

  const [input, setInput] = useState('');
  const [scopeOpen, setScopeOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const scopeRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns]);

  useEffect(() => {
    if (!scopeOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (scopeRef.current && !scopeRef.current.contains(e.target as Node)) {
        setScopeOpen(false);
      }
    };
    window.addEventListener('mousedown', onDocClick);
    return () => window.removeEventListener('mousedown', onDocClick);
  }, [scopeOpen]);

  const firstName = user?.full_name.split(' ')[0] || 'there';

  const handleSubmit = (preset?: string) => {
    const q = (preset ?? input).trim();
    if (!q || isStreaming) return;
    setInput('');
    sendMessage(q);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const scopeLabel =
    selectedDocIds.length === 0
      ? documents.length > 0
        ? `All documents (${documents.length})`
        : 'No documents'
      : selectedDocIds.length === 1
        ? documents.find((d) => d.doc_id === selectedDocIds[0])?.filename ?? '1 document'
        : `${selectedDocIds.length} documents selected`;

  return (
    <div className="flex-1 flex min-w-0 h-full">
      <div className="flex-1 flex flex-col min-w-0 h-full">
        {/* Minimal Context Header */}
        <div
          className="h-14 px-5 md:px-8 flex items-center justify-between gap-3 shrink-0"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <h1 className="font-display text-sm font-bold truncate">Chat</h1>
            <span className="text-xs" style={{ color: 'var(--border-strong)' }}>
              /
            </span>

            {/* Clean Document Scope Dropdown */}
            <div className="relative" ref={scopeRef}>
              <button
                type="button"
                onClick={() => setScopeOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors max-w-[240px] cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
                <span className="truncate">{scopeLabel}</span>
                <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-70" />
              </button>

              {scopeOpen && (
                <div
                  className="absolute left-0 mt-1.5 w-72 rounded-xl surface-elevated p-2 z-30 animate-fade-up"
                >
                  <div className="flex items-center justify-between px-2 py-1.5">
                    <span className="text-xs font-semibold">Search Scope</span>
                    {selectedDocIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedDocIds([])}
                        className="text-xs font-medium hover:underline cursor-pointer"
                        style={{ color: 'var(--accent)' }}
                      >
                        Use all
                      </button>
                    )}
                  </div>

                  {documents.length === 0 ? (
                    <div className="px-2 py-3 text-xs space-y-2" style={{ color: 'var(--ink-muted)' }}>
                      <p>No documents uploaded yet.</p>
                      <Link
                        to="/documents"
                        onClick={() => setScopeOpen(false)}
                        className="inline-flex items-center gap-1.5 font-semibold"
                        style={{ color: 'var(--accent)' }}
                      >
                        <FolderUp className="w-3.5 h-3.5" />
                        Go to Documents
                      </Link>
                    </div>
                  ) : (
                    <div className="max-h-56 overflow-y-auto space-y-0.5 mt-1">
                      {documents.map((doc) => {
                        const checked = selectedDocIds.includes(doc.doc_id);
                        return (
                          <button
                            key={doc.doc_id}
                            type="button"
                            onClick={() => toggleDocScope(doc.doc_id)}
                            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs transition-colors cursor-pointer"
                            style={{
                              backgroundColor: checked ? 'var(--accent-soft)' : 'transparent',
                              color: 'var(--ink-primary)',
                            }}
                          >
                            <span
                              className="w-4 h-4 rounded flex items-center justify-center shrink-0"
                              style={
                                checked
                                  ? { backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }
                                  : { border: '1px solid var(--border-strong)' }
                              }
                            >
                              {checked && <Check className="w-3 h-3 stroke-[3]" />}
                            </span>
                            <span className="truncate flex-1 font-medium">{doc.filename}</span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {activeCitations.length > 0 && activeCitationIndex === null && (
              <button
                type="button"
                onClick={() => openCitation(activeCitations, activeCitations[0].index)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--border-accent)',
                }}
              >
                <BookOpen className="w-3.5 h-3.5" />
                Sources ({activeCitations.length})
              </button>
            )}

            {turns.length > 0 && (
              <button
                type="button"
                disabled={isStreaming}
                onClick={startNewChat}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors disabled:opacity-40 cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Clear</span>
              </button>
            )}
          </div>
        </div>

        {/* Scrollable Conversation Area */}
        <div className="flex-1 overflow-y-auto px-5 md:px-10 py-8">
          {turns.length === 0 ? (
            <div className="max-w-2xl mx-auto pt-8 md:pt-14 space-y-8 animate-fade-up">
              <div className="space-y-2.5 text-center">
                <div
                  className="w-11 h-11 rounded-2xl mx-auto flex items-center justify-center mb-4"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    border: '1px solid var(--border-accent)',
                  }}
                >
                  <Sparkles className="w-5 h-5" style={{ color: 'var(--accent)' }} />
                </div>
                <h2 className="font-display text-3xl font-bold tracking-tight">
                  {getGreeting()}, {firstName}
                </h2>
                <p className="text-sm max-w-md mx-auto" style={{ color: 'var(--ink-secondary)' }}>
                  {documents.length > 0
                    ? `Ask anything across your ${documents.length} uploaded ${documents.length === 1 ? 'document' : 'documents'} — every claim includes clickable source citations.`
                    : 'Upload documents to ask grounded questions, or turn on Web Search below to explore live topics.'}
                </p>
              </div>

              {documents.length === 0 ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  <Link
                    to="/documents"
                    className="surface-card rounded-2xl p-5 flex items-start gap-3.5 transition-all hover:-translate-y-0.5"
                  >
                    <div
                      className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                      style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
                    >
                      <FolderUp className="w-5 h-5" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold">Upload documents</h3>
                      <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        Add PDFs, Word docs, or notes to your private workspace library.
                      </p>
                    </div>
                  </Link>

                  <button
                    type="button"
                    onClick={() => setWebSearchEnabled(true)}
                    className="surface-card rounded-2xl p-5 flex items-start gap-3.5 text-left transition-all hover:-translate-y-0.5 cursor-pointer"
                  >
                    <div
                      className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                      style={{ backgroundColor: 'var(--info-soft)', color: 'var(--info)' }}
                    >
                      <Globe className="w-5 h-5" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold">Enable Web Search</h3>
                      <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        Search live public sources with clickable links right inside chat.
                      </p>
                    </div>
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSubmit(prompt)}
                      className="surface-card rounded-xl p-4 text-left text-xs leading-relaxed font-medium transition-all hover:-translate-y-0.5 cursor-pointer"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-6 pb-4">
              {turns.map((turn) => {
                if (turn.role === 'user') {
                  return (
                    <div key={turn.id} className="flex justify-end animate-fade-up">
                      <div
                        className="max-w-xl rounded-2xl rounded-br-sm px-4 py-3 text-sm leading-relaxed"
                        style={{
                          backgroundColor: 'var(--accent)',
                          color: 'var(--accent-ink)',
                        }}
                      >
                        {turn.content}
                      </div>
                    </div>
                  );
                }

                const citations = turn.response?.citations ?? [];

                return (
                  <div key={turn.id} className="surface-card rounded-2xl p-5 md:p-6 space-y-4 animate-fade-up">
                    {turn.content ? (
                      <FormattedAnswer
                        text={turn.content}
                        citations={citations}
                        onClickCitation={(idx) => openCitation(citations, idx)}
                      />
                    ) : (
                      <div
                        className="flex items-center gap-2.5 py-1 text-sm"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        <span
                          className="w-2 h-2 rounded-full animate-soft-pulse"
                          style={{ backgroundColor: 'var(--accent)' }}
                        />
                        <span>{turn.statusLabel || 'Thinking...'}</span>
                      </div>
                    )}

                    {!turn.isStreaming && turn.content && (
                      <div
                        className="pt-3 flex flex-wrap items-center justify-between gap-2"
                        style={{ borderTop: '1px solid var(--border-subtle)' }}
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          {citations.map((c) => {
                            const isWeb = c.source_type === 'web';
                            return (
                              <button
                                key={`${c.chunk_id}-${c.index}`}
                                type="button"
                                onClick={() => openCitation(citations, c.index)}
                                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs transition-colors cursor-pointer"
                                style={
                                  isWeb
                                    ? {
                                        backgroundColor: 'var(--info-soft)',
                                        border: '1px solid var(--info-border)',
                                        color: 'var(--info)',
                                      }
                                    : {
                                        backgroundColor: 'var(--bg-surface-2)',
                                        border: '1px solid var(--border-subtle)',
                                        color: 'var(--ink-primary)',
                                      }
                                }
                              >
                                <span
                                  className="font-mono-tech text-[11px] font-semibold"
                                  style={{ color: isWeb ? 'var(--info)' : 'var(--accent)' }}
                                >
                                  [{c.index}]
                                </span>
                                {isWeb && <Globe className="w-3 h-3 shrink-0" />}
                                <span className="max-w-[140px] truncate font-medium">
                                  {c.document_name}
                                </span>
                                {!isWeb && (
                                  <span style={{ color: 'var(--ink-muted)' }}>p.{c.page_number}</span>
                                )}
                              </button>
                            );
                          })}
                        </div>

                        <button
                          type="button"
                          onClick={() => handleCopy(turn.id, turn.content)}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer ml-auto"
                          style={{ color: 'var(--ink-muted)' }}
                        >
                          {copiedId === turn.id ? (
                            <>
                              <Check className="w-3.5 h-3.5" style={{ color: 'var(--success)' }} />
                              <span style={{ color: 'var(--success)' }}>Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy className="w-3.5 h-3.5" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Clean Floating Composer */}
        <div className="px-5 md:px-10 pb-5 pt-2 shrink-0">
          <div className="max-w-3xl mx-auto surface-elevated rounded-2xl p-2.5 space-y-2">
            <div className="flex items-end gap-2">
              <textarea
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder={
                  webSearchEnabled
                    ? 'Ask about your documents or search the live web...'
                    : 'Ask a question about your documents...'
                }
                className="flex-1 bg-transparent px-3 py-2 text-sm resize-none focus:outline-none max-h-36"
                style={{ color: 'var(--ink-primary)' }}
              />
              <button
                type="button"
                onClick={() => handleSubmit()}
                disabled={!input.trim() || isStreaming}
                className="w-9 h-9 rounded-xl flex items-center justify-center transition-opacity disabled:opacity-35 cursor-pointer shrink-0"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--accent-ink)',
                }}
                aria-label="Send message"
              >
                <ArrowUp className="w-4 h-4" />
              </button>
            </div>

            <div className="flex items-center justify-between px-2 pt-0.5">
              <button
                type="button"
                onClick={() => setWebSearchEnabled(!webSearchEnabled)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                style={
                  webSearchEnabled
                    ? {
                        backgroundColor: 'var(--info-soft)',
                        color: 'var(--info)',
                        border: '1px solid var(--info-border)',
                      }
                    : {
                        backgroundColor: 'var(--bg-surface-2)',
                        color: 'var(--ink-muted)',
                        border: '1px solid var(--border-subtle)',
                      }
                }
              >
                <Globe className="w-3.5 h-3.5" />
                <span>{webSearchEnabled ? 'Web Search: On' : 'Web Search: Off'}</span>
              </button>

              <span className="text-[11px] hidden sm:inline" style={{ color: 'var(--ink-muted)' }}>
                Enter to send · Shift+Enter for new line
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Slide-Over Sources Panel (Opens Only When Clicking a Citation) */}
      {activeCitationIndex !== null && (
        <SourcesPanel
          citations={activeCitations}
          activeIndex={activeCitationIndex}
          onSelect={(idx) => openCitation(activeCitations, idx)}
          onClose={closeCitations}
        />
      )}
    </div>
  );
}
