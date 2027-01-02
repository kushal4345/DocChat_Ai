import { useMemo, useState, type ReactNode } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Download,
  Eye,
  HelpCircle,
  Info,
  Lightbulb,
  Maximize2,
  RotateCcw,
  Sparkles,
  X,
  XCircle,
} from 'lucide-react';
import type { Citation } from '../types/rag';
import { MermaidDiagram } from './MermaidDiagram';

function CodeBlock({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div
      className="my-3 rounded-xl overflow-hidden"
      onClick={(e) => e.stopPropagation()}
      style={{
        backgroundColor: 'var(--bg-surface-2)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      <div
        className="px-3.5 py-1.5 flex items-center justify-between text-[11px]"
        data-export-hide="true"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
          color: 'var(--ink-muted)',
        }}
      >
        <span className="font-mono-tech font-semibold uppercase tracking-wide">
          {language || 'code'}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 font-medium cursor-pointer hover:opacity-80"
          style={{ color: 'var(--ink-secondary)' }}
        >
          {copied ? (
            <Check className="w-3 h-3" style={{ color: 'var(--success)' }} />
          ) : (
            <Copy className="w-3 h-3" />
          )}
          <span>{copied ? 'Copied' : 'Copy'}</span>
        </button>
      </div>
      <pre
        className="p-3.5 overflow-x-auto font-mono-tech text-[12.5px] leading-relaxed"
        style={{ color: 'var(--ink-primary)' }}
      >
        {code}
      </pre>
    </div>
  );
}

function sanitizeClientSvg(raw: string): string | null {
  const match = /<svg\b[^>]*>[\s\S]*?<\/svg>/i.exec(raw);
  if (!match) return null;
  return match[0]
    .replace(/<\s*(?:script|foreignObject|iframe|object|embed)\b[^>]*>[\s\S]*?<\s*\/\s*(?:script|foreignObject|iframe|object|embed)\s*>/gi, '')
    .replace(/<\s*(?:script|foreignObject|iframe|object|embed)\b[^>]*\/\s*>/gi, '')
    .replace(/\s+on[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/(?:href|xlink:href)\s*=\s*["']\s*javascript:[^"']*["']/gi, '');
}

function SvgVisualCard({ rawSvg }: { rawSvg: string }) {
  const [showCode, setShowCode] = useState(false);
  const safeSvg = useMemo(() => sanitizeClientSvg(rawSvg), [rawSvg]);

  if (!safeSvg) {
    return <CodeBlock language="svg" code={rawSvg} />;
  }

  const handleDownloadSvg = () => {
    const blob = new Blob([safeSvg], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'docchat_visual_explainer.svg';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="my-3.5 rounded-2xl overflow-hidden"
      onClick={(e) => e.stopPropagation()}
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
        boxShadow: 'var(--shadow-sm)',
      }}
    >
      <div
        className="px-3.5 py-2 flex items-center justify-between gap-2 text-xs"
        data-export-hide="true"
        style={{
          backgroundColor: 'var(--bg-surface-2)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="flex items-center gap-2 font-medium" style={{ color: 'var(--ink-secondary)' }}>
          <Sparkles className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
          <span>Visual Concept Graphic</span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowCode((v) => !v)}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {showCode ? <Eye className="w-3 h-3" /> : <Code2 className="w-3 h-3" />}
            <span>{showCode ? 'Visual' : 'SVG'}</span>
          </button>
          <button
            type="button"
            onClick={handleDownloadSvg}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            <Download className="w-3 h-3" />
            <span>SVG</span>
          </button>
        </div>
      </div>

      {showCode ? (
        <pre
          className="p-3.5 overflow-x-auto font-mono-tech text-xs leading-relaxed"
          style={{ color: 'var(--ink-secondary)' }}
        >
          {safeSvg}
        </pre>
      ) : (
        <div
          className="p-3 md:p-4 overflow-x-auto flex justify-center [&>svg]:max-w-full [&>svg]:h-auto"
          dangerouslySetInnerHTML={{ __html: safeSvg }}
        />
      )}
    </div>
  );
}

function GeneratedImageCard({ src, alt }: { src: string; alt: string }) {
  const [zoomed, setZoomed] = useState(false);

  const isSafeSrc =
    src.startsWith('/api/v1/media/generated/') ||
    src.startsWith('https://') ||
    src.startsWith('http://') ||
    src.startsWith('data:image/');

  if (!isSafeSrc) return null;

  const handleDownload = () => {
    const a = document.createElement('a');
    a.href = src;
    a.download = `${(alt || 'docchat_illustration').replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 48)}.png`;
    a.click();
  };

  return (
    <>
      <figure
        className="my-3.5 rounded-2xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
        style={{
          backgroundColor: 'var(--bg-surface)',
          border: '1px solid var(--border-subtle)',
          boxShadow: 'var(--shadow-sm)',
        }}
      >
        <div
          className="px-3.5 py-2 flex items-center justify-between gap-2 text-xs"
          data-export-hide="true"
          style={{
            backgroundColor: 'var(--bg-surface-2)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <span className="inline-flex items-center gap-1.5 font-medium truncate" style={{ color: 'var(--ink-secondary)' }}>
            <Sparkles className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
            <span className="truncate">{alt || 'AI Generated Illustration'}</span>
          </span>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={() => setZoomed(true)}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
              title="Expand image"
            >
              <Maximize2 className="w-3 h-3" />
              <span>Zoom</span>
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
              title="Download PNG"
            >
              <Download className="w-3 h-3" />
              <span>PNG</span>
            </button>
          </div>
        </div>
        <div className="p-2.5 flex justify-center" style={{ backgroundColor: 'var(--bg-surface-2)' }}>
          <img
            src={src}
            alt={alt || 'Generated visual explanation'}
            onClick={() => setZoomed(true)}
            className="max-h-[460px] w-auto max-w-full rounded-xl object-contain cursor-zoom-in"
          />
        </div>
        {alt && (
          <figcaption
            className="px-4 py-2 text-xs text-center"
            style={{ color: 'var(--ink-muted)', borderTop: '1px solid var(--border-subtle)' }}
          >
            {alt}
          </figcaption>
        )}
      </figure>

      {zoomed && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm"
          onClick={(e) => {
            e.stopPropagation();
            setZoomed(false);
          }}
        >
          <div
            className="relative max-w-5xl max-h-[90vh] flex flex-col items-center gap-3"
            onClick={(e) => e.stopPropagation()}
          >
            <button
              type="button"
              onClick={() => setZoomed(false)}
              className="absolute -top-3 -right-3 w-8 h-8 rounded-full flex items-center justify-center bg-black/85 text-white border border-white/20 cursor-pointer"
              aria-label="Close image preview"
            >
              <X className="w-4 h-4" />
            </button>
            <img
              src={src}
              alt={alt}
              className="max-h-[82vh] max-w-full rounded-2xl object-contain shadow-2xl"
            />
            {alt && <p className="text-xs text-white/85 text-center max-w-2xl">{alt}</p>}
          </div>
        </div>
      )}
    </>
  );
}

interface QuizQuestion {
  question: string;
  options: string[];
  answer_index: number;
  explanation?: string;
}

interface QuizPayload {
  title?: string;
  questions: QuizQuestion[];
}

function tryParseQuiz(raw: string): QuizPayload | null {
  try {
    const cleaned = raw.trim().replace(/,\s*([}\]])/g, '$1');
    const parsed = JSON.parse(cleaned) as Partial<QuizPayload>;
    if (!parsed || !Array.isArray(parsed.questions) || parsed.questions.length === 0) {
      return null;
    }
    const validQuestions = parsed.questions.filter(
      (q): q is QuizQuestion =>
        Boolean(q) &&
        typeof q.question === 'string' &&
        Array.isArray(q.options) &&
        q.options.length >= 2 &&
        typeof q.answer_index === 'number',
    );
    if (validQuestions.length === 0) return null;
    return { title: parsed.title || 'Interactive Knowledge Check', questions: validQuestions };
  } catch {
    return null;
  }
}

function QuizWidget({
  quiz,
  citations,
  onClickCitation,
}: {
  quiz: QuizPayload;
  citations: Citation[];
  onClickCitation?: (index: number) => void;
}) {
  const [selected, setSelected] = useState<Record<number, number>>({});
  const [revealedAll, setRevealedAll] = useState(false);

  const answeredCount = Object.keys(selected).length;
  const correctCount = quiz.questions.reduce(
    (acc, q, idx) => acc + (selected[idx] === q.answer_index ? 1 : 0),
    0,
  );

  const optionLetters = ['A', 'B', 'C', 'D', 'E', 'F'];

  return (
    <div
      className="my-4 rounded-2xl overflow-hidden"
      onClick={(e) => e.stopPropagation()}
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-accent)',
        boxShadow: 'var(--shadow-card)',
      }}
    >
      <div
        className="px-4 py-3 flex flex-wrap items-center justify-between gap-2"
        style={{
          backgroundColor: 'var(--accent-soft)',
          borderBottom: '1px solid var(--border-accent)',
        }}
      >
        <div className="flex items-center gap-2">
          <HelpCircle className="w-4 h-4 shrink-0" style={{ color: 'var(--accent)' }} />
          <div>
            <div className="text-[10px] font-bold uppercase tracking-widest" style={{ color: 'var(--accent)' }}>
              Interactive Quiz
            </div>
            <div className="font-display text-sm font-bold" style={{ color: 'var(--ink-primary)' }}>
              {quiz.title}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2" data-export-hide="true">
          <span
            className="font-mono-tech text-xs font-semibold px-2.5 py-1 rounded-lg"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            {correctCount}/{quiz.questions.length} Correct
          </span>
          <button
            type="button"
            onClick={() => setRevealedAll((v) => !v)}
            className="px-2.5 py-1 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {revealedAll ? 'Hide Key' : 'Show Key'}
          </button>
          {answeredCount > 0 && (
            <button
              type="button"
              onClick={() => {
                setSelected({});
                setRevealedAll(false);
              }}
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-medium cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
              title="Reset quiz"
            >
              <RotateCcw className="w-3 h-3" />
              Reset
            </button>
          )}
        </div>
      </div>

      <div className="p-4 space-y-5">
        {quiz.questions.map((q, qIdx) => {
          const picked = selected[qIdx];
          const isAnswered = picked !== undefined || revealedAll;

          return (
            <div key={qIdx} className="space-y-2.5">
              <div className="flex items-start gap-2.5">
                <span
                  className="font-mono-tech text-[11px] font-bold px-2 py-0.5 rounded-md mt-0.5 shrink-0"
                  style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
                >
                  Q{qIdx + 1}
                </span>
                <p className="text-sm font-semibold leading-snug" style={{ color: 'var(--ink-primary)' }}>
                  {renderInline(q.question, citations, onClickCitation)}
                </p>
              </div>

              <div className="grid grid-cols-1 gap-2 pl-0 sm:pl-9">
                {q.options.map((opt, oIdx) => {
                  const isCorrectOpt = oIdx === q.answer_index;
                  const isPicked = picked === oIdx;
                  let borderColor = 'var(--border-subtle)';
                  let bgColor = 'var(--bg-surface-2)';
                  let textColor = 'var(--ink-primary)';

                  if (isAnswered) {
                    if (isCorrectOpt) {
                      borderColor = 'var(--success-border)';
                      bgColor = 'var(--success-soft)';
                    } else if (isPicked) {
                      borderColor = 'var(--danger-border)';
                      bgColor = 'var(--danger-soft)';
                    }
                  }

                  return (
                    <button
                      key={oIdx}
                      type="button"
                      onClick={() =>
                        setSelected((prev) => ({
                          ...prev,
                          [qIdx]: oIdx,
                        }))
                      }
                      className="w-full text-left px-3.5 py-2.5 rounded-xl text-xs sm:text-[13px] flex items-center justify-between gap-2.5 transition-all cursor-pointer"
                      style={{
                        backgroundColor: bgColor,
                        border: `1.5px solid ${borderColor}`,
                        color: textColor,
                      }}
                    >
                      <div className="flex items-start gap-2.5 min-w-0">
                        <span
                          className="font-mono-tech text-[11px] font-bold w-5 h-5 rounded-md flex items-center justify-center shrink-0 mt-0.5"
                          style={{
                            backgroundColor: isAnswered && isCorrectOpt
                              ? 'var(--success)'
                              : isAnswered && isPicked
                                ? 'var(--danger)'
                                : 'var(--bg-surface)',
                            color: isAnswered && (isCorrectOpt || isPicked)
                              ? '#ffffff'
                              : 'var(--ink-secondary)',
                            border: isAnswered && (isCorrectOpt || isPicked)
                              ? 'none'
                              : '1px solid var(--border-subtle)',
                          }}
                        >
                          {optionLetters[oIdx] || oIdx + 1}
                        </span>
                        <span className="leading-relaxed">
                          {renderInline(opt, citations, onClickCitation)}
                        </span>
                      </div>

                      {isAnswered && isCorrectOpt && (
                        <CheckCircle2 className="w-4 h-4 shrink-0" style={{ color: 'var(--success)' }} />
                      )}
                      {isAnswered && isPicked && !isCorrectOpt && (
                        <XCircle className="w-4 h-4 shrink-0" style={{ color: 'var(--danger)' }} />
                      )}
                    </button>
                  );
                })}
              </div>

              {isAnswered && q.explanation && (
                <div
                  className="sm:ml-9 rounded-xl px-3.5 py-2.5 text-xs leading-relaxed"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    borderLeft: `3px solid ${picked === q.answer_index || revealedAll ? 'var(--success)' : 'var(--accent)'}`,
                    color: 'var(--ink-secondary)',
                  }}
                >
                  <span className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
                    Explanation:{' '}
                  </span>
                  {renderInline(q.explanation, citations, onClickCitation)}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function DetailsAccordion({
  summaryTitle,
  bodyMarkdown,
  citations,
  onClickCitation,
}: {
  summaryTitle: string;
  bodyMarkdown: string;
  citations: Citation[];
  onClickCitation?: (index: number) => void;
}) {
  const [open, setOpen] = useState(false);

  // Strip raw HTML tags like <b>, <strong>, <em> from summary title cleanly
  const cleanTitle = summaryTitle
    .replace(/<\/?(?:b|strong|i|em|u|span|code|summary)[^>]*>/gi, '')
    .trim();

  return (
    <div
      data-details-accordion="true"
      onClick={(e) => e.stopPropagation()}
      className="my-3 rounded-xl overflow-hidden transition-colors"
      style={{
        backgroundColor: 'var(--bg-surface-2)',
        border: `1px solid ${open ? 'var(--border-accent)' : 'var(--border-subtle)'}`,
      }}
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="w-full px-4 py-3 flex items-center justify-between gap-2 text-left text-xs sm:text-[13.5px] font-semibold cursor-pointer transition-colors"
        style={{
          backgroundColor: open ? 'var(--accent-soft)' : 'transparent',
          color: 'var(--ink-primary)',
        }}
      >
        <span className="inline-flex items-center gap-2 min-w-0">
          {open ? (
            <ChevronDown className="w-4 h-4 shrink-0" style={{ color: 'var(--accent)' }} />
          ) : (
            <ChevronRight className="w-4 h-4 shrink-0" style={{ color: 'var(--accent)' }} />
          )}
          <span className="truncate">{cleanTitle || 'Click to expand'}</span>
        </span>
        <span
          data-export-hide="true"
          className="text-[11px] font-medium px-2 py-0.5 rounded-md shrink-0"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--accent)',
          }}
        >
          {open ? 'Hide' : 'Reveal'}
        </span>
      </button>

      <div
        data-details-body="true"
        className={open ? 'px-4 py-3.5' : 'hidden'}
        style={{
          borderTop: '1px solid var(--border-subtle)',
          backgroundColor: 'var(--bg-surface)',
        }}
      >
        <RichMarkdown
          text={bodyMarkdown}
          citations={citations}
          onClickCitation={onClickCitation}
        />
      </div>
    </div>
  );
}

function stripStrayHtmlTags(text: string): string {
  // Remove stray orphaned block/wrapper tags if an LLM emits broken HTML
  return text.replace(/<\/?(?:details|summary|div|p|span|section|article|hr)[^>]*>/gi, '');
}

function renderInline(
  line: string,
  citations: Citation[],
  onClickCitation?: (index: number) => void,
): ReactNode[] {
  // Normalize common inline HTML tags emitted by LLMs into clean Markdown/tokens first
  const normalized = stripStrayHtmlTags(
    line
      .replace(/<br\s*\/?>/gi, ' · ')
      .replace(/<(?:b|strong)\b[^>]*>([\s\S]*?)<\/(?:b|strong)>/gi, '**$1**')
      .replace(/<(?:i|em)\b[^>]*>([\s\S]*?)<\/(?:i|em)>/gi, '*$1*')
      .replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, '`$1`')
      .replace(/<mark\b[^>]*>([\s\S]*?)<\/mark>/gi, '==$1==')
      .replace(/<u\b[^>]*>([\s\S]*?)<\/u>/gi, '__$1__')
      .replace(/<a\s+[^>]*href=["'](https?:\/\/[^"']+)["'][^>]*>([\s\S]*?)<\/a>/gi, '[$2]($1)'),
  );

  const tokenRegex =
    /(\[\d+\]|!\[[^\]]*\]\([^)]+\)|\[[^\]]+\]\(https?:\/\/[^)]+\)|\*\*[^*]+\*\*|==[^=]+==|__[^_]+__|(?<!\*)\*[^*\n]+\*(?!\*)|`[^`]+`)/g;
  const parts = normalized.split(tokenRegex);

  return parts.map((part, idx) => {
    const citeMatch = /^\[(\d+)\]$/.exec(part);
    if (citeMatch && onClickCitation) {
      const num = Number(citeMatch[1]);
      const cite = citations.find((c) => c.index === num);
      if (cite) {
        const isWeb = cite.source_type === 'web';
        const isMcp = cite.source_type === 'mcp';
        return (
          <button
            key={idx}
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onClickCitation(num);
            }}
            title={
              isWeb || isMcp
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

    const imgMatch = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(part);
    if (imgMatch) {
      return <GeneratedImageCard key={idx} alt={imgMatch[1]} src={imgMatch[2]} />;
    }

    const linkMatch = /^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/.exec(part);
    if (linkMatch) {
      return (
        <a
          key={idx}
          href={linkMatch[2]}
          target="_blank"
          rel="noopener noreferrer"
          onClick={(e) => e.stopPropagation()}
          className="underline font-medium hover:opacity-80"
          style={{ color: 'var(--accent)' }}
        >
          {linkMatch[1]}
        </a>
      );
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
          {part.slice(2, -2)}
        </strong>
      );
    }

    if (part.startsWith('==') && part.endsWith('==') && part.length > 4) {
      return (
        <mark
          key={idx}
          className="px-1 py-0.5 rounded font-medium"
          style={{ backgroundColor: 'var(--warning-soft)', color: 'var(--ink-primary)' }}
        >
          {part.slice(2, -2)}
        </mark>
      );
    }

    if (part.startsWith('__') && part.endsWith('__') && part.length > 4) {
      return (
        <span key={idx} className="underline decoration-dotted underline-offset-4">
          {part.slice(2, -2)}
        </span>
      );
    }

    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) {
      return (
        <em key={idx} className="italic">
          {part.slice(1, -1)}
        </em>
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

const CALLOUT_STYLES = {
  TIP: { label: 'Tip', icon: Lightbulb, accent: 'var(--success)', bg: 'var(--success-soft)', border: 'var(--success-border)' },
  NOTE: { label: 'Note', icon: Info, accent: 'var(--info)', bg: 'var(--info-soft)', border: 'var(--info-border)' },
  IMPORTANT: { label: 'Important', icon: Sparkles, accent: 'var(--accent)', bg: 'var(--accent-soft)', border: 'var(--border-accent)' },
  WARNING: { label: 'Watch Out', icon: AlertTriangle, accent: 'var(--warning)', bg: 'var(--warning-soft)', border: 'var(--warning-border)' },
} as const;

interface RichMarkdownProps {
  text: string;
  citations?: Citation[];
  onClickCitation?: (index: number) => void;
}

export function RichMarkdown({
  text,
  citations = [],
  onClickCitation,
}: RichMarkdownProps) {
  const lines = text.split('\n');
  const elements: ReactNode[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    // 1. Collapsible HTML <details>...</details> block (fixes raw <summary><b>Answer Key</b></summary>!)
    if (/^<details\b/i.test(trimmed)) {
      const blockLines: string[] = [rawLine];
      let j = i;
      if (!/<\/details>/i.test(rawLine)) {
        j = i + 1;
        while (j < lines.length) {
          blockLines.push(lines[j]);
          if (/<\/details>/i.test(lines[j])) break;
          j += 1;
        }
      }
      const joined = blockLines.join('\n');
      const summaryMatch = /<summary\b[^>]*>([\s\S]*?)<\/summary>/i.exec(joined);
      const summaryTitle = summaryMatch ? summaryMatch[1] : 'Click to view details';
      const innerBody = joined
        .replace(/^[\s\S]*?<details\b[^>]*>/i, '')
        .replace(/<summary\b[^>]*>[\s\S]*?<\/summary>/i, '')
        .replace(/<\/details>\s*$/i, '')
        .trim();

      elements.push(
        <DetailsAccordion
          key={`det-${i}`}
          summaryTitle={summaryTitle}
          bodyMarkdown={innerBody || '_No details provided._'}
          citations={citations}
          onClickCitation={onClickCitation}
        />,
      );
      i = j;
      continue;
    }

    // 2. Standalone orphaned <summary>...</summary> when LLM omitted <details>
    const orphanSummary = /^<summary\b[^>]*>([\s\S]*?)<\/summary>$/i.exec(trimmed);
    if (orphanSummary) {
      const bodyLines: string[] = [];
      let j = i + 1;
      while (j < lines.length && !/<\/details>/i.test(lines[j]) && !/^#{1,3}\s+/.test(lines[j].trim())) {
        bodyLines.push(lines[j]);
        j += 1;
      }
      if (j < lines.length && /<\/details>/i.test(lines[j])) {
        j += 1;
      }
      elements.push(
        <DetailsAccordion
          key={`sum-${i}`}
          summaryTitle={orphanSummary[1]}
          bodyMarkdown={bodyLines.join('\n').trim()}
          citations={citations}
          onClickCitation={onClickCitation}
        />,
      );
      i = j - 1;
      continue;
    }

    // Skip standalone closing </details> tag if already handled
    if (/^<\/details>$/i.test(trimmed)) {
      continue;
    }

    // 3. Fenced code block (```mermaid, ```quiz, ```svg, or standard code!)
    if (trimmed.startsWith('```')) {
      const lang = trimmed.slice(3).trim().toLowerCase();
      const codeLines: string[] = [];
      let j = i + 1;
      while (j < lines.length && !lines[j].trim().startsWith('```')) {
        codeLines.push(lines[j]);
        j += 1;
      }
      const codeBody = codeLines.join('\n');
      if (lang === 'mermaid') {
        elements.push(<MermaidDiagram key={`mmd-${i}`} code={codeBody} />);
      } else if (lang === 'quiz') {
        const parsedQuiz = tryParseQuiz(codeBody);
        if (parsedQuiz) {
          elements.push(
            <QuizWidget
              key={`quiz-${i}`}
              quiz={parsedQuiz}
              citations={citations}
              onClickCitation={onClickCitation}
            />,
          );
        } else {
          elements.push(<CodeBlock key={`code-${i}`} language="json" code={codeBody} />);
        }
      } else if (lang === 'svg') {
        elements.push(<SvgVisualCard key={`svg-${i}`} rawSvg={codeBody} />);
      } else {
        elements.push(<CodeBlock key={`code-${i}`} language={lang} code={codeBody} />);
      }
      i = j;
      continue;
    }

    // 4. Standalone Markdown Image line `![Caption](url)`
    const standaloneImg = /^!\[([^\]]*)\]\(([^)]+)\)$/.exec(trimmed);
    if (standaloneImg) {
      elements.push(
        <GeneratedImageCard
          key={`img-${i}`}
          alt={standaloneImg[1]}
          src={standaloneImg[2]}
        />,
      );
      continue;
    }

    if (!trimmed) {
      elements.push(<div key={`sp-${i}`} className="h-1.5" />);
      continue;
    }

    // 5. Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      elements.push(
        <hr
          key={`hr-${i}`}
          className="my-3 border-0 h-px"
          style={{ backgroundColor: 'var(--border-subtle)' }}
        />,
      );
      continue;
    }

    // 6. Markdown Table block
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

    // 7. GitHub-style Callout Alerts (> [!TIP], > [!NOTE], > [!IMPORTANT], > [!WARNING]) & Blockquotes
    if (trimmed.startsWith('>')) {
      const quoteLines: string[] = [];
      let j = i;
      while (j < lines.length && lines[j].trim().startsWith('>')) {
        quoteLines.push(lines[j].trim().replace(/^>\s?/, ''));
        j += 1;
      }
      const alertMatch = /^\[!(TIP|NOTE|IMPORTANT|WARNING)\]\s*(.*)$/i.exec(quoteLines[0] || '');
      if (alertMatch) {
        const kind = alertMatch[1].toUpperCase() as keyof typeof CALLOUT_STYLES;
        const cfg = CALLOUT_STYLES[kind];
        const Icon = cfg.icon;
        const firstRest = alertMatch[2]?.trim();
        const contentLines = [
          ...(firstRest ? [firstRest] : []),
          ...quoteLines.slice(1),
        ];
        elements.push(
          <div
            key={`call-${i}`}
            className="my-3 rounded-xl px-4 py-3 space-y-1 text-[13.5px] leading-relaxed"
            style={{
              backgroundColor: cfg.bg,
              border: `1px solid ${cfg.border}`,
              borderLeft: `3.5px solid ${cfg.accent}`,
              color: 'var(--ink-primary)',
            }}
          >
            <div
              className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider"
              style={{ color: cfg.accent }}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{cfg.label}</span>
            </div>
            {contentLines.map((cl, cIdx) => (
              <p key={cIdx}>{renderInline(cl, citations, onClickCitation)}</p>
            ))}
          </div>,
        );
      } else {
        elements.push(
          <blockquote
            key={`bq-${i}`}
            className="my-2.5 pl-3.5 py-2 rounded-r-xl text-[13.5px] leading-relaxed space-y-1"
            style={{
              borderLeft: '3px solid var(--accent)',
              backgroundColor: 'var(--accent-soft)',
              color: 'var(--ink-primary)',
            }}
          >
            {quoteLines.map((ql, qIdx) => (
              <p key={qIdx}>{renderInline(ql, citations, onClickCitation)}</p>
            ))}
          </blockquote>,
        );
      }
      i = j - 1;
      continue;
    }

    if (trimmed.startsWith('#### ')) {
      elements.push(
        <h5 key={`h5-${i}`} className="font-display text-sm font-bold pt-2">
          {renderInline(trimmed.slice(5), citations, onClickCitation)}
        </h5>,
      );
      continue;
    }

    if (trimmed.startsWith('### ')) {
      elements.push(
        <h4 key={`h4-${i}`} className="font-display text-[15.5px] font-bold pt-2.5">
          {renderInline(trimmed.slice(4), citations, onClickCitation)}
        </h4>,
      );
      continue;
    }

    if (trimmed.startsWith('## ')) {
      elements.push(
        <h3 key={`h3-${i}`} className="font-display text-[17px] font-bold pt-3">
          {renderInline(trimmed.slice(3), citations, onClickCitation)}
        </h3>,
      );
      continue;
    }

    if (trimmed.startsWith('# ')) {
      elements.push(
        <h2 key={`h2-${i}`} className="font-display text-[19px] font-bold pt-3">
          {renderInline(trimmed.slice(2), citations, onClickCitation)}
        </h2>,
      );
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      elements.push(
        <div key={`ul-${i}`} className="flex items-start gap-2.5 pl-1 leading-relaxed">
          <span
            className="w-1.5 h-1.5 rounded-full mt-2.5 shrink-0"
            style={{ backgroundColor: 'var(--accent)' }}
          />
          <div className="flex-1 min-w-0">
            {renderInline(trimmed.replace(/^[-*•]\s+/, ''), citations, onClickCitation)}
          </div>
        </div>,
      );
      continue;
    }

    const numMatch = /^(\d+)\.\s+(.*)$/.exec(trimmed);
    if (numMatch) {
      elements.push(
        <div key={`ol-${i}`} className="flex items-start gap-2.5 pl-1 leading-relaxed">
          <span
            className="font-mono-tech text-xs font-semibold mt-1 shrink-0"
            style={{ color: 'var(--accent)' }}
          >
            {numMatch[1]}.
          </span>
          <div className="flex-1 min-w-0">
            {renderInline(numMatch[2], citations, onClickCitation)}
          </div>
        </div>,
      );
      continue;
    }

    elements.push(
      <p key={`p-${i}`} className="leading-relaxed">
        {renderInline(trimmed, citations, onClickCitation)}
      </p>,
    );
  }

  return <div className="space-y-1.5 text-[14.5px]">{elements}</div>;
}
