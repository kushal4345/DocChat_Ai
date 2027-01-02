import { useState, type ReactNode } from 'react';
import { Check, Copy } from 'lucide-react';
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

function renderInline(
  line: string,
  citations: Citation[],
  onClickCitation?: (index: number) => void,
): ReactNode[] {
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^)]+\))/g;
  const parts = line.split(tokenRegex);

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
            onClick={() => onClickCitation(num)}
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

    const linkMatch = /^\[([^\]]+)\]\((https?:\/\/[^)]+)\)$/.exec(part);
    if (linkMatch) {
      return (
        <a
          key={idx}
          href={linkMatch[2]}
          target="_blank"
          rel="noopener noreferrer"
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

    // Fenced code block (including ```mermaid diagrams!)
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
      } else {
        elements.push(<CodeBlock key={`code-${i}`} language={lang} code={codeBody} />);
      }
      i = j;
      continue;
    }

    if (!trimmed) {
      elements.push(<div key={`sp-${i}`} className="h-1.5" />);
      continue;
    }

    // Horizontal rule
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

    // Markdown Table block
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

    // Blockquote / Callout
    if (trimmed.startsWith('> ')) {
      elements.push(
        <blockquote
          key={`bq-${i}`}
          className="my-2 pl-3.5 py-1.5 rounded-r-lg text-[13.5px] leading-relaxed"
          style={{
            borderLeft: '3px solid var(--accent)',
            backgroundColor: 'var(--accent-soft)',
            color: 'var(--ink-primary)',
          }}
        >
          {renderInline(trimmed.slice(2), citations, onClickCitation)}
        </blockquote>,
      );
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
