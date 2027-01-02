import { useEffect, useId, useRef, useState } from 'react';
import { Check, Code2, Copy, Download, Eye, GitFork } from 'lucide-react';
import mermaid from 'mermaid';

let mermaidInitializedTheme: string | null = null;

function ensureMermaidInit(isDark: boolean) {
  const themeKey = isDark ? 'dark' : 'default';
  if (mermaidInitializedTheme === themeKey) return;
  mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'strict',
    theme: isDark ? 'dark' : 'neutral',
    fontFamily: 'Inter, system-ui, -apple-system, sans-serif',
    flowchart: {
      useMaxWidth: true,
      curve: 'basis',
    },
  });
  mermaidInitializedTheme = themeKey;
}

interface MermaidDiagramProps {
  code: string;
  title?: string;
}

export function MermaidDiagram({ code, title = 'Visual Diagram' }: MermaidDiagramProps) {
  const rawId = useId();
  const safeId = `mmd-${rawId.replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const containerRef = useRef<HTMLDivElement | null>(null);

  const [svgMarkup, setSvgMarkup] = useState<string | null>(null);
  const [renderError, setRenderError] = useState<string | null>(null);
  const [showCode, setShowCode] = useState(false);
  const [copied, setCopied] = useState(false);

  const cleanedCode = code
    .trim()
    .replace(/^```(?:mermaid)?\s*/i, '')
    .replace(/```\s*$/, '')
    .trim();

  useEffect(() => {
    let cancelled = false;
    if (!cleanedCode) return;

    const timer = window.setTimeout(async () => {
      try {
        const isDark =
          typeof document !== 'undefined' &&
          (document.documentElement.classList.contains('dark') ||
            document.documentElement.getAttribute('data-theme') === 'dark');
        ensureMermaidInit(isDark);
        const { svg } = await mermaid.render(`${safeId}-${Date.now()}`, cleanedCode);
        if (!cancelled) {
          setSvgMarkup(svg);
          setRenderError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setRenderError(err instanceof Error ? err.message : 'Unable to render diagram');
        }
      }
    }, 120);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [cleanedCode, safeId]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(cleanedCode);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleDownloadSvg = () => {
    if (!svgMarkup) return;
    const blob = new Blob([svgMarkup], { type: 'image/svg+xml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${title.toLowerCase().replace(/[^a-z0-9]+/g, '_') || 'diagram'}.svg`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div
      className="my-3 rounded-xl overflow-hidden"
      data-mermaid-diagram="true"
      style={{
        backgroundColor: 'var(--bg-surface)',
        border: '1px solid var(--border-subtle)',
      }}
    >
      {/* Diagram Toolbar */}
      <div
        className="px-3.5 py-2 flex items-center justify-between gap-2 text-xs"
        data-export-hide="true"
        style={{
          backgroundColor: 'var(--bg-surface-2)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <span
          className="inline-flex items-center gap-1.5 font-semibold"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <GitFork className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
          <span>{title}</span>
        </span>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setShowCode((v) => !v)}
            className="px-2 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer transition-opacity hover:opacity-80"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
          >
            {showCode ? <Eye className="w-3 h-3" /> : <Code2 className="w-3 h-3" />}
            <span>{showCode ? 'Diagram' : 'Code'}</span>
          </button>

          <button
            type="button"
            onClick={handleCopy}
            className="px-2 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer transition-opacity hover:opacity-80"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
            title="Copy Mermaid source"
          >
            {copied ? (
              <Check className="w-3 h-3" style={{ color: 'var(--success)' }} />
            ) : (
              <Copy className="w-3 h-3" />
            )}
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>

          {svgMarkup && (
            <button
              type="button"
              onClick={handleDownloadSvg}
              className="px-2 py-1 rounded-md text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer transition-opacity hover:opacity-80"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-secondary)',
              }}
              title="Download diagram as SVG"
            >
              <Download className="w-3 h-3" />
              <span>SVG</span>
            </button>
          )}
        </div>
      </div>

      {/* Rendered SVG OR Code Fallback */}
      {showCode || (renderError && !svgMarkup) ? (
        <pre
          className="p-3.5 overflow-x-auto font-mono-tech text-[12px] leading-relaxed"
          style={{ color: 'var(--ink-primary)' }}
        >
          {cleanedCode}
        </pre>
      ) : svgMarkup ? (
        <div
          ref={containerRef}
          className="p-4 overflow-x-auto flex justify-center mermaid-svg-host"
          // Mermaid renders sanitized SVG under securityLevel='strict'
          dangerouslySetInnerHTML={{ __html: svgMarkup }}
        />
      ) : (
        <div
          className="px-4 py-6 text-xs text-center"
          style={{ color: 'var(--ink-muted)' }}
        >
          Rendering visual diagram...
        </div>
      )}
    </div>
  );
}
