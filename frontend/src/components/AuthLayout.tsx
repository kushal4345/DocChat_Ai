import type { ReactNode } from 'react';
import { BookOpenCheck, FileText, Lock, Moon, Sun } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { BrandMark } from './BrandMark';

interface AuthLayoutProps {
  title: string;
  subtitle: string;
  children: ReactNode;
  footer: ReactNode;
}

const HIGHLIGHTS = [
  {
    icon: BookOpenCheck,
    title: 'Verified inline citations',
    desc: 'Every answer links directly back to the exact page and passage in your files.',
  },
  {
    icon: FileText,
    title: 'Summaries in seconds',
    desc: 'Turn dense reports, contracts, and manuals into clear executive briefs.',
  },
  {
    icon: Lock,
    title: 'Private by design',
    desc: 'Your documents and conversations stay isolated in your own workspace.',
  },
];

export function AuthLayout({ title, subtitle, children, footer }: AuthLayoutProps) {
  const { resolvedTheme, toggleTheme } = useTheme();

  return (
    <div
      className="min-h-screen w-full flex"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-primary)' }}
    >
      {/* Left Executive Brand Showcase (Desktop) */}
      <div className="hidden lg:flex lg:w-[46%] xl:w-[48%] auth-hero-bg text-slate-100 p-12 flex-col justify-between relative overflow-hidden">
        <BrandMark size="md" inverted />

        <div className="max-w-md space-y-8 my-auto py-8">
          <div className="space-y-4">
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-teal-400">
              Document Intelligence Workspace
            </p>
            <h1 className="font-display text-4xl xl:text-[42px] font-bold leading-[1.12] text-white">
              Read less. Understand every document faster.
            </h1>
            <p className="text-[15px] leading-relaxed text-slate-300">
              Upload PDFs, Word files, or notes and ask complex questions with instant, verifiable
              answers and optional live web search.
            </p>
          </div>

          <div className="space-y-4 pt-2">
            {HIGHLIGHTS.map(({ icon: Icon, title: itemTitle, desc }) => (
              <div key={itemTitle} className="flex items-start gap-3.5">
                <div
                  className="w-9 h-9 rounded-lg flex items-center justify-center shrink-0 mt-0.5"
                  style={{
                    backgroundColor: 'rgba(20, 184, 166, 0.14)',
                    border: '1px solid rgba(20, 184, 166, 0.28)',
                  }}
                >
                  <Icon className="w-4 h-4 text-teal-400" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-white">{itemTitle}</h3>
                  <p className="text-xs leading-relaxed text-slate-400 mt-0.5">{desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        <p className="text-xs text-slate-500">
          © {new Date().getFullYear()} DocChat AI. Built for focused research &amp; document work.
        </p>
      </div>

      {/* Right Focused Form Column */}
      <div className="flex-1 flex flex-col min-h-screen relative">
        <div className="flex items-center justify-between px-6 py-5 lg:justify-end">
          <div className="lg:hidden">
            <BrandMark size="sm" />
          </div>
          <button
            type="button"
            onClick={toggleTheme}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-secondary)',
            }}
            aria-label="Toggle color theme"
          >
            {resolvedTheme === 'dark' ? (
              <>
                <Sun className="w-3.5 h-3.5" style={{ color: 'var(--warning)' }} />
                <span>Light</span>
              </>
            ) : (
              <>
                <Moon className="w-3.5 h-3.5" />
                <span>Dark</span>
              </>
            )}
          </button>
        </div>

        <div className="flex-1 flex items-center justify-center px-6 pb-12">
          <div className="w-full max-w-[400px] space-y-6 animate-fade-up">
            <div className="space-y-1.5">
              <h2 className="font-display text-2xl font-bold tracking-tight">{title}</h2>
              <p className="text-sm" style={{ color: 'var(--ink-secondary)' }}>
                {subtitle}
              </p>
            </div>

            <div className="surface-card rounded-2xl p-6 space-y-5">{children}</div>

            <div className="text-center text-sm" style={{ color: 'var(--ink-secondary)' }}>
              {footer}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
