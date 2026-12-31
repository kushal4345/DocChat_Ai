/**
 * ============================================================================
 * DOCCHAT AI — ARCHIVAL ATELIER WORKSPACE SHELL
 * ============================================================================
 * Editorial Masthead + Dual-Edition Theme (Warm Paper Atelier / Obsidian Press)
 * + Drag-and-Drop Folio Sidebar + Hardware-Inspired RAG Lab Console
 * + Studio Chat + Long-Doc Press + RAGAS Observatory + Source Dossier Drawer.
 */

import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BookOpen,
  FileStack,
  MessageSquareText,
  Moon,
  SlidersHorizontal,
  Sun,
} from 'lucide-react';
import { api } from './api/client';
import { ChatPanel } from './components/ChatPanel';
import { EvaluationPanel } from './components/EvaluationPanel';
import { RagLabPanel } from './components/RagLabPanel';
import { Sidebar } from './components/Sidebar';
import { SourceDrawer } from './components/SourceDrawer';
import { SummarizerPanel } from './components/SummarizerPanel';
import {
  DEFAULT_RETRIEVAL_CONFIG,
  type ChatTurn,
  type Citation,
  type DocumentRecord,
  type RetrievalConfig,
  type SystemInfo,
} from './types/rag';

type ActiveTab = 'chat' | 'summarize' | 'eval';
type ThemeEdition = 'paper' | 'obsidian';

function BrandSeal() {
  return (
    <div
      className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0 relative overflow-hidden"
      style={{
        backgroundColor: '#181410',
        border: '1px solid rgba(196, 73, 45, 0.45)',
        boxShadow: '0 2px 8px rgba(24, 20, 16, 0.22)',
      }}
    >
      <svg viewBox="0 0 36 36" className="w-5 h-5" fill="none" aria-hidden="true">
        <path
          d="M8 7.5H18.5C24.3 7.5 28.5 11.8 28.5 18C28.5 24.2 24.3 28.5 18.5 28.5H8V7.5Z"
          stroke="#F5F0E6"
          strokeWidth="2.4"
          strokeLinejoin="round"
        />
        <path d="M14 12.5V23.5" stroke="#E76D4D" strokeWidth="2.4" strokeLinecap="round" />
        <circle cx="21" cy="18" r="2.75" fill="#E76D4D" />
      </svg>
    </div>
  );
}

export function App() {
  const [theme, setTheme] = useState<ThemeEdition>(() => {
    const saved = typeof window !== 'undefined' ? window.localStorage.getItem('docchat_theme') : null;
    return saved === 'obsidian' ? 'obsidian' : 'paper';
  });
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [showRagLab, setShowRagLab] = useState(false);

  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [config, setConfig] = useState<RetrievalConfig>(DEFAULT_RETRIEVAL_CONFIG);

  const [sessionId] = useState(() => `session_${Math.random().toString(36).slice(2, 10)}`);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  // Source Dossier Drawer state
  const [drawerCitations, setDrawerCitations] = useState<Citation[]>([]);
  const [activeCitationIdx, setActiveCitationIdx] = useState<number | null>(null);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    window.localStorage.setItem('docchat_theme', theme);
  }, [theme]);

  const activeTechniquesCount = useMemo(() => {
    const flags = [
      config.enable_crag,
      config.enable_self_rag,
      config.enable_web_search,
      config.enable_parent_expansion,
      config.enable_mmr,
      config.enable_lost_in_middle,
      config.enable_query_rewrite,
      config.enable_multi_query,
      config.enable_hyde,
      config.enable_contextual_compression,
      config.enable_semantic_cache,
    ];
    return flags.filter(Boolean).length;
  }, [config]);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [docs, info] = await Promise.all([api.listDocuments(), api.getSystemInfo()]);
      setDocuments(docs);
      setSystemInfo(info);
      setConfig((prev) => ({
        ...prev,
        reranker_backend: info.default_reranker || prev.reranker_backend,
      }));
    } catch {
      // Backend may still be booting
    }
  }, []);

  useEffect(() => {
    refreshWorkspace();
  }, [refreshWorkspace]);

  const handleToggleDocScope = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const handleClearDocScope = () => setSelectedDocIds([]);

  const handleSendQuery = async (query: string) => {
    const userTurnId = `u_${Date.now()}`;
    const assistantTurnId = `a_${Date.now() + 1}`;

    setTurns((prev) => [
      ...prev,
      { id: userTurnId, role: 'user', content: query },
      { id: assistantTurnId, role: 'assistant', content: '', isStreaming: true, liveSteps: [] },
    ]);
    setIsStreaming(true);

    const activeConfig: RetrievalConfig = {
      ...config,
      doc_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
    };

    try {
      await api.streamChat(
        { query, session_id: sessionId, config: activeConfig },
        {
          onStep: (step) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId
                  ? { ...t, liveSteps: [...(t.liveSteps ?? []), step] }
                  : t,
              ),
            );
          },
          onToken: (token) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId ? { ...t, content: t.content + token } : t,
              ),
            );
          },
          onDone: (response) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId
                  ? {
                      ...t,
                      content: response.answer,
                      isStreaming: false,
                      response,
                      liveSteps: response.trace,
                    }
                  : t,
              ),
            );
            if (response.citations.length > 0) {
              setDrawerCitations(response.citations);
              setActiveCitationIdx(response.citations[0].index);
            }
          },
          onError: (message) => {
            setTurns((prev) =>
              prev.map((t) =>
                t.id === assistantTurnId
                  ? { ...t, content: `Error: ${message}`, isStreaming: false }
                  : t,
              ),
            );
          },
        },
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Network error';
      setTurns((prev) =>
        prev.map((t) =>
          t.id === assistantTurnId
            ? { ...t, content: `Error: ${msg}`, isStreaming: false }
            : t,
        ),
      );
    } finally {
      setIsStreaming(false);
      refreshWorkspace();
    }
  };

  const handleClearChat = async () => {
    await api.clearChatHistory(sessionId);
    setTurns([]);
    setDrawerCitations([]);
    setActiveCitationIdx(null);
  };

  const handleInspectCitation = (citations: Citation[], index: number) => {
    setDrawerCitations(citations);
    setActiveCitationIdx(index);
  };

  const navItems: Array<{ id: ActiveTab; label: string; icon: typeof MessageSquareText }> = [
    { id: 'chat', label: 'Studio Chat', icon: MessageSquareText },
    { id: 'summarize', label: 'Long-Doc Press', icon: FileStack },
    { id: 'eval', label: 'RAGAS Observatory', icon: Activity },
  ];

  return (
    <div
      className="h-screen w-screen flex flex-col overflow-hidden"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-primary)' }}
    >
      {/* Editorial Architectural Masthead */}
      <header
        className="h-15 px-5 flex items-center justify-between shrink-0 z-20"
        style={{
          backgroundColor: 'var(--bg-surface)',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        {/* Left: Bespoke Seal & Typographic Colophon */}
        <div className="flex items-center gap-3.5">
          <BrandSeal />
          <div className="leading-none">
            <div className="flex items-baseline gap-2">
              <h1 className="font-serif-display text-[24px] leading-none tracking-tight">
                DocChat
              </h1>
              <span
                className="font-mono-tech text-[9.5px] font-semibold uppercase tracking-[0.14em] px-1.5 py-0.5 rounded"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--border-accent)',
                }}
              >
                Atelier
              </span>
            </div>
            <p
              className="font-mono-tech text-[10px] uppercase tracking-[0.12em] mt-1"
              style={{ color: 'var(--ink-muted)' }}
            >
              Agentic RAG · Provenance Engine
            </p>
          </div>
        </div>

        {/* Center: Tactile Segmented Mode Bar */}
        <nav
          className="flex items-center gap-1 p-1 rounded-xl"
          style={{
            backgroundColor: 'var(--bg-tray)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className="px-3.5 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 transition-all cursor-pointer"
                style={
                  active
                    ? {
                        backgroundColor: 'var(--bg-surface)',
                        color: 'var(--ink-primary)',
                        boxShadow: '0 1px 3px rgba(24, 20, 16, 0.10)',
                        border: '1px solid var(--border-subtle)',
                      }
                    : {
                        color: 'var(--ink-secondary)',
                        border: '1px solid transparent',
                      }
                }
              >
                <Icon
                  className="w-3.5 h-3.5"
                  style={{ color: active ? 'var(--accent)' : 'var(--ink-muted)' }}
                />
                {label}
              </button>
            );
          })}
        </nav>

        {/* Right: RAG Lab Console, Sources Reopen, Theme Edition Switch */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowRagLab((v) => !v)}
            className="px-3 py-1.5 rounded-xl text-xs font-semibold inline-flex items-center gap-2 transition-all cursor-pointer"
            style={
              showRagLab
                ? {
                    backgroundColor: 'var(--accent)',
                    color: 'var(--accent-ink)',
                    border: '1px solid var(--accent)',
                  }
                : {
                    backgroundColor: 'var(--bg-surface-2)',
                    color: 'var(--ink-primary)',
                    border: '1px solid var(--border-subtle)',
                  }
            }
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>RAG Lab</span>
            <span
              className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded-md"
              style={
                showRagLab
                  ? { backgroundColor: 'rgba(255,255,255,0.2)', color: 'var(--accent-ink)' }
                  : { backgroundColor: 'var(--bg-tray)', color: 'var(--ink-secondary)' }
              }
            >
              {activeTechniquesCount}/11
            </span>
          </button>

          {activeTab === 'chat' && drawerCitations.length > 0 && activeCitationIdx === null && (
            <button
              type="button"
              onClick={() => setActiveCitationIdx(drawerCitations[0].index)}
              className="px-3 py-1.5 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-all cursor-pointer"
              style={{
                backgroundColor: 'var(--pine-soft)',
                color: 'var(--pine)',
                border: '1px solid var(--pine-border)',
              }}
            >
              <BookOpen className="w-3.5 h-3.5" />
              Sources ({drawerCitations.length})
            </button>
          )}

          <button
            type="button"
            onClick={() => setTheme((t) => (t === 'paper' ? 'obsidian' : 'paper'))}
            title={theme === 'paper' ? 'Switch to Obsidian Press (Dark)' : 'Switch to Paper Atelier (Light)'}
            className="px-2.5 py-1.5 rounded-xl text-xs font-medium inline-flex items-center gap-1.5 transition-all cursor-pointer"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              color: 'var(--ink-secondary)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {theme === 'paper' ? (
              <>
                <Moon className="w-3.5 h-3.5" />
                <span className="hidden xl:inline font-mono-tech text-[10.5px]">Obsidian</span>
              </>
            ) : (
              <>
                <Sun className="w-3.5 h-3.5" style={{ color: 'var(--ochre)' }} />
                <span className="hidden xl:inline font-mono-tech text-[10.5px]">Paper</span>
              </>
            )}
          </button>
        </div>
      </header>

      {/* Main Studio Body */}
      <div className="flex-1 flex min-h-0">
        <Sidebar
          documents={documents}
          selectedDocIds={selectedDocIds}
          systemInfo={systemInfo}
          onToggleDocScope={handleToggleDocScope}
          onClearDocScope={handleClearDocScope}
          onRefresh={refreshWorkspace}
        />

        <main className="flex-1 flex flex-col min-w-0 atelier-canvas">
          {showRagLab && (
            <RagLabPanel
              config={config}
              onChange={setConfig}
              onClose={() => setShowRagLab(false)}
            />
          )}

          <div className="flex-1 flex min-h-0">
            {activeTab === 'chat' && (
              <>
                <ChatPanel
                  turns={turns}
                  isStreaming={isStreaming}
                  documents={documents}
                  selectedDocIds={selectedDocIds}
                  config={config}
                  webSearchBackend={systemInfo?.web_search_backend}
                  onSend={handleSendQuery}
                  onClearChat={handleClearChat}
                  onInspectCitation={handleInspectCitation}
                  onOpenRagLab={() => setShowRagLab((v) => !v)}
                  onToggleWebSearch={() =>
                    setConfig((prev) => ({
                      ...prev,
                      enable_web_search: !prev.enable_web_search,
                    }))
                  }
                />
                {activeCitationIdx !== null && (
                  <SourceDrawer
                    citations={drawerCitations}
                    activeCitationIndex={activeCitationIdx}
                    onSelectIndex={setActiveCitationIdx}
                    onClose={() => setActiveCitationIdx(null)}
                  />
                )}
              </>
            )}

            {activeTab === 'summarize' && <SummarizerPanel documents={documents} />}

            {activeTab === 'eval' && <EvaluationPanel config={config} />}
          </div>
        </main>
      </div>
    </div>
  );
}

export default App;
