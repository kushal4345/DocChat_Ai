/**
 * ============================================================================
 * DOCCHAT AI — MAIN APPLICATION WORKSPACE
 * ============================================================================
 * Connects:
 * - Left Sidebar (Document Ingestion, Chunking Strategy, Knowledge Base, Chunk Inspector)
 * - Top Header Navigation (Agentic Chat | Long-Doc Summarizer | RAGAS Evaluation + RAG Lab toggle)
 * - Streaming Chat Panel with Live Agentic Trace & Interactive Citations
 * - Right Source Attribution Drawer (Dense / BM25 / RRF / Rerank score breakdown)
 */

import { useCallback, useEffect, useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Layers,
  MessageSquare,
  SlidersHorizontal,
  Sparkles,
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

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [showRagLab, setShowRagLab] = useState(false);

  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [systemInfo, setSystemInfo] = useState<SystemInfo | null>(null);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [config, setConfig] = useState<RetrievalConfig>(DEFAULT_RETRIEVAL_CONFIG);

  const [sessionId] = useState(() => `session_${Math.random().toString(36).slice(2, 10)}`);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);

  // Source Drawer state
  const [drawerCitations, setDrawerCitations] = useState<Citation[]>([]);
  const [activeCitationIdx, setActiveCitationIdx] = useState<number | null>(null);

  const refreshWorkspace = useCallback(async () => {
    try {
      const [docs, info] = await Promise.all([api.listDocuments(), api.getSystemInfo()]);
      setDocuments(docs);
      setSystemInfo(info);
      // Sync default reranker reported by backend on first load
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

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      {/* Top Workspace Header */}
      <header className="h-14 border-b border-slate-800 bg-slate-900/90 px-4 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-lg shadow-indigo-950">
            <Sparkles className="w-4 h-4 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white">DocChat AI</h1>
            <p className="text-[11px] text-slate-400">
              Production Agentic RAG & Long-Document Intelligence
            </p>
          </div>
        </div>

        {/* Mode Tabs */}
        <nav className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800">
          <button
            type="button"
            onClick={() => setActiveTab('chat')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              activeTab === 'chat'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <MessageSquare className="w-3.5 h-3.5" />
            Agentic Chat
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('summarize')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              activeTab === 'summarize'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            Long-Doc Summarizer
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('eval')}
            className={`px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              activeTab === 'eval'
                ? 'bg-indigo-600 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            RAGAS Eval & Telemetry
          </button>
        </nav>

        {/* RAG Lab & Sources Toggle */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowRagLab((v) => !v)}
            className={`px-3 py-1.5 rounded-xl border text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer ${
              showRagLab
                ? 'border-indigo-500 bg-indigo-500/15 text-indigo-300'
                : 'border-slate-800 bg-slate-950 text-slate-300 hover:border-slate-700'
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            RAG Lab
          </button>
          {activeTab === 'chat' && drawerCitations.length > 0 && activeCitationIdx === null && (
            <button
              type="button"
              onClick={() => setActiveCitationIdx(drawerCitations[0].index)}
              className="px-3 py-1.5 rounded-xl border border-slate-800 bg-slate-950 text-xs text-slate-300 hover:border-indigo-500/50 inline-flex items-center gap-1.5 cursor-pointer"
            >
              <BookOpen className="w-3.5 h-3.5 text-indigo-400" />
              Sources ({drawerCitations.length})
            </button>
          )}
        </div>
      </header>

      {/* Main Workspace Body */}
      <div className="flex-1 flex min-h-0">
        <Sidebar
          documents={documents}
          selectedDocIds={selectedDocIds}
          systemInfo={systemInfo}
          onToggleDocScope={handleToggleDocScope}
          onRefresh={refreshWorkspace}
        />

        <main className="flex-1 flex flex-col min-w-0">
          {showRagLab && <RagLabPanel config={config} onChange={setConfig} />}

          <div className="flex-1 flex min-h-0">
            {activeTab === 'chat' && (
              <>
                <ChatPanel
                  turns={turns}
                  isStreaming={isStreaming}
                  hasDocuments={documents.length > 0}
                  onSend={handleSendQuery}
                  onClearChat={handleClearChat}
                  onInspectCitation={handleInspectCitation}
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
