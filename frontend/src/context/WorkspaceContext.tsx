import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import { api } from '../api/client';
import {
  buildRetrievalConfig,
  type ActiveGitHubRepoContext,
  type AgentStep,
  type ChatImagePreview,
  type ChatTurn,
  type Citation,
  type DocumentRecord,
  type MCPServerPublic,
} from '../types/rag';
import { useAuth } from './AuthContext';

interface WorkspaceContextValue {
  documents: DocumentRecord[];
  documentsLoading: boolean;
  refreshDocuments: () => Promise<void>;
  selectedDocIds: string[];
  setSelectedDocIds: (ids: string[]) => void;
  toggleDocScope: (docId: string) => void;
  webSearchEnabled: boolean;
  setWebSearchEnabled: (enabled: boolean) => void;
  mcpEnabled: boolean;
  setMcpEnabled: (enabled: boolean) => void;
  mcpServers: MCPServerPublic[];
  refreshMcpServers: () => Promise<void>;
  activeGithubRepo: ActiveGitHubRepoContext | null;
  setActiveGithubRepo: (repo: ActiveGitHubRepoContext | null) => void;
  turns: ChatTurn[];
  isStreaming: boolean;
  activeCitations: Citation[];
  activeCitationIndex: number | null;
  openCitation: (citations: Citation[], index: number) => void;
  closeCitations: () => void;
  sendMessage: (query: string, images?: ChatImagePreview[]) => Promise<void>;
  startNewChat: () => Promise<void>;
}

const WorkspaceContext = createContext<WorkspaceContextValue | null>(null);

function friendlyStatusFromStep(step: AgentStep): string {
  switch (step.stage) {
    case 'web_search':
      return 'Searching the web...';
    case 'web_scrape':
      return 'Visiting & scraping live links...';
    case 'image_gen':
      return 'Generating visual illustration...';
    case 'mcp_tool':
      return step.title ? `${step.title}...` : 'Querying connected MCP server...';
    case 'summarize':
      return 'Synthesizing document summary...';
    case 'hybrid_search':
    case 'compare_retrieval':
      return 'Searching your documents...';
    case 'crag':
      return 'Checking relevant passages...';
    case 'generate':
      return 'Writing answer...';
    case 'self_rag':
      return 'Verifying citations...';
    default:
      return 'Thinking...';
  }
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const { user, isAuthenticated, preferences } = useAuth();
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [documentsLoading, setDocumentsLoading] = useState(false);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [webSearchEnabled, setWebSearchEnabled] = useState<boolean>(preferences.defaultWebSearch);
  const [mcpEnabled, setMcpEnabled] = useState<boolean>(true);
  const [mcpServers, setMcpServers] = useState<MCPServerPublic[]>([]);
  const [activeGithubRepo, setActiveGithubRepo] = useState<ActiveGitHubRepoContext | null>(null);
  const [sessionId, setSessionId] = useState(() => `chat_${Math.random().toString(36).slice(2, 10)}`);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeCitations, setActiveCitations] = useState<Citation[]>([]);
  const [activeCitationIndex, setActiveCitationIndex] = useState<number | null>(null);

  useEffect(() => {
    setWebSearchEnabled(preferences.defaultWebSearch);
  }, [preferences.defaultWebSearch]);

  const refreshDocuments = useCallback(async () => {
    if (!isAuthenticated) {
      setDocuments([]);
      return;
    }
    setDocumentsLoading(true);
    try {
      const list = await api.listDocuments();
      setDocuments(list);
      const validIds = new Set(list.map((d) => d.doc_id));
      setSelectedDocIds((prev) => prev.filter((id) => validIds.has(id)));
    } catch {
      // Keep previous list on transient error
    } finally {
      setDocumentsLoading(false);
    }
  }, [isAuthenticated]);

  const refreshMcpServers = useCallback(async () => {
    if (!isAuthenticated) {
      setMcpServers([]);
      return;
    }
    try {
      const list = await api.listMcpServers();
      setMcpServers(list);
    } catch {
      // Keep previous list on transient error
    }
  }, [isAuthenticated]);

  // Reset workspace cleanly whenever signed-in user changes
  useEffect(() => {
    if (!isAuthenticated) {
      setDocuments([]);
      setSelectedDocIds([]);
      setMcpServers([]);
      setActiveGithubRepo(null);
      setTurns([]);
      setActiveCitations([]);
      setActiveCitationIndex(null);
      return;
    }
    refreshDocuments();
    refreshMcpServers();
  }, [isAuthenticated, user?.user_id, refreshDocuments, refreshMcpServers]);

  const toggleDocScope = useCallback((docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  }, []);

  const openCitation = useCallback((citations: Citation[], index: number) => {
    setActiveCitations(citations);
    setActiveCitationIndex(index);
  }, []);

  const closeCitations = useCallback(() => {
    setActiveCitationIndex(null);
  }, []);

  const sendMessage = useCallback(
    async (query: string, images?: ChatImagePreview[]) => {
      const trimmed = query.trim();
      const attached = images && images.length > 0 ? images : undefined;
      if ((!trimmed && !attached) || isStreaming) return;

      const userTurnId = `u_${Date.now()}`;
      const assistantTurnId = `a_${Date.now() + 1}`;
      const displayContent = trimmed || (attached ? 'Analyze attached image' : '');

      setTurns((prev) => [
        ...prev,
        { id: userTurnId, role: 'user', content: displayContent, images: attached },
        {
          id: assistantTurnId,
          role: 'assistant',
          content: '',
          isStreaming: true,
          statusLabel: attached ? 'Analyzing image...' : 'Searching your documents...',
        },
      ]);
      setIsStreaming(true);

      const config = buildRetrievalConfig(preferences, {
        enableWebSearch: webSearchEnabled,
        docIds: selectedDocIds,
        enableMcpTools: mcpEnabled,
        githubRepoUrl: activeGithubRepo?.url ?? null,
        githubRef: activeGithubRepo?.ref ?? null,
      });

      const payloadImages = attached?.map(({ filename, mime_type, data_base64 }) => ({
        filename,
        mime_type,
        data_base64,
      }));

      try {
        await api.streamChat(
          { query: trimmed, session_id: sessionId, config, images: payloadImages },
          {
            onStep: (step) => {
              const label = friendlyStatusFromStep(step);
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantTurnId ? { ...t, statusLabel: label } : t,
                ),
              );
            },
            onToken: (token) => {
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantTurnId
                    ? { ...t, content: t.content + token, statusLabel: undefined }
                    : t,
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
                        statusLabel: undefined,
                        response,
                      }
                    : t,
                ),
              );
              if (response.citations.length > 0) {
                setActiveCitations(response.citations);
              }
            },
            onError: (message) => {
              setTurns((prev) =>
                prev.map((t) =>
                  t.id === assistantTurnId
                    ? {
                        ...t,
                        content: `Sorry, something went wrong: ${message}`,
                        isStreaming: false,
                        statusLabel: undefined,
                      }
                    : t,
                ),
              );
            },
          },
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Unable to reach the server.';
        setTurns((prev) =>
          prev.map((t) =>
            t.id === assistantTurnId
              ? {
                  ...t,
                  content: `Sorry, something went wrong: ${msg}`,
                  isStreaming: false,
                  statusLabel: undefined,
                }
              : t,
          ),
        );
      } finally {
        setIsStreaming(false);
      }
    },
    [activeGithubRepo, isStreaming, mcpEnabled, preferences, selectedDocIds, sessionId, webSearchEnabled],
  );

  const startNewChat = useCallback(async () => {
    if (isStreaming) return;
    try {
      await api.clearChatHistory(sessionId);
    } catch {
      // Non-blocking cleanup
    }
    setSessionId(`chat_${Math.random().toString(36).slice(2, 10)}`);
    setTurns([]);
    setActiveCitations([]);
    setActiveCitationIndex(null);
  }, [isStreaming, sessionId]);

  return (
    <WorkspaceContext.Provider
      value={{
        documents,
        documentsLoading,
        refreshDocuments,
        selectedDocIds,
        setSelectedDocIds,
        toggleDocScope,
        webSearchEnabled,
        setWebSearchEnabled,
        mcpEnabled,
        setMcpEnabled,
        mcpServers,
        refreshMcpServers,
        activeGithubRepo,
        setActiveGithubRepo,
        turns,
        isStreaming,
        activeCitations,
        activeCitationIndex,
        openCitation,
        closeCitations,
        sendMessage,
        startNewChat,
      }}
    >
      {children}
    </WorkspaceContext.Provider>
  );
}

export function useWorkspace(): WorkspaceContextValue {
  const ctx = useContext(WorkspaceContext);
  if (!ctx) throw new Error('useWorkspace must be used inside WorkspaceProvider');
  return ctx;
}
