import { useMemo, useState, type ReactNode } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  BookOpen,
  Bug,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  Database,
  ExternalLink,
  FileCode2,
  Folder,
  FolderOpen,
  GitBranch,
  KeyRound,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  Plug,
  Plus,
  RefreshCw,
  Search,
  Sparkles,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import { SendIssueModal, type IssueFileContext } from '../components/SendIssueModal';
import { useWorkspace } from '../context/WorkspaceContext';
import type {
  GitHubExplainRepoResponse,
  GitHubFileEntry,
  GitHubFileExplanation,
  GitHubFileReadResponse,
  GitHubRepoOverviewResponse,
  MCPServerPublic,
  MCPToolCallResponse,
} from '../types/rag';

type TopTab = 'github' | 'servers';
type RepoPaneTab = 'viewer' | 'walkthrough';
type KeyValueRow = { key: string; value: string };

interface ServerPreset {
  label: string;
  name: string;
  description: string;
  transport: 'streamable_http' | 'sse' | 'stdio';
  url?: string;
  command?: string;
  args?: string;
  headers?: KeyValueRow[];
  env?: KeyValueRow[];
}

const SERVER_PRESETS: ServerPreset[] = [
  {
    label: 'AutoOps AI (MCP)',
    name: 'AutoOps AI',
    description: 'AutoOps AI incident triage, error reporting & automated remediation MCP server',
    transport: 'streamable_http',
    url: 'https://your-autoops-server.example.com/mcp',
    headers: [{ key: 'Authorization', value: 'Bearer ' }],
  },
  {
    label: 'Remote HTTP MCP',
    name: '',
    description: 'Any remote Streamable HTTP MCP server',
    transport: 'streamable_http',
    url: 'https://your-mcp-server.example.com/mcp',
    headers: [{ key: 'Authorization', value: '' }],
  },
  {
    label: 'Remote SSE MCP',
    name: '',
    description: 'Any remote HTTP + SSE MCP server',
    transport: 'sse',
    url: 'https://your-mcp-server.example.com/sse',
    headers: [{ key: 'Authorization', value: '' }],
  },
  {
    label: 'Filesystem (Stdio)',
    name: 'Local Filesystem',
    description: 'Read local project directories via @modelcontextprotocol/server-filesystem',
    transport: 'stdio',
    command: 'npx',
    args: '-y @modelcontextprotocol/server-filesystem ./',
  },
  {
    label: 'Notion (HTTP)',
    name: 'Notion',
    description: 'Search and read Notion pages & databases via Notion MCP',
    transport: 'streamable_http',
    url: 'https://mcp.notion.com/mcp',
    headers: [{ key: 'Authorization', value: 'Bearer ' }],
  },
  {
    label: 'Postgres (Stdio)',
    name: 'PostgreSQL',
    description: 'Inspect schemas & run read-only SQL via MCP Postgres server',
    transport: 'stdio',
    command: 'npx',
    args: '-y @modelcontextprotocol/server-postgres',
    env: [{ key: 'POSTGRES_URL', value: '' }],
  },
  {
    label: 'Slack (Stdio)',
    name: 'Slack',
    description: 'Read channels & search Slack messages via MCP Slack server',
    transport: 'stdio',
    command: 'npx',
    args: '-y @modelcontextprotocol/server-slack',
    env: [
      { key: 'SLACK_BOT_TOKEN', value: '' },
      { key: 'SLACK_TEAM_ID', value: '' },
    ],
  },
];

function renderSimpleMarkdown(text: string): ReactNode {
  const lines = text.split('\n');
  const nodes: ReactNode[] = [];
  let inCode = false;
  let codeBuf: string[] = [];

  const renderInline = (line: string): ReactNode[] => {
    const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    return parts.map((p, idx) => {
      if (p.startsWith('**') && p.endsWith('**') && p.length > 4) {
        return (
          <strong key={idx} className="font-semibold" style={{ color: 'var(--ink-primary)' }}>
            {p.slice(2, -2)}
          </strong>
        );
      }
      if (p.startsWith('`') && p.endsWith('`') && p.length > 2) {
        return (
          <code
            key={idx}
            className="font-mono-tech text-[12px] px-1.5 py-0.5 rounded"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            {p.slice(1, -1)}
          </code>
        );
      }
      return <span key={idx}>{p}</span>;
    });
  };

  for (let i = 0; i < lines.length; i += 1) {
    const raw = lines[i];
    const trimmed = raw.trim();
    if (trimmed.startsWith('```')) {
      if (!inCode) {
        inCode = true;
        codeBuf = [];
      } else {
        inCode = false;
        nodes.push(
          <pre
            key={`code-${i}`}
            className="my-2 p-3 rounded-xl overflow-x-auto font-mono-tech text-xs leading-relaxed"
            style={{
              backgroundColor: 'var(--bg-surface-2)',
              border: '1px solid var(--border-subtle)',
              color: 'var(--ink-primary)',
            }}
          >
            {codeBuf.join('\n')}
          </pre>,
        );
        codeBuf = [];
      }
      continue;
    }
    if (inCode) {
      codeBuf.push(raw);
      continue;
    }
    if (!trimmed) {
      nodes.push(<div key={`sp-${i}`} className="h-1.5" />);
      continue;
    }
    if (trimmed.startsWith('### ')) {
      nodes.push(
        <h4
          key={`h3-${i}`}
          className="font-display text-sm font-bold pt-2"
          style={{ color: 'var(--ink-primary)' }}
        >
          {renderInline(trimmed.slice(4))}
        </h4>,
      );
      continue;
    }
    if (trimmed.startsWith('## ')) {
      nodes.push(
        <h3
          key={`h2-${i}`}
          className="font-display text-[15px] font-bold pt-2.5"
          style={{ color: 'var(--ink-primary)' }}
        >
          {renderInline(trimmed.slice(3))}
        </h3>,
      );
      continue;
    }
    if (trimmed.startsWith('# ')) {
      nodes.push(
        <h2
          key={`h1-${i}`}
          className="font-display text-base font-bold pt-2"
          style={{ color: 'var(--ink-primary)' }}
        >
          {renderInline(trimmed.slice(2))}
        </h2>,
      );
      continue;
    }
    if (/^[-*•]\s+/.test(trimmed)) {
      nodes.push(
        <div key={`li-${i}`} className="flex items-start gap-2 text-[13.5px] leading-relaxed pl-1">
          <span
            className="w-1.5 h-1.5 rounded-full mt-2 shrink-0"
            style={{ backgroundColor: 'var(--accent)' }}
          />
          <div style={{ color: 'var(--ink-secondary)' }}>
            {renderInline(trimmed.replace(/^[-*•]\s+/, ''))}
          </div>
        </div>,
      );
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      const m = /^(\d+)\.\s+(.*)$/.exec(trimmed);
      if (m) {
        nodes.push(
          <div key={`ol-${i}`} className="flex items-start gap-2 text-[13.5px] leading-relaxed pl-1">
            <span
              className="font-mono-tech text-xs font-semibold mt-0.5 shrink-0"
              style={{ color: 'var(--accent)' }}
            >
              {m[1]}.
            </span>
            <div style={{ color: 'var(--ink-secondary)' }}>{renderInline(m[2])}</div>
          </div>,
        );
        continue;
      }
    }
    nodes.push(
      <p key={`p-${i}`} className="text-[13.5px] leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
        {renderInline(trimmed)}
      </p>,
    );
  }
  return <div className="space-y-1">{nodes}</div>;
}

function transportLabel(t: MCPServerPublic['transport']): string {
  switch (t) {
    case 'builtin':
      return 'Built-in MCP';
    case 'streamable_http':
      return 'Streamable HTTP';
    case 'sse':
      return 'HTTP + SSE';
    case 'stdio':
      return 'Local Stdio';
  }
}

export function ConnectorsPage() {
  const navigate = useNavigate();
  const {
    mcpServers,
    refreshMcpServers,
    refreshDocuments,
    setActiveGithubRepo,
    setMcpEnabled,
  } = useWorkspace();

  const [topTab, setTopTab] = useState<TopTab>('github');

  // -------------------------------------------------------------------------
  // Tab 1: GitHub Repository Explorer & Explain-Every-File State
  // -------------------------------------------------------------------------
  const [repoInput, setRepoInput] = useState('');
  const [branchInput, setBranchInput] = useState('');
  const [showPatInput, setShowPatInput] = useState(false);
  const [patInput, setPatInput] = useState('');
  const [repoLoading, setRepoLoading] = useState(false);
  const [repoError, setRepoError] = useState<string | null>(null);
  const [repoNotice, setRepoNotice] = useState<string | null>(null);
  const [overview, setOverview] = useState<GitHubRepoOverviewResponse | null>(null);

  const [fileFilter, setFileFilter] = useState('');
  const [collapsedDirs, setCollapsedDirs] = useState<Record<string, boolean>>({});
  const [paneTab, setPaneTab] = useState<RepoPaneTab>('viewer');

  const [selectedFilePath, setSelectedFilePath] = useState<string | null>(null);
  const [fileLoading, setFileLoading] = useState(false);
  const [explainingFile, setExplainingFile] = useState(false);
  const [activeFile, setActiveFile] = useState<GitHubFileReadResponse | null>(null);
  const [copiedCode, setCopiedCode] = useState(false);
  const [selectedLines, setSelectedLines] = useState<{ start: number; end: number } | null>(null);
  const [issueModalContext, setIssueModalContext] = useState<IssueFileContext | null>(null);

  const [explainingRepo, setExplainingRepo] = useState(false);
  const [explainStatus, setExplainStatus] = useState('');
  const [explainProgress, setExplainProgress] = useState<{ done: number; total: number }>({
    done: 0,
    total: 0,
  });
  const [streamExplanations, setStreamExplanations] = useState<GitHubFileExplanation[]>([]);
  const [fullExplainReport, setFullExplainReport] = useState<GitHubExplainRepoResponse | null>(null);
  const [walkthroughSearch, setWalkthroughSearch] = useState('');
  const [indexingRepo, setIndexingRepo] = useState(false);

  // -------------------------------------------------------------------------
  // Tab 2: Universal Pluggable MCP Servers Hub State
  // -------------------------------------------------------------------------
  const [showAddForm, setShowAddForm] = useState(false);
  const [formName, setFormName] = useState('');
  const [formDesc, setFormDesc] = useState('');
  const [formTransport, setFormTransport] = useState<'streamable_http' | 'sse' | 'stdio'>('streamable_http');
  const [formUrl, setFormUrl] = useState('');
  const [formCommand, setFormCommand] = useState('');
  const [formArgs, setFormArgs] = useState('');
  const [formHeaders, setFormHeaders] = useState<KeyValueRow[]>([{ key: '', value: '' }]);
  const [formEnv, setFormEnv] = useState<KeyValueRow[]>([{ key: '', value: '' }]);
  const [savingServer, setSavingServer] = useState(false);
  const [serverError, setServerError] = useState<string | null>(null);
  const [serverNotice, setServerNotice] = useState<string | null>(null);
  const [busyServerId, setBusyServerId] = useState<string | null>(null);
  const [expandedServerId, setExpandedServerId] = useState<string | null>('builtin_github');

  // Built-in GitHub PAT config drawer
  const [editingGithubPat, setEditingGithubPat] = useState(false);
  const [savedGithubPatInput, setSavedGithubPatInput] = useState('');

  // Quick interactive MCP tool tester
  const [testingToolKey, setTestingToolKey] = useState<string | null>(null);
  const [toolArgsJson, setToolArgsJson] = useState('{}');
  const [toolRunning, setToolRunning] = useState(false);
  const [toolOutput, setToolOutput] = useState<MCPToolCallResponse | null>(null);

  // Group files cleanly by directory for the collapsible explorer tree
  const groupedFiles = useMemo(() => {
    if (!overview) return [] as Array<[string, GitHubFileEntry[]]>;
    const q = fileFilter.trim().toLowerCase();
    const map = new Map<string, GitHubFileEntry[]>();
    for (const f of overview.files) {
      if (q && !f.path.toLowerCase().includes(q) && !f.language.toLowerCase().includes(q)) {
        continue;
      }
      const dir = f.directory || '(root)';
      const bucket = map.get(dir) ?? [];
      bucket.push(f);
      map.set(dir, bucket);
    }
    return Array.from(map.entries()).sort((a, b) => {
      if (a[0] === '(root)') return -1;
      if (b[0] === '(root)') return 1;
      return a[0].localeCompare(b[0]);
    });
  }, [overview, fileFilter]);

  const displayedExplanations = useMemo(() => {
    const source = fullExplainReport?.explanations ?? streamExplanations;
    const q = walkthroughSearch.trim().toLowerCase();
    if (!q) return source;
    return source.filter(
      (e) =>
        e.path.toLowerCase().includes(q) ||
        e.role.toLowerCase().includes(q) ||
        e.summary.toLowerCase().includes(q) ||
        e.language.toLowerCase().includes(q) ||
        e.key_symbols.some((s) => s.toLowerCase().includes(q)),
    );
  }, [fullExplainReport, streamExplanations, walkthroughSearch]);

  // -------------------------------------------------------------------------
  // GitHub Explorer Handlers
  // -------------------------------------------------------------------------
  const handleInspectRepo = async (forceRefresh = false) => {
    const cleaned = repoInput.trim();
    if (!cleaned) return;
    setRepoLoading(true);
    setRepoError(null);
    setRepoNotice(null);
    setActiveFile(null);
    setSelectedFilePath(null);
    setSelectedLines(null);
    setFullExplainReport(null);
    setStreamExplanations([]);
    setPaneTab('viewer');

    try {
      const res = await api.inspectGithubRepo({
        repo_url: cleaned,
        ref: branchInput.trim() || undefined,
        github_token: patInput.trim() || undefined,
        force_refresh: forceRefresh,
      });
      setOverview(res);
      setCollapsedDirs({});
      // Auto-open README or first file for immediate visual context
      const readme = res.files.find((f) => f.filename.toLowerCase().startsWith('readme'));
      const firstFile = readme ?? res.files[0];
      if (firstFile) {
        await handleSelectFile(firstFile.path, res.html_url, res.ref);
      }
    } catch (err) {
      setRepoError(err instanceof Error ? err.message : 'Failed to inspect GitHub repository.');
    } finally {
      setRepoLoading(false);
    }
  };

  const handleSelectFile = async (
    filePath: string,
    overrideRepoUrl?: string,
    overrideRef?: string,
    explain = false,
  ) => {
    const targetUrl = overrideRepoUrl ?? overview?.html_url ?? repoInput.trim();
    const targetRef = overrideRef ?? overview?.ref ?? (branchInput.trim() || undefined);
    if (!targetUrl) return;

    setSelectedFilePath(filePath);
    if (!explain) setSelectedLines(null);
    setPaneTab('viewer');
    setRepoError(null);
    if (explain) setExplainingFile(true);
    else setFileLoading(true);

    try {
      const res = await api.readGithubFile({
        repo_url: targetUrl,
        file_path: filePath,
        ref: targetRef,
        github_token: patInput.trim() || undefined,
        start_line: 1,
        end_line: 600,
        explain,
      });
      setActiveFile(res);
    } catch (err) {
      setRepoError(err instanceof Error ? err.message : `Could not read ${filePath}.`);
    } finally {
      setFileLoading(false);
      setExplainingFile(false);
    }
  };

  const handleExplainEntireRepo = async () => {
    if (!overview || explainingRepo) return;
    setExplainingRepo(true);
    setRepoError(null);
    setRepoNotice(null);
    setPaneTab('walkthrough');
    setFullExplainReport(null);
    setStreamExplanations([]);
    setExplainStatus('Starting repository walkthrough...');
    setExplainProgress({ done: 0, total: overview.total_files });

    try {
      await api.explainGithubRepoStream(
        {
          repo_url: overview.html_url,
          ref: overview.ref,
          github_token: patInput.trim() || undefined,
          max_files: 120,
        },
        {
          onStatus: (msg) => setExplainStatus(msg),
          onStart: (meta) => {
            setExplainProgress({ done: 0, total: meta.total_files });
            setExplainStatus(`Analyzing ${meta.total_files} files across ${meta.total_batches} batches...`);
          },
          onBatch: (batch) => {
            setExplainProgress({ done: batch.completed_files, total: batch.total_files });
            setStreamExplanations((prev) => [...prev, ...batch.explanations]);
            setExplainStatus(
              `Explained ${batch.completed_files} of ${batch.total_files} files...`,
            );
          },
          onDone: (result) => {
            setFullExplainReport(result);
            setStreamExplanations(result.explanations);
            setExplainStatus('');
          },
          onError: (msg) => {
            setRepoError(msg);
          },
        },
      );
    } catch (err) {
      setRepoError(err instanceof Error ? err.message : 'Failed to explain repository.');
    } finally {
      setExplainingRepo(false);
    }
  };

  const handleIndexRepoToKB = async () => {
    if (!overview || indexingRepo) return;
    setIndexingRepo(true);
    setRepoError(null);
    setRepoNotice(null);
    try {
      const res = await api.indexGithubRepo({
        repo_url: overview.html_url,
        ref: overview.ref,
        github_token: patInput.trim() || undefined,
        max_files: 120,
      });
      await refreshDocuments();
      setRepoNotice(
        res.deduplicated
          ? `${res.repo_full_name} is already indexed in your Knowledge Base (${res.files_indexed} files).`
          : `Indexed ${res.files_indexed} files from ${res.repo_full_name}@${res.ref} into your Knowledge Base! You can now query it alongside your PDFs & images.`,
      );
    } catch (err) {
      setRepoError(err instanceof Error ? err.message : 'Failed to index repository.');
    } finally {
      setIndexingRepo(false);
    }
  };

  const handleAskInChat = () => {
    if (!overview) return;
    setActiveGithubRepo({
      url: overview.html_url,
      fullName: overview.full_name,
      ref: overview.ref,
    });
    setMcpEnabled(true);
    navigate('/chat');
  };

  const handleCopyCode = () => {
    if (!activeFile) return;
    navigator.clipboard.writeText(activeFile.content);
    setCopiedCode(true);
    setTimeout(() => setCopiedCode(false), 1600);
  };

  const handleLineClick = (lineNo: number, shiftKey: boolean) => {
    setSelectedLines((prev) => {
      if (shiftKey && prev) {
        return {
          start: Math.min(prev.start, lineNo),
          end: Math.max(prev.end, lineNo),
        };
      }
      if (prev && prev.start === lineNo && prev.end === lineNo) {
        return null;
      }
      return { start: lineNo, end: lineNo };
    });
  };

  const openIssueModalForActiveFile = (overrideStart?: number, overrideEnd?: number) => {
    if (!activeFile || !overview) return;
    const s = overrideStart ?? selectedLines?.start ?? null;
    const e = overrideEnd ?? selectedLines?.end ?? s;
    setIssueModalContext({
      repoFullName: overview.full_name,
      repoUrl: overview.html_url,
      ref: overview.ref,
      filePath: activeFile.file_path,
      language: activeFile.language,
      blobUrl: activeFile.blob_url,
      fileStartLine: activeFile.start_line,
      fileTotalLines: activeFile.total_lines,
      fileContent: activeFile.content,
      fileExplanation: activeFile.explanation,
      initialStartLine: s,
      initialEndLine: e,
    });
  };

  const openIssueModalForWalkthroughFile = (item: GitHubFileExplanation) => {
    if (!overview) return;
    setIssueModalContext({
      repoFullName: overview.full_name,
      repoUrl: overview.html_url,
      ref: overview.ref,
      filePath: item.path,
      language: item.language,
      blobUrl: item.blob_url,
      fileStartLine: 1,
      fileTotalLines: item.line_count,
      fileContent:
        activeFile && activeFile.file_path === item.path ? activeFile.content : '',
      fileExplanation: `${item.role}: ${item.summary}`,
      initialStartLine: null,
      initialEndLine: null,
    });
  };

  const handleConnectAutoOpsShortcut = () => {
    setIssueModalContext(null);
    setTopTab('servers');
    setShowAddForm(true);
    applyPreset(SERVER_PRESETS[0]);
  };

  // -------------------------------------------------------------------------
  // Universal MCP Servers Hub Handlers
  // -------------------------------------------------------------------------
  const applyPreset = (preset: ServerPreset) => {
    setFormName(preset.name);
    setFormDesc(preset.description);
    setFormTransport(preset.transport);
    setFormUrl(preset.url ?? '');
    setFormCommand(preset.command ?? '');
    setFormArgs(preset.args ?? '');
    setFormHeaders(preset.headers ? [...preset.headers] : [{ key: '', value: '' }]);
    setFormEnv(preset.env ? [...preset.env] : [{ key: '', value: '' }]);
  };

  const resetAddForm = () => {
    setFormName('');
    setFormDesc('');
    setFormTransport('streamable_http');
    setFormUrl('');
    setFormCommand('');
    setFormArgs('');
    setFormHeaders([{ key: '', value: '' }]);
    setFormEnv([{ key: '', value: '' }]);
    setServerError(null);
  };

  const handleCreateServer = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingServer(true);
    setServerError(null);
    setServerNotice(null);

    const headers: Record<string, string> = {};
    for (const row of formHeaders) {
      if (row.key.trim() && row.value.trim()) headers[row.key.trim()] = row.value.trim();
    }
    const env: Record<string, string> = {};
    for (const row of formEnv) {
      if (row.key.trim() && row.value.trim()) env[row.key.trim()] = row.value.trim();
    }
    const parsedArgs = formArgs
      .trim()
      .split(/\s+/)
      .filter(Boolean);

    try {
      const created = await api.addMcpServer({
        name: formName.trim(),
        description: formDesc.trim(),
        transport: formTransport,
        url: formTransport !== 'stdio' ? formUrl.trim() : undefined,
        command: formTransport === 'stdio' ? formCommand.trim() : undefined,
        args: formTransport === 'stdio' ? parsedArgs : [],
        headers,
        env,
        enabled: true,
        discover_tools: true,
      });
      await refreshMcpServers();
      setExpandedServerId(created.server_id);
      setShowAddForm(false);
      resetAddForm();
      setServerNotice(
        created.status === 'connected'
          ? `Connected "${created.name}" and discovered ${created.tools.length} tool(s).`
          : `Saved "${created.name}" (${created.last_error || 'click Refresh Tools to retry handshake'}).`,
      );
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Could not add MCP server.');
    } finally {
      setSavingServer(false);
    }
  };

  const handleToggleServer = async (srv: MCPServerPublic) => {
    setBusyServerId(srv.server_id);
    setServerError(null);
    try {
      await api.updateMcpServer(srv.server_id, { enabled: !srv.enabled });
      await refreshMcpServers();
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Failed to update MCP server.');
    } finally {
      setBusyServerId(null);
    }
  };

  const handleTestServer = async (srv: MCPServerPublic) => {
    setBusyServerId(srv.server_id);
    setServerError(null);
    setServerNotice(null);
    try {
      const refreshed = await api.testMcpServer(srv.server_id);
      await refreshMcpServers();
      if (refreshed.status === 'connected') {
        setServerNotice(`"${refreshed.name}" connected — ${refreshed.tools.length} tool(s) ready.`);
      } else {
        setServerError(refreshed.last_error || `Could not connect to "${refreshed.name}".`);
      }
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Connection test failed.');
    } finally {
      setBusyServerId(null);
    }
  };

  const handleDeleteServer = async (srv: MCPServerPublic) => {
    setBusyServerId(srv.server_id);
    setServerError(null);
    try {
      await api.deleteMcpServer(srv.server_id);
      await refreshMcpServers();
      setServerNotice(`Removed MCP server "${srv.name}".`);
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Could not delete server.');
    } finally {
      setBusyServerId(null);
    }
  };

  const handleSaveGithubPat = async (clear = false) => {
    setBusyServerId('builtin_github');
    setServerError(null);
    setServerNotice(null);
    try {
      await api.updateMcpServer('builtin_github', {
        env: clear ? {} : { GITHUB_TOKEN: savedGithubPatInput.trim() },
      });
      await refreshMcpServers();
      setSavedGithubPatInput('');
      setEditingGithubPat(false);
      setServerNotice(
        clear
          ? 'Cleared saved GitHub PAT. Public repositories still work automatically.'
          : 'Saved your GitHub Personal Access Token securely for private repositories.',
      );
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Failed to save GitHub token.');
    } finally {
      setBusyServerId(null);
    }
  };

  const handleRunTestTool = async (serverId: string, toolName: string) => {
    setToolRunning(true);
    setToolOutput(null);
    try {
      const parsed = JSON.parse(toolArgsJson || '{}');
      const res = await api.callMcpTool(serverId, toolName, parsed);
      setToolOutput(res);
    } catch (err) {
      setServerError(err instanceof Error ? err.message : 'Invalid JSON arguments or tool call failed.');
    } finally {
      setToolRunning(false);
    }
  };

  const enabledServerCount = mcpServers.filter((s) => s.enabled).length;

  return (
    <div className="h-full overflow-y-auto px-5 sm:px-8 py-6 sm:py-8">
      <div className="max-w-6xl mx-auto space-y-6">
        {/* Top Header + Clean Tab Switcher */}
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight">
              Connectors &amp; Code Repositories
            </h1>
            <p className="text-sm mt-1" style={{ color: 'var(--ink-secondary)' }}>
              Explore and explain every file in any GitHub repository, or plug in any MCP server to
              connect external tools and platforms.
            </p>
          </div>

          <div
            className="inline-flex p-1 rounded-xl shrink-0 self-start sm:self-auto"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            <button
              type="button"
              onClick={() => setTopTab('github')}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold inline-flex items-center gap-2 transition-colors cursor-pointer"
              style={
                topTab === 'github'
                  ? { backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }
                  : { color: 'var(--ink-secondary)' }
              }
            >
              <Code2 className="w-3.5 h-3.5" />
              <span>GitHub Explorer</span>
            </button>
            <button
              type="button"
              onClick={() => setTopTab('servers')}
              className="px-3.5 py-2 rounded-lg text-xs font-semibold inline-flex items-center gap-2 transition-colors cursor-pointer"
              style={
                topTab === 'servers'
                  ? { backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }
                  : { color: 'var(--ink-secondary)' }
              }
            >
              <Plug className="w-3.5 h-3.5" />
              <span>MCP Servers</span>
              <span
                className="font-mono-tech text-[10px] px-1.5 py-0.5 rounded-full"
                style={
                  topTab === 'servers'
                    ? { backgroundColor: 'rgba(255,255,255,0.2)', color: 'var(--accent-ink)' }
                    : { backgroundColor: 'var(--bg-surface-2)', color: 'var(--ink-muted)' }
                }
              >
                {enabledServerCount}
              </span>
            </button>
          </div>
        </div>

        {/* ================================================================= */}
        {/* TAB 1: GITHUB REPOSITORY EXPLORER & EXPLAIN EVERY FILE            */}
        {/* ================================================================= */}
        {topTab === 'github' && (
          <div className="space-y-5">
            {/* Repository Loader Card */}
            <div className="surface-card rounded-2xl p-4 sm:p-5 space-y-3">
              <div className="flex flex-col md:flex-row gap-2.5">
                <div className="relative flex-1">
                  <GitBranch
                    className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2"
                    style={{ color: 'var(--ink-muted)' }}
                  />
                  <input
                    type="text"
                    value={repoInput}
                    onChange={(e) => setRepoInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') handleInspectRepo(false);
                    }}
                    placeholder="https://github.com/owner/repo  or  owner/repo"
                    className="w-full pl-10 pr-3.5 py-2.5 rounded-xl text-sm focus:outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  />
                </div>

                <input
                  type="text"
                  value={branchInput}
                  onChange={(e) => setBranchInput(e.target.value)}
                  placeholder="Branch (optional)"
                  className="md:w-40 px-3.5 py-2.5 rounded-xl text-sm focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                />

                <button
                  type="button"
                  onClick={() => handleInspectRepo(false)}
                  disabled={repoLoading || !repoInput.trim()}
                  className="px-5 py-2.5 rounded-xl text-sm font-semibold inline-flex items-center justify-center gap-2 transition-opacity hover:opacity-92 disabled:opacity-45 cursor-pointer shrink-0"
                  style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
                >
                  {repoLoading ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <FolderOpen className="w-4 h-4" />
                  )}
                  <span>{repoLoading ? 'Loading Repo...' : 'Load Repository'}</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span style={{ color: 'var(--ink-muted)' }}>
                  Public repos load in 1 request with no token needed. Private repo? Add a token
                  below or save one in <strong>MCP Servers &rarr; GitHub</strong>.
                </span>
                <button
                  type="button"
                  onClick={() => setShowPatInput((v) => !v)}
                  className="inline-flex items-center gap-1.5 font-medium cursor-pointer"
                  style={{ color: 'var(--accent)' }}
                >
                  <KeyRound className="w-3.5 h-3.5" />
                  <span>{showPatInput ? 'Hide PAT token' : 'Use one-time Private Repo PAT'}</span>
                </button>
              </div>

              {showPatInput && (
                <div className="pt-1">
                  <input
                    type="password"
                    value={patInput}
                    onChange={(e) => setPatInput(e.target.value)}
                    placeholder="ghp_... (sent only with this request; never stored unless saved in MCP Servers)"
                    className="w-full px-3.5 py-2 rounded-xl text-xs font-mono-tech focus:outline-none"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  />
                </div>
              )}
            </div>

            {repoError && (
              <div
                className="flex items-start gap-2.5 px-4 py-3 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--danger-soft)',
                  border: '1px solid var(--danger-border)',
                  color: 'var(--danger)',
                }}
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{repoError}</span>
              </div>
            )}

            {repoNotice && (
              <div
                className="flex items-start gap-2.5 px-4 py-3 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--success-soft)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--success)',
                }}
              >
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{repoNotice}</span>
              </div>
            )}

            {/* Empty State when no repo loaded yet */}
            {!overview && !repoLoading && (
              <div className="surface-card rounded-2xl p-10 text-center space-y-4">
                <div
                  className="w-12 h-12 rounded-2xl mx-auto flex items-center justify-center"
                  style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
                >
                  <Code2 className="w-6 h-6" />
                </div>
                <div className="space-y-1 max-w-lg mx-auto">
                  <h2 className="font-display text-lg font-bold">
                    Understand Any GitHub Codebase File-by-File
                  </h2>
                  <p className="text-sm" style={{ color: 'var(--ink-secondary)' }}>
                    Paste any GitHub repository URL above to browse its complete directory tree,
                    explain any individual file, generate an automated walkthrough of{' '}
                    <strong>every file</strong>, or index it straight into your Knowledge Base.
                  </p>
                </div>
                <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => setRepoInput('https://github.com/kushal4345/DocChat_Ai')}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                    style={{
                      backgroundColor: 'var(--bg-surface-2)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-secondary)',
                    }}
                  >
                    Try: kushal4345/DocChat_Ai
                  </button>
                  <button
                    type="button"
                    onClick={() => setTopTab('servers')}
                    className="px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                    style={{
                      backgroundColor: 'var(--accent-soft)',
                      border: '1px solid var(--border-accent)',
                      color: 'var(--accent)',
                    }}
                  >
                    + Connect Another MCP Platform
                  </button>
                </div>
              </div>
            )}

            {/* Loaded Repository Header + Split Workspace */}
            {overview && (
              <div className="space-y-4">
                {/* Repo Summary & Primary Actions */}
                <div className="surface-card rounded-2xl p-4 sm:p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
                  <div className="space-y-2 min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <a
                        href={overview.html_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="font-display text-lg font-bold hover:underline inline-flex items-center gap-1.5"
                        style={{ color: 'var(--ink-primary)' }}
                      >
                        <span>{overview.full_name}</span>
                        <ExternalLink className="w-3.5 h-3.5 opacity-60" />
                      </a>
                      <span
                        className="font-mono-tech text-[11px] font-semibold px-2 py-0.5 rounded-md"
                        style={{
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent)',
                        }}
                      >
                        {overview.ref}
                      </span>
                      <span className="text-xs" style={{ color: 'var(--ink-muted)' }}>
                        {overview.total_files} readable files ·{' '}
                        {overview.total_lines.toLocaleString()} lines
                      </span>
                    </div>

                    {overview.description && (
                      <p className="text-xs" style={{ color: 'var(--ink-secondary)' }}>
                        {overview.description}
                      </p>
                    )}

                    <div className="flex flex-wrap items-center gap-1.5">
                      {Object.entries(overview.languages)
                        .slice(0, 6)
                        .map(([lang, count]) => (
                          <span
                            key={lang}
                            className="text-[11px] px-2 py-0.5 rounded-md font-medium"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-secondary)',
                            }}
                          >
                            {lang} ({count})
                          </span>
                        ))}
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={handleExplainEntireRepo}
                      disabled={explainingRepo}
                      className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 transition-opacity hover:opacity-92 disabled:opacity-50 cursor-pointer"
                      style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
                    >
                      {explainingRepo ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Sparkles className="w-3.5 h-3.5" />
                      )}
                      <span>{explainingRepo ? 'Explaining Files...' : 'Explain Every File'}</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleIndexRepoToKB}
                      disabled={indexingRepo}
                      className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                      style={{
                        backgroundColor: 'var(--bg-surface-2)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    >
                      {indexingRepo ? (
                        <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Database className="w-3.5 h-3.5" />
                      )}
                      <span>{indexingRepo ? 'Indexing...' : 'Index to Knowledge Base'}</span>
                    </button>

                    <button
                      type="button"
                      onClick={handleAskInChat}
                      className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        border: '1px solid var(--border-accent)',
                        color: 'var(--accent)',
                      }}
                    >
                      <MessageSquare className="w-3.5 h-3.5" />
                      <span>Ask in Chat</span>
                    </button>
                  </div>
                </div>

                {/* Split Pane: File Tree (Left) + Code / Walkthrough (Right) */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
                  {/* Left: Directory & File Tree */}
                  <div className="lg:col-span-4 surface-card rounded-2xl overflow-hidden flex flex-col max-h-[680px]">
                    <div
                      className="p-3 space-y-2 shrink-0"
                      style={{ borderBottom: '1px solid var(--border-subtle)' }}
                    >
                      <div className="relative">
                        <Search
                          className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2"
                          style={{ color: 'var(--ink-muted)' }}
                        />
                        <input
                          type="text"
                          value={fileFilter}
                          onChange={(e) => setFileFilter(e.target.value)}
                          placeholder="Filter files or languages..."
                          className="w-full pl-8 pr-3 py-1.5 rounded-lg text-xs focus:outline-none"
                          style={{
                            backgroundColor: 'var(--bg-surface-2)',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--ink-primary)',
                          }}
                        />
                      </div>
                    </div>

                    <div className="overflow-y-auto p-2 space-y-1 flex-1">
                      {groupedFiles.map(([dir, files]) => {
                        const isCollapsed = !!collapsedDirs[dir];
                        return (
                          <div key={dir} className="space-y-0.5">
                            <button
                              type="button"
                              onClick={() =>
                                setCollapsedDirs((prev) => ({ ...prev, [dir]: !prev[dir] }))
                              }
                              className="w-full flex items-center justify-between gap-2 px-2 py-1.5 rounded-lg text-xs font-semibold hover:opacity-85 cursor-pointer"
                              style={{ color: 'var(--ink-secondary)' }}
                            >
                              <span className="inline-flex items-center gap-1.5 truncate">
                                {isCollapsed ? (
                                  <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                                ) : (
                                  <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                                )}
                                <Folder
                                  className="w-3.5 h-3.5 shrink-0"
                                  style={{ color: 'var(--accent)' }}
                                />
                                <span className="truncate font-mono-tech text-[11.5px]">
                                  {dir}
                                </span>
                              </span>
                              <span
                                className="font-mono-tech text-[10px]"
                                style={{ color: 'var(--ink-muted)' }}
                              >
                                {files.length}
                              </span>
                            </button>

                            {!isCollapsed && (
                              <div className="pl-4 space-y-0.5">
                                {files.map((f) => {
                                  const isSelected = selectedFilePath === f.path;
                                  return (
                                    <button
                                      key={f.path}
                                      type="button"
                                      onClick={() => handleSelectFile(f.path)}
                                      className="w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg text-left text-xs transition-colors cursor-pointer"
                                      style={
                                        isSelected
                                          ? {
                                              backgroundColor: 'var(--accent-soft)',
                                              color: 'var(--accent)',
                                              fontWeight: 600,
                                            }
                                          : { color: 'var(--ink-primary)' }
                                      }
                                    >
                                      <span className="inline-flex items-center gap-1.5 truncate min-w-0">
                                        <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-70" />
                                        <span className="truncate font-mono-tech text-[11.5px]">
                                          {f.filename}
                                        </span>
                                      </span>
                                      <span
                                        className="font-mono-tech text-[10px] shrink-0"
                                        style={{ color: 'var(--ink-muted)' }}
                                      >
                                        {f.line_count}L
                                      </span>
                                    </button>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Right: Code Viewer OR All-Files Walkthrough */}
                  <div className="lg:col-span-8 surface-card rounded-2xl overflow-hidden flex flex-col min-h-[520px] max-h-[680px]">
                    <div
                      className="px-4 py-2.5 flex items-center justify-between gap-3 shrink-0"
                      style={{ borderBottom: '1px solid var(--border-subtle)' }}
                    >
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => setPaneTab('viewer')}
                          className="px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
                          style={
                            paneTab === 'viewer'
                              ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }
                              : { color: 'var(--ink-muted)' }
                          }
                        >
                          <FileCode2 className="w-3.5 h-3.5" />
                          <span>File Viewer</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => setPaneTab('walkthrough')}
                          className="px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
                          style={
                            paneTab === 'walkthrough'
                              ? { backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }
                              : { color: 'var(--ink-muted)' }
                          }
                        >
                          <Layers className="w-3.5 h-3.5" />
                          <span>
                            All Files Explained
                            {streamExplanations.length > 0 ? ` (${streamExplanations.length})` : ''}
                          </span>
                        </button>
                      </div>

                      {paneTab === 'viewer' && activeFile && (
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => openIssueModalForActiveFile()}
                            className="px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer transition-opacity hover:opacity-90"
                            style={{
                              backgroundColor: 'var(--danger-soft)',
                              border: '1px solid var(--danger-border)',
                              color: 'var(--danger)',
                            }}
                            title="Send an error or bug in this file directly to AutoOps AI via MCP"
                          >
                            <Bug className="w-3.5 h-3.5" />
                            <span>
                              {selectedLines
                                ? `Send L${selectedLines.start}${
                                    selectedLines.end !== selectedLines.start
                                      ? `–${selectedLines.end}`
                                      : ''
                                  } to AutoOps`
                                : 'Send to AutoOps'}
                            </span>
                          </button>

                          <button
                            type="button"
                            onClick={() => handleSelectFile(activeFile.file_path, undefined, undefined, true)}
                            disabled={explainingFile}
                            className="px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                            style={{
                              backgroundColor: 'var(--accent)',
                              color: 'var(--accent-ink)',
                            }}
                          >
                            {explainingFile ? (
                              <Loader2 className="w-3.5 h-3.5 animate-spin" />
                            ) : (
                              <Sparkles className="w-3.5 h-3.5" />
                            )}
                            <span>{explainingFile ? 'Explaining...' : 'Explain This File'}</span>
                          </button>

                          <button
                            type="button"
                            onClick={handleCopyCode}
                            className="p-1.5 rounded-lg cursor-pointer"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              color: 'var(--ink-secondary)',
                            }}
                            title="Copy code"
                          >
                            {copiedCode ? (
                              <Check className="w-3.5 h-3.5" style={{ color: 'var(--success)' }} />
                            ) : (
                              <Copy className="w-3.5 h-3.5" />
                            )}
                          </button>

                          <a
                            href={activeFile.blob_url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="p-1.5 rounded-lg"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              color: 'var(--ink-secondary)',
                            }}
                            title="Open on GitHub"
                          >
                            <ExternalLink className="w-3.5 h-3.5" />
                          </a>
                        </div>
                      )}
                    </div>

                    {/* Pane Content: File Viewer */}
                    {paneTab === 'viewer' && (
                      <div className="flex-1 overflow-y-auto p-4 space-y-4">
                        {fileLoading ? (
                          <div className="h-60 flex items-center justify-center gap-2 text-sm" style={{ color: 'var(--ink-muted)' }}>
                            <Loader2 className="w-4 h-4 animate-spin" style={{ color: 'var(--accent)' }} />
                            <span>Reading file...</span>
                          </div>
                        ) : activeFile ? (
                          <>
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span
                                className="font-mono-tech text-xs font-semibold"
                                style={{ color: 'var(--ink-primary)' }}
                              >
                                {activeFile.file_path}
                              </span>
                              <span className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>
                                {activeFile.language} · Lines {activeFile.start_line}–
                                {activeFile.end_line} of {activeFile.total_lines}
                              </span>
                            </div>

                            {/* Deep File Explanation Card */}
                            {activeFile.explanation && (
                              <div
                                className="rounded-xl p-4 space-y-2"
                                style={{
                                  backgroundColor: 'var(--accent-soft)',
                                  border: '1px solid var(--border-accent)',
                                }}
                              >
                                <div
                                  className="inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide"
                                  style={{ color: 'var(--accent)' }}
                                >
                                  <BookOpen className="w-3.5 h-3.5" />
                                  <span>AI File Explanation</span>
                                </div>
                                {renderSimpleMarkdown(activeFile.explanation)}
                              </div>
                            )}

                            {/* Selected Lines Action Banner OR Subtle Tip */}
                            {selectedLines ? (
                              <div
                                className="rounded-xl px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs"
                                style={{
                                  backgroundColor: 'var(--danger-soft)',
                                  border: '1px solid var(--danger-border)',
                                }}
                              >
                                <span
                                  className="font-medium inline-flex items-center gap-1.5"
                                  style={{ color: 'var(--danger)' }}
                                >
                                  <Bug className="w-3.5 h-3.5 shrink-0" />
                                  <span>
                                    Selected{' '}
                                    {selectedLines.start === selectedLines.end
                                      ? `Line ${selectedLines.start}`
                                      : `Lines ${selectedLines.start}–${selectedLines.end} (${
                                          selectedLines.end - selectedLines.start + 1
                                        } lines)`}
                                  </span>
                                </span>
                                <div className="flex items-center gap-2">
                                  <button
                                    type="button"
                                    onClick={() => openIssueModalForActiveFile()}
                                    className="px-2.5 py-1 rounded-lg text-[11px] font-semibold cursor-pointer"
                                    style={{ backgroundColor: 'var(--danger)', color: '#ffffff' }}
                                  >
                                    Send Issue to AutoOps AI
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => setSelectedLines(null)}
                                    className="px-2 py-1 rounded-lg text-[11px] font-medium cursor-pointer"
                                    style={{ color: 'var(--ink-secondary)' }}
                                  >
                                    Clear
                                  </button>
                                </div>
                              </div>
                            ) : (
                              <div
                                className="text-[11px] flex items-center justify-between gap-2"
                                style={{ color: 'var(--ink-muted)' }}
                              >
                                <span>
                                  Tip: Click any line number (Shift+click for a range) or hover the
                                  bug icon to report an error directly to AutoOps AI.
                                </span>
                              </div>
                            )}

                            {/* Numbered Source Code */}
                            <div
                              className="rounded-xl overflow-x-auto font-mono-tech text-[12px] leading-relaxed py-2"
                              style={{
                                backgroundColor: 'var(--bg-surface-2)',
                                border: '1px solid var(--border-subtle)',
                              }}
                            >
                              {activeFile.content.split('\n').map((line, i) => {
                                const lineNo = activeFile.start_line + i;
                                const isHighlighted =
                                  selectedLines !== null &&
                                  lineNo >= selectedLines.start &&
                                  lineNo <= selectedLines.end;
                                return (
                                  <div
                                    key={i}
                                    className="group flex items-start gap-2 px-2.5 transition-colors"
                                    style={
                                      isHighlighted
                                        ? {
                                            backgroundColor: 'var(--danger-soft)',
                                            borderLeft: '2px solid var(--danger)',
                                          }
                                        : { borderLeft: '2px solid transparent' }
                                    }
                                  >
                                    <button
                                      type="button"
                                      onClick={() => openIssueModalForActiveFile(lineNo, lineNo)}
                                      className="opacity-0 group-hover:opacity-100 focus:opacity-100 transition-opacity mt-0.5 shrink-0 cursor-pointer"
                                      style={{ color: 'var(--danger)' }}
                                      title={`Report error at line ${lineNo} to AutoOps AI`}
                                      aria-label={`Report error at line ${lineNo}`}
                                    >
                                      <Bug className="w-3 h-3" />
                                    </button>
                                    <button
                                      type="button"
                                      onClick={(e) => handleLineClick(lineNo, e.shiftKey)}
                                      className="select-none w-9 text-right shrink-0 cursor-pointer hover:underline"
                                      style={{
                                        color: isHighlighted ? 'var(--danger)' : 'var(--ink-muted)',
                                        opacity: isHighlighted ? 1 : 0.55,
                                        fontWeight: isHighlighted ? 700 : 400,
                                      }}
                                      title="Click to select line (Shift+click for range)"
                                    >
                                      {lineNo}
                                    </button>
                                    <span
                                      className="whitespace-pre flex-1"
                                      style={{ color: 'var(--ink-primary)' }}
                                    >
                                      {line}
                                    </span>
                                  </div>
                                );
                              })}
                            </div>
                          </>
                        ) : (
                          <div className="h-60 flex items-center justify-center text-sm" style={{ color: 'var(--ink-muted)' }}>
                            Select any file from the tree on the left to inspect or explain it.
                          </div>
                        )}
                      </div>
                    )}

                    {/* Pane Content: All-Files Walkthrough */}
                    {paneTab === 'walkthrough' && (
                      <div className="flex-1 overflow-y-auto p-4 space-y-4">
                        {explainingRepo && (
                          <div
                            className="rounded-xl p-3.5 space-y-2"
                            style={{
                              backgroundColor: 'var(--accent-soft)',
                              border: '1px solid var(--border-accent)',
                            }}
                          >
                            <div className="flex items-center justify-between text-xs font-semibold" style={{ color: 'var(--accent)' }}>
                              <span className="inline-flex items-center gap-2">
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                <span>{explainStatus || 'Analyzing repository files...'}</span>
                              </span>
                              <span className="font-mono-tech">
                                {explainProgress.done}/{explainProgress.total}
                              </span>
                            </div>
                            <div
                              className="h-1.5 rounded-full overflow-hidden"
                              style={{ backgroundColor: 'var(--bg-surface)' }}
                            >
                              <div
                                className="h-full rounded-full transition-all duration-300"
                                style={{
                                  backgroundColor: 'var(--accent)',
                                  width: `${
                                    explainProgress.total > 0
                                      ? Math.min(100, Math.round((explainProgress.done / explainProgress.total) * 100))
                                      : 8
                                  }%`,
                                }}
                              />
                            </div>
                          </div>
                        )}

                        {!explainingRepo && streamExplanations.length === 0 && (
                          <div className="h-60 flex flex-col items-center justify-center text-center gap-3">
                            <p className="text-sm max-w-md" style={{ color: 'var(--ink-secondary)' }}>
                              Click <strong>Explain Every File</strong> above to generate a complete
                              architecture overview plus an individual explanation for every file in{' '}
                              <code className="font-mono-tech">{overview.full_name}</code>.
                            </p>
                          </div>
                        )}

                        {fullExplainReport?.architecture_overview && (
                          <div
                            className="rounded-xl p-4 space-y-2"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                            }}
                          >
                            <div
                              className="text-xs font-bold uppercase tracking-wide inline-flex items-center gap-1.5"
                              style={{ color: 'var(--accent)' }}
                            >
                              <Layers className="w-3.5 h-3.5" />
                              <span>Architecture Overview</span>
                            </div>
                            {renderSimpleMarkdown(fullExplainReport.architecture_overview)}
                          </div>
                        )}

                        {streamExplanations.length > 0 && (
                          <div className="space-y-3">
                            <div className="relative">
                              <Search
                                className="w-3.5 h-3.5 absolute left-3 top-1/2 -translate-y-1/2"
                                style={{ color: 'var(--ink-muted)' }}
                              />
                              <input
                                type="text"
                                value={walkthroughSearch}
                                onChange={(e) => setWalkthroughSearch(e.target.value)}
                                placeholder="Search explained files, roles, or symbols..."
                                className="w-full pl-8 pr-3 py-2 rounded-xl text-xs focus:outline-none"
                                style={{
                                  backgroundColor: 'var(--bg-surface-2)',
                                  border: '1px solid var(--border-subtle)',
                                  color: 'var(--ink-primary)',
                                }}
                              />
                            </div>

                            <div className="space-y-2.5">
                              {displayedExplanations.map((item) => (
                                <div
                                  key={item.path}
                                  className="rounded-xl p-3.5 space-y-2"
                                  style={{
                                    backgroundColor: 'var(--bg-surface-2)',
                                    border: '1px solid var(--border-subtle)',
                                  }}
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex flex-wrap items-center gap-2 min-w-0">
                                      <button
                                        type="button"
                                        onClick={() => handleSelectFile(item.path)}
                                        className="font-mono-tech text-xs font-semibold hover:underline truncate cursor-pointer"
                                        style={{ color: 'var(--accent)' }}
                                      >
                                        {item.path}
                                      </button>
                                      <span
                                        className="text-[10.5px] font-semibold px-2 py-0.5 rounded-md"
                                        style={{
                                          backgroundColor: 'var(--accent-soft)',
                                          color: 'var(--accent)',
                                        }}
                                      >
                                        {item.role}
                                      </span>
                                    </div>
                                    <div className="flex items-center gap-2 shrink-0">
                                      <span
                                        className="font-mono-tech text-[10.5px]"
                                        style={{ color: 'var(--ink-muted)' }}
                                      >
                                        {item.language} · {item.line_count}L
                                      </span>
                                      <button
                                        type="button"
                                        onClick={() => openIssueModalForWalkthroughFile(item)}
                                        className="px-2 py-0.5 rounded-md text-[10.5px] font-semibold inline-flex items-center gap-1 cursor-pointer transition-opacity hover:opacity-90"
                                        style={{
                                          backgroundColor: 'var(--danger-soft)',
                                          border: '1px solid var(--danger-border)',
                                          color: 'var(--danger)',
                                        }}
                                        title={`Report an issue in ${item.path} to AutoOps AI`}
                                      >
                                        <Bug className="w-3 h-3" />
                                        <span>AutoOps</span>
                                      </button>
                                    </div>
                                  </div>

                                  <p
                                    className="text-xs leading-relaxed"
                                    style={{ color: 'var(--ink-secondary)' }}
                                  >
                                    {item.summary}
                                  </p>

                                  {(item.key_symbols.length > 0 || item.dependencies.length > 0) && (
                                    <div className="flex flex-wrap gap-1.5 pt-0.5">
                                      {item.key_symbols.slice(0, 6).map((sym) => (
                                        <span
                                          key={sym}
                                          className="font-mono-tech text-[10.5px] px-1.5 py-0.5 rounded"
                                          style={{
                                            backgroundColor: 'var(--bg-surface)',
                                            border: '1px solid var(--border-subtle)',
                                            color: 'var(--ink-primary)',
                                          }}
                                        >
                                          {sym}
                                        </span>
                                      ))}
                                    </div>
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
              </div>
            )}
          </div>
        )}

        {/* ================================================================= */}
        {/* TAB 2: UNIVERSAL PLUGGABLE MCP SERVERS HUB                        */}
        {/* ================================================================= */}
        {topTab === 'servers' && (
          <div className="space-y-5">
            <div className="surface-card rounded-2xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div className="space-y-1">
                <h2 className="font-display text-base font-bold">
                  Universal MCP Server Hub
                </h2>
                <p className="text-xs max-w-2xl" style={{ color: 'var(--ink-secondary)' }}>
                  Plug in any Model Context Protocol server — remote Streamable HTTP, SSE, or local
                  Stdio (GitHub, Notion, Linear, Slack, Postgres, Filesystem, or your own custom
                  servers). Tools are discovered automatically without impacting document RAG
                  accuracy.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  setShowAddForm((v) => !v);
                  setServerError(null);
                }}
                className="px-4 py-2.5 rounded-xl text-xs font-semibold inline-flex items-center gap-2 shrink-0 cursor-pointer"
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
              >
                {showAddForm ? <X className="w-4 h-4" /> : <Plus className="w-4 h-4" />}
                <span>{showAddForm ? 'Close Form' : 'Add MCP Server'}</span>
              </button>
            </div>

            {serverError && (
              <div
                className="flex items-start gap-2.5 px-4 py-3 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--danger-soft)',
                  border: '1px solid var(--danger-border)',
                  color: 'var(--danger)',
                }}
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{serverError}</span>
              </div>
            )}

            {serverNotice && (
              <div
                className="flex items-start gap-2.5 px-4 py-3 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--success-soft)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--success)',
                }}
              >
                <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{serverNotice}</span>
              </div>
            )}

            {/* Add Any MCP Server Form */}
            {showAddForm && (
              <form
                onSubmit={handleCreateServer}
                className="surface-card rounded-2xl p-5 space-y-4"
                style={{ borderColor: 'var(--border-accent)' }}
              >
                <div className="space-y-2">
                  <div className="text-xs font-semibold" style={{ color: 'var(--ink-secondary)' }}>
                    Quick Templates (or configure any custom MCP server below)
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {SERVER_PRESETS.map((p) => (
                      <button
                        key={p.label}
                        type="button"
                        onClick={() => applyPreset(p)}
                        className="px-2.5 py-1 rounded-lg text-xs font-medium cursor-pointer transition-colors"
                        style={{
                          backgroundColor: 'var(--bg-surface-2)',
                          border: '1px solid var(--border-subtle)',
                          color: 'var(--ink-primary)',
                        }}
                      >
                        {p.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Server Name</label>
                    <input
                      type="text"
                      required
                      value={formName}
                      onChange={(e) => setFormName(e.target.value)}
                      placeholder="e.g. Notion, Linear, Custom API"
                      className="w-full px-3 py-2 rounded-xl text-sm focus:outline-none"
                      style={{
                        backgroundColor: 'var(--bg-surface-2)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    />
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Transport Protocol</label>
                    <select
                      value={formTransport}
                      onChange={(e) =>
                        setFormTransport(e.target.value as 'streamable_http' | 'sse' | 'stdio')
                      }
                      className="w-full px-3 py-2 rounded-xl text-sm focus:outline-none"
                      style={{
                        backgroundColor: 'var(--bg-surface-2)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    >
                      <option value="streamable_http">Streamable HTTP (Remote URL)</option>
                      <option value="sse">SSE (Legacy Remote URL)</option>
                      <option value="stdio">Stdio (Local Command / npx / uvx)</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-xs font-semibold">Description (helps AI route)</label>
                    <input
                      type="text"
                      value={formDesc}
                      onChange={(e) => setFormDesc(e.target.value)}
                      placeholder="What platform/data does it access?"
                      className="w-full px-3 py-2 rounded-xl text-sm focus:outline-none"
                      style={{
                        backgroundColor: 'var(--bg-surface-2)',
                        border: '1px solid var(--border-subtle)',
                        color: 'var(--ink-primary)',
                      }}
                    />
                  </div>
                </div>

                {formTransport !== 'stdio' ? (
                  <div className="space-y-3">
                    <div className="space-y-1">
                      <label className="text-xs font-semibold">MCP Server Endpoint URL</label>
                      <input
                        type="url"
                        required
                        value={formUrl}
                        onChange={(e) => setFormUrl(e.target.value)}
                        placeholder="https://example.com/mcp"
                        className="w-full px-3 py-2 rounded-xl text-sm font-mono-tech focus:outline-none"
                        style={{
                          backgroundColor: 'var(--bg-surface-2)',
                          border: '1px solid var(--border-subtle)',
                          color: 'var(--ink-primary)',
                        }}
                      />
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <label className="text-xs font-semibold">
                          Auth / Custom HTTP Headers (optional, stored securely)
                        </label>
                        <button
                          type="button"
                          onClick={() => setFormHeaders((prev) => [...prev, { key: '', value: '' }])}
                          className="text-xs font-medium cursor-pointer"
                          style={{ color: 'var(--accent)' }}
                        >
                          + Add Header
                        </button>
                      </div>
                      {formHeaders.map((row, idx) => (
                        <div key={idx} className="grid grid-cols-12 gap-2">
                          <input
                            type="text"
                            value={row.key}
                            onChange={(e) =>
                              setFormHeaders((prev) =>
                                prev.map((r, i) => (i === idx ? { ...r, key: e.target.value } : r)),
                              )
                            }
                            placeholder="Header name (e.g. Authorization)"
                            className="col-span-5 px-3 py-1.5 rounded-lg text-xs font-mono-tech focus:outline-none"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                          <input
                            type="password"
                            value={row.value}
                            onChange={(e) =>
                              setFormHeaders((prev) =>
                                prev.map((r, i) =>
                                  i === idx ? { ...r, value: e.target.value } : r,
                                ),
                              )
                            }
                            placeholder="Header value (e.g. Bearer secret...)"
                            className="col-span-6 px-3 py-1.5 rounded-lg text-xs font-mono-tech focus:outline-none"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setFormHeaders((prev) =>
                                prev.length > 1 ? prev.filter((_, i) => i !== idx) : [{ key: '', value: '' }],
                              )
                            }
                            className="col-span-1 flex items-center justify-center rounded-lg cursor-pointer"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                      <div className="space-y-1">
                        <label className="text-xs font-semibold">Command</label>
                        <input
                          type="text"
                          required
                          value={formCommand}
                          onChange={(e) => setFormCommand(e.target.value)}
                          placeholder="npx, uvx, python"
                          className="w-full px-3 py-2 rounded-xl text-sm font-mono-tech focus:outline-none"
                          style={{
                            backgroundColor: 'var(--bg-surface-2)',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--ink-primary)',
                          }}
                        />
                      </div>
                      <div className="md:col-span-2 space-y-1">
                        <label className="text-xs font-semibold">Arguments (space-separated)</label>
                        <input
                          type="text"
                          value={formArgs}
                          onChange={(e) => setFormArgs(e.target.value)}
                          placeholder="-y @modelcontextprotocol/server-filesystem ./"
                          className="w-full px-3 py-2 rounded-xl text-sm font-mono-tech focus:outline-none"
                          style={{
                            backgroundColor: 'var(--bg-surface-2)',
                            border: '1px solid var(--border-subtle)',
                            color: 'var(--ink-primary)',
                          }}
                        />
                      </div>
                    </div>

                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <label className="text-xs font-semibold">
                          Environment Variables (optional, stored securely)
                        </label>
                        <button
                          type="button"
                          onClick={() => setFormEnv((prev) => [...prev, { key: '', value: '' }])}
                          className="text-xs font-medium cursor-pointer"
                          style={{ color: 'var(--accent)' }}
                        >
                          + Add Env Var
                        </button>
                      </div>
                      {formEnv.map((row, idx) => (
                        <div key={idx} className="grid grid-cols-12 gap-2">
                          <input
                            type="text"
                            value={row.key}
                            onChange={(e) =>
                              setFormEnv((prev) =>
                                prev.map((r, i) => (i === idx ? { ...r, key: e.target.value } : r)),
                              )
                            }
                            placeholder="ENV_KEY"
                            className="col-span-5 px-3 py-1.5 rounded-lg text-xs font-mono-tech focus:outline-none"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                          <input
                            type="password"
                            value={row.value}
                            onChange={(e) =>
                              setFormEnv((prev) =>
                                prev.map((r, i) =>
                                  i === idx ? { ...r, value: e.target.value } : r,
                                ),
                              )
                            }
                            placeholder="Value"
                            className="col-span-6 px-3 py-1.5 rounded-lg text-xs font-mono-tech focus:outline-none"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                          <button
                            type="button"
                            onClick={() =>
                              setFormEnv((prev) =>
                                prev.length > 1 ? prev.filter((_, i) => i !== idx) : [{ key: '', value: '' }],
                              )
                            }
                            className="col-span-1 flex items-center justify-center rounded-lg cursor-pointer"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="flex items-center justify-end gap-2 pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setShowAddForm(false);
                      resetAddForm();
                    }}
                    className="px-4 py-2 rounded-xl text-xs font-medium cursor-pointer"
                    style={{ color: 'var(--ink-secondary)' }}
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={savingServer}
                    className="px-5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 cursor-pointer disabled:opacity-50"
                    style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
                  >
                    {savingServer && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                    <span>Connect &amp; Discover Tools</span>
                  </button>
                </div>
              </form>
            )}

            {/* Registered MCP Servers List */}
            <div className="space-y-3">
              {mcpServers.map((srv) => {
                const isExpanded = expandedServerId === srv.server_id;
                const isBusy = busyServerId === srv.server_id;
                const statusTone =
                  srv.status === 'connected'
                    ? { bg: 'var(--success-soft)', color: 'var(--success)', label: 'Connected' }
                    : srv.status === 'error'
                      ? { bg: 'var(--danger-soft)', color: 'var(--danger)', label: 'Error' }
                      : srv.status === 'disabled'
                        ? { bg: 'var(--bg-surface-2)', color: 'var(--ink-muted)', label: 'Disabled' }
                        : { bg: 'var(--warning-soft)', color: 'var(--warning)', label: 'Configured' };

                return (
                  <div key={srv.server_id} className="surface-card rounded-2xl overflow-hidden">
                    <div className="p-4 sm:p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-display text-sm font-bold">{srv.name}</span>
                          <span
                            className="text-[10.5px] font-semibold px-2 py-0.5 rounded-full"
                            style={{ backgroundColor: statusTone.bg, color: statusTone.color }}
                          >
                            {statusTone.label}
                          </span>
                          <span
                            className="font-mono-tech text-[10.5px] px-2 py-0.5 rounded-md"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-secondary)',
                            }}
                          >
                            {transportLabel(srv.transport)}
                          </span>
                          <span className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>
                            {srv.tools.length} {srv.tools.length === 1 ? 'tool' : 'tools'}
                          </span>
                          {srv.has_credentials && (
                            <span
                              className="inline-flex items-center gap-1 text-[10.5px] font-medium px-2 py-0.5 rounded-md"
                              style={{
                                backgroundColor: 'var(--accent-soft)',
                                color: 'var(--accent)',
                              }}
                            >
                              <KeyRound className="w-3 h-3" />
                              <span>Auth configured</span>
                            </span>
                          )}
                        </div>

                        {srv.description && (
                          <p className="text-xs" style={{ color: 'var(--ink-secondary)' }}>
                            {srv.description}
                          </p>
                        )}

                        {srv.url && (
                          <p
                            className="font-mono-tech text-[11px] truncate"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            {srv.url}
                          </p>
                        )}
                        {srv.command && (
                          <p
                            className="font-mono-tech text-[11px] truncate"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            {srv.command} {srv.args.join(' ')}
                          </p>
                        )}
                        {srv.last_error && (
                          <p className="text-xs" style={{ color: 'var(--danger)' }}>
                            {srv.last_error}
                          </p>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2 shrink-0">
                        {srv.is_builtin && (
                          <button
                            type="button"
                            onClick={() => setEditingGithubPat((v) => !v)}
                            className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          >
                            <KeyRound className="w-3.5 h-3.5" />
                            <span>{srv.has_credentials ? 'Update PAT' : 'Add Private PAT'}</span>
                          </button>
                        )}

                        {!srv.is_builtin && (
                          <button
                            type="button"
                            onClick={() => handleTestServer(srv)}
                            disabled={isBusy}
                            className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                            style={{
                              backgroundColor: 'var(--bg-surface-2)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          >
                            <RefreshCw className={`w-3.5 h-3.5 ${isBusy ? 'animate-spin' : ''}`} />
                            <span>Refresh Tools</span>
                          </button>
                        )}

                        <button
                          type="button"
                          onClick={() => handleToggleServer(srv)}
                          disabled={isBusy}
                          className="px-3 py-1.5 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50"
                          style={
                            srv.enabled
                              ? {
                                  backgroundColor: 'var(--accent-soft)',
                                  color: 'var(--accent)',
                                  border: '1px solid var(--border-accent)',
                                }
                              : {
                                  backgroundColor: 'var(--bg-surface-2)',
                                  color: 'var(--ink-muted)',
                                  border: '1px solid var(--border-subtle)',
                                }
                          }
                        >
                          {srv.enabled ? 'Enabled' : 'Disabled'}
                        </button>

                        <button
                          type="button"
                          onClick={() =>
                            setExpandedServerId(isExpanded ? null : srv.server_id)
                          }
                          className="p-1.5 rounded-lg cursor-pointer"
                          style={{
                            backgroundColor: 'var(--bg-surface-2)',
                            color: 'var(--ink-secondary)',
                          }}
                          title="Inspect discovered tools"
                        >
                          {isExpanded ? (
                            <ChevronDown className="w-4 h-4" />
                          ) : (
                            <ChevronRight className="w-4 h-4" />
                          )}
                        </button>

                        {!srv.is_builtin && (
                          <button
                            type="button"
                            onClick={() => handleDeleteServer(srv)}
                            disabled={isBusy}
                            className="p-1.5 rounded-lg cursor-pointer disabled:opacity-40"
                            style={{ color: 'var(--danger)' }}
                            title="Delete MCP server"
                          >
                            <Trash2 className="w-4 h-4" />
                          </button>
                        )}
                      </div>
                    </div>

                    {/* Built-in GitHub PAT Configuration Drawer */}
                    {srv.is_builtin && editingGithubPat && (
                      <div
                        className="px-5 py-4 space-y-3"
                        style={{
                          backgroundColor: 'var(--bg-surface-2)',
                          borderTop: '1px solid var(--border-subtle)',
                        }}
                      >
                        <p className="text-xs" style={{ color: 'var(--ink-secondary)' }}>
                          Save a GitHub Personal Access Token (PAT with <code>repo</code> read
                          access) to explore private repositories and raise GitHub rate limits to
                          5,000 req/hr. Tokens are stored per-user in Neon PostgreSQL and never
                          shown again.
                        </p>
                        <div className="flex flex-col sm:flex-row gap-2">
                          <input
                            type="password"
                            value={savedGithubPatInput}
                            onChange={(e) => setSavedGithubPatInput(e.target.value)}
                            placeholder="github_pat_... or ghp_..."
                            className="flex-1 px-3 py-2 rounded-xl text-xs font-mono-tech focus:outline-none"
                            style={{
                              backgroundColor: 'var(--bg-surface)',
                              border: '1px solid var(--border-subtle)',
                              color: 'var(--ink-primary)',
                            }}
                          />
                          <button
                            type="button"
                            onClick={() => handleSaveGithubPat(false)}
                            disabled={!savedGithubPatInput.trim() || isBusy}
                            className="px-4 py-2 rounded-xl text-xs font-semibold cursor-pointer disabled:opacity-45"
                            style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
                          >
                            Save PAT
                          </button>
                          {srv.has_credentials && (
                            <button
                              type="button"
                              onClick={() => handleSaveGithubPat(true)}
                              disabled={isBusy}
                              className="px-3 py-2 rounded-xl text-xs font-medium cursor-pointer"
                              style={{ color: 'var(--danger)' }}
                            >
                              Clear Token
                            </button>
                          )}
                        </div>
                      </div>
                    )}

                    {/* Expanded Discovered Tools + Interactive Tester */}
                    {isExpanded && (
                      <div
                        className="px-5 py-4 space-y-3"
                        style={{
                          backgroundColor: 'var(--bg-surface-2)',
                          borderTop: '1px solid var(--border-subtle)',
                        }}
                      >
                        <div className="flex items-center justify-between">
                          <span
                            className="text-xs font-bold uppercase tracking-wide inline-flex items-center gap-1.5"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            <Terminal className="w-3.5 h-3.5" />
                            <span>Discovered MCP Tools ({srv.tools.length})</span>
                          </span>
                        </div>

                        {srv.tools.length === 0 ? (
                          <p className="text-xs" style={{ color: 'var(--ink-muted)' }}>
                            No tools discovered yet. Click <strong>Refresh Tools</strong> to query
                            the MCP server.
                          </p>
                        ) : (
                          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                            {srv.tools.map((tool) => {
                              const tKey = `${srv.server_id}:${tool.name}`;
                              const isTesting = testingToolKey === tKey;
                              return (
                                <div
                                  key={tKey}
                                  className="rounded-xl p-3 space-y-2"
                                  style={{
                                    backgroundColor: 'var(--bg-surface)',
                                    border: '1px solid var(--border-subtle)',
                                  }}
                                >
                                  <div className="flex items-center justify-between gap-2">
                                    <code
                                      className="font-mono-tech text-xs font-semibold"
                                      style={{ color: 'var(--accent)' }}
                                    >
                                      {tool.name}
                                    </code>
                                    <button
                                      type="button"
                                      onClick={() => {
                                        if (isTesting) {
                                          setTestingToolKey(null);
                                          setToolOutput(null);
                                        } else {
                                          setTestingToolKey(tKey);
                                          setToolOutput(null);
                                          const props =
                                            (tool.input_schema?.properties as Record<string, unknown>) ||
                                            {};
                                          const template: Record<string, string> = {};
                                          for (const k of Object.keys(props).slice(0, 3)) {
                                            template[k] = '';
                                          }
                                          setToolArgsJson(JSON.stringify(template, null, 2));
                                        }
                                      }}
                                      className="text-[11px] font-medium inline-flex items-center gap-1 cursor-pointer"
                                      style={{ color: 'var(--ink-secondary)' }}
                                    >
                                      <Play className="w-3 h-3" />
                                      <span>{isTesting ? 'Close' : 'Test'}</span>
                                    </button>
                                  </div>
                                  <p
                                    className="text-[11.5px] leading-relaxed"
                                    style={{ color: 'var(--ink-secondary)' }}
                                  >
                                    {tool.description || 'MCP tool'}
                                  </p>

                                  {isTesting && (
                                    <div className="space-y-2 pt-1">
                                      <textarea
                                        rows={3}
                                        value={toolArgsJson}
                                        onChange={(e) => setToolArgsJson(e.target.value)}
                                        className="w-full p-2 rounded-lg font-mono-tech text-[11px] focus:outline-none"
                                        style={{
                                          backgroundColor: 'var(--bg-surface-2)',
                                          border: '1px solid var(--border-subtle)',
                                          color: 'var(--ink-primary)',
                                        }}
                                      />
                                      <button
                                        type="button"
                                        onClick={() => handleRunTestTool(srv.server_id, tool.name)}
                                        disabled={toolRunning}
                                        className="px-3 py-1.5 rounded-lg text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                                        style={{
                                          backgroundColor: 'var(--accent)',
                                          color: 'var(--accent-ink)',
                                        }}
                                      >
                                        {toolRunning && <Loader2 className="w-3 h-3 animate-spin" />}
                                        <span>Execute Tool</span>
                                      </button>

                                      {toolOutput && (
                                        <pre
                                          className="p-2.5 rounded-lg font-mono-tech text-[11px] max-h-48 overflow-auto whitespace-pre-wrap"
                                          style={{
                                            backgroundColor: 'var(--bg-surface-2)',
                                            border: `1px solid ${
                                              toolOutput.is_error
                                                ? 'var(--danger-border)'
                                                : 'var(--border-subtle)'
                                            }`,
                                            color: toolOutput.is_error
                                              ? 'var(--danger)'
                                              : 'var(--ink-primary)',
                                          }}
                                        >
                                          {toolOutput.content.slice(0, 2500)}
                                        </pre>
                                      )}
                                    </div>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Direct File Issue -> AutoOps AI (or any MCP server) Modal */}
      <SendIssueModal
        open={issueModalContext !== null}
        context={issueModalContext}
        mcpServers={mcpServers}
        onClose={() => setIssueModalContext(null)}
        onConnectAutoOps={handleConnectAutoOpsShortcut}
      />
    </div>
  );
}
