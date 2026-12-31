/**
 * ============================================================================
 * DOCUMENT LIBRARY SIDEBAR (Upload, Chunking Selector, Chunk Inspector)
 * ============================================================================
 * Lets users:
 * - Upload PDF / DOCX / Markdown / HTML / TXT with selectable Chunking Strategy
 *   (`parent_child`, `recursive`, `semantic`, `fixed`) & Contextual Enrichment
 * - Load the built-in sample handbooks in one click
 * - Filter RAG search scope to specific checked documents
 * - Inspect real Parent & Child chunks (seeing Contextual Enrichment live!)
 */

import { useRef, useState } from 'react';
import {
  CheckSquare,
  Database,
  Eye,
  FileText,
  Loader2,
  Sparkles,
  Square,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  ChunkingStrategy,
  DocumentChunksResponse,
  DocumentRecord,
  SystemInfo,
} from '../types/rag';

interface SidebarProps {
  documents: DocumentRecord[];
  selectedDocIds: string[];
  systemInfo: SystemInfo | null;
  onToggleDocScope: (docId: string) => void;
  onRefresh: () => Promise<void>;
}

export function Sidebar({
  documents,
  selectedDocIds,
  systemInfo,
  onToggleDocScope,
  onRefresh,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [strategy, setStrategy] = useState<ChunkingStrategy>('parent_child');
  const [contextual, setContextual] = useState(true);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inspected, setInspected] = useState<DocumentChunksResponse | null>(null);

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      for (const file of Array.from(files)) {
        const res = await api.uploadDocument(file, strategy, contextual);
        const msg = res.deduplicated
          ? `${res.document.filename}: already indexed (deduplicated).`
          : `Indexed ${res.document.filename} (${res.document.child_chunk_count} child chunks in ${res.duration_ms.toFixed(0)}ms).`;
        setNotice(res.warnings.length ? `${msg} Warning: ${res.warnings[0]}` : msg);
      }
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed');
    } finally {
      setBusy(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleLoadSamples = async () => {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.loadSampleDocuments(strategy);
      setNotice(`Loaded ${res.length} sample handbook(s) using '${strategy}' chunking!`);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load samples');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (docId: string, filename: string) => {
    setBusy(true);
    setError(null);
    try {
      await api.deleteDocument(docId);
      setNotice(`Deleted ${filename} from Qdrant, BM25, and Neon PostgreSQL.`);
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed');
    } finally {
      setBusy(false);
    }
  };

  const handleInspect = async (docId: string) => {
    try {
      const data = await api.inspectChunks(docId);
      setInspected(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to inspect chunks');
    }
  };

  return (
    <>
      <aside className="w-80 border-r border-slate-800 bg-slate-900/70 flex flex-col h-full shrink-0">
        {/* Upload & Ingestion Controls */}
        <div className="p-4 border-b border-slate-800 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Document Ingestion
            </h2>
            <span className="text-[10px] font-mono text-slate-500">
              PDF · DOCX · MD · HTML · TXT
            </span>
          </div>

          <div className="space-y-2">
            <label className="block text-[11px] text-slate-400">
              Chunking Strategy
              <select
                value={strategy}
                onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
                className="mt-1 w-full rounded-lg bg-slate-950 border border-slate-800 px-2.5 py-1.5 text-xs text-slate-100 focus:outline-none focus:border-indigo-500"
              >
                <option value="parent_child">Parent-Child (Small-to-Big)</option>
                <option value="recursive">Recursive Structure-Aware</option>
                <option value="semantic">Semantic Breakpoint Splitting</option>
                <option value="fixed">Fixed Token Windows</option>
              </select>
            </label>

            <label className="flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={contextual}
                onChange={(e) => setContextual(e.target.checked)}
                className="accent-indigo-500 rounded"
              />
              <span>Contextual Retrieval Enrichment</span>
            </label>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.md,.markdown,.txt,.html,.htm"
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files)}
          />

          <div className="flex gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-xs font-semibold text-white transition-colors cursor-pointer"
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
              Upload File
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={handleLoadSamples}
              className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-xs font-medium text-slate-200 border border-slate-700 flex items-center gap-1.5 transition-colors cursor-pointer"
              title="Load built-in RAG & Summarization sample guides"
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              Samples
            </button>
          </div>

          {notice && (
            <p className="text-[11px] text-emerald-300 bg-emerald-500/10 border border-emerald-500/25 rounded-lg p-2">
              {notice}
            </p>
          )}
          {error && (
            <p className="text-[11px] text-rose-300 bg-rose-500/10 border border-rose-500/25 rounded-lg p-2">
              {error}
            </p>
          )}
        </div>

        {/* Indexed Documents List */}
        <div className="flex-1 overflow-y-auto p-3 space-y-2">
          <div className="flex items-center justify-between px-1">
            <span className="text-xs font-semibold text-slate-300">
              Knowledge Base ({documents.length})
            </span>
            <span className="text-[10px] text-slate-500">
              {selectedDocIds.length === 0 ? 'Searching all' : `Scoped to ${selectedDocIds.length}`}
            </span>
          </div>

          {documents.length === 0 ? (
            <div className="rounded-xl border border-dashed border-slate-800 p-5 text-center space-y-2">
              <FileText className="w-7 h-7 text-slate-600 mx-auto" />
              <p className="text-xs text-slate-400">
                No documents indexed yet. Upload a PDF/DOCX/MD file or click{' '}
                <strong className="text-slate-200">Samples</strong> to load the built-in RAG guides.
              </p>
            </div>
          ) : (
            documents.map((doc) => {
              const checked = selectedDocIds.includes(doc.doc_id);
              return (
                <div
                  key={doc.doc_id}
                  className={`rounded-xl border p-3 transition-colors ${
                    checked
                      ? 'border-indigo-500/50 bg-indigo-500/10'
                      : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                  }`}
                >
                  <div className="flex items-start gap-2">
                    <button
                      type="button"
                      onClick={() => onToggleDocScope(doc.doc_id)}
                      className="mt-0.5 text-slate-400 hover:text-indigo-400 cursor-pointer"
                      title="Filter search scope to this document"
                    >
                      {checked ? (
                        <CheckSquare className="w-4 h-4 text-indigo-400" />
                      ) : (
                        <Square className="w-4 h-4" />
                      )}
                    </button>
                    <div className="flex-1 min-w-0">
                      <p className="text-xs font-semibold text-slate-100 truncate" title={doc.filename}>
                        {doc.filename}
                      </p>
                      <div className="flex flex-wrap gap-1.5 mt-1.5 text-[10px] font-mono text-slate-400">
                        <span className="px-1.5 py-0.5 rounded bg-slate-800">{doc.chunking_strategy}</span>
                        <span className="px-1.5 py-0.5 rounded bg-slate-800">{doc.page_count}p</span>
                        <span className="px-1.5 py-0.5 rounded bg-slate-800">
                          {doc.parent_chunk_count}P / {doc.child_chunk_count}C
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-slate-800">
                          {doc.total_tokens.toLocaleString()} tok
                        </span>
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center justify-end gap-1.5 mt-2 pt-2 border-t border-slate-800/70">
                    <button
                      type="button"
                      onClick={() => handleInspect(doc.doc_id)}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] text-slate-300 hover:bg-slate-800 cursor-pointer"
                    >
                      <Eye className="w-3 h-3" />
                      Chunks
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDelete(doc.doc_id, doc.filename)}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded text-[11px] text-rose-400 hover:bg-rose-500/10 cursor-pointer"
                    >
                      <Trash2 className="w-3 h-3" />
                      Delete
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Footer Live Index Status */}
        {systemInfo && (
          <div className="p-3 border-t border-slate-800 bg-slate-950/70 text-[11px] text-slate-400 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-slate-300 font-medium truncate">
                <Database className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                {systemInfo.llm_provider} · {systemInfo.llm_model}
              </span>
            </div>
            <div className="flex flex-wrap gap-1 font-mono text-[10px]">
              <span className="px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                DB: {systemInfo.database_backend ?? 'postgres'}
              </span>
              <span className="px-1.5 py-0.5 rounded bg-rose-500/10 text-rose-300 border border-rose-500/20">
                Cache: {systemInfo.cache_backend ?? 'redis'}
              </span>
              {systemInfo.prompt_caching_enabled && (
                <span className="px-1.5 py-0.5 rounded bg-indigo-500/10 text-indigo-300 border border-indigo-500/20">
                  KV Cache ON
                </span>
              )}
            </div>
            <div className="flex justify-between font-mono text-[10px] text-slate-500">
              <span>Qdrant: {systemInfo.vector_points_count} vecs</span>
              <span>BM25: {systemInfo.bm25_chunks_count}</span>
              <span>Emb: {systemInfo.embedding_dim}d</span>
            </div>
          </div>
        )}
      </aside>

      {/* Chunk Inspector Modal (See Contextual Enrichment & Parent/Child chunks!) */}
      {inspected && (
        <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-6">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-4xl w-full max-h-[85vh] flex flex-col overflow-hidden shadow-2xl">
            <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  Chunk Inspector — {inspected.document.filename}
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Strategy: <span className="font-mono text-indigo-300">{inspected.document.chunking_strategy}</span> ·{' '}
                  {inspected.parent_chunks.length} Parent Chunks · {inspected.child_chunks.length} Child Chunks
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspected(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:bg-slate-800 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-5 space-y-3">
              {inspected.child_chunks.map((c) => (
                <div key={c.chunk_id} className="rounded-xl border border-slate-800 bg-slate-950 p-3.5 space-y-2">
                  <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                    <span>
                      Child #{c.chunk_index + 1} · {c.section_title} · p.{c.page_number}
                    </span>
                    <span>{c.token_count} tokens</span>
                  </div>
                  <div className="text-[11px] font-mono text-indigo-300 bg-indigo-500/10 border border-indigo-500/20 rounded p-2 whitespace-pre-wrap">
                    {c.enriched_text}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
