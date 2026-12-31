/**
 * ============================================================================
 * ARCHIVAL FOLIO SIDEBAR (Drag-and-Drop Ingestion + Index Cards + Live Infra)
 * ============================================================================
 * Styled like a curated editorial archive drawer:
 * - True Drag & Drop document ingestion pad with visual drop states
 * - File-type color spines (PDF Vermilion, MD Pine, DOCX Marine, TXT Ochre)
 * - Side-by-side Chunk Specimen Inspector modal (raw vs Contextual Retrieval)
 * - Live Neon PostgreSQL, Upstash Redis, KV Prompt Cache, Qdrant & BM25 dock
 */

import { useEffect, useRef, useState } from 'react';
import {
  BookMarked,
  Check,
  Database,
  Eye,
  FileUp,
  FolderOpen,
  Layers,
  Loader2,
  Trash2,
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
  onClearDocScope: () => void;
  onRefresh: () => Promise<void>;
}

function fileSpineColor(fileType: string): { bar: string; label: string } {
  const ft = fileType.toLowerCase();
  if (ft.includes('pdf')) return { bar: 'var(--accent)', label: 'PDF' };
  if (ft.includes('md') || ft.includes('markdown')) return { bar: 'var(--pine)', label: 'MD' };
  if (ft.includes('doc')) return { bar: 'var(--marine)', label: 'DOCX' };
  if (ft.includes('htm')) return { bar: 'var(--ochre)', label: 'HTML' };
  return { bar: 'var(--ochre)', label: 'TXT' };
}

export function Sidebar({
  documents,
  selectedDocIds,
  systemInfo,
  onToggleDocScope,
  onClearDocScope,
  onRefresh,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [strategy, setStrategy] = useState<ChunkingStrategy>('parent_child');
  const [contextual, setContextual] = useState(true);
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inspected, setInspected] = useState<DocumentChunksResponse | null>(null);

  useEffect(() => {
    if (!inspected) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setInspected(null);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [inspected]);

  const handleFileUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      for (const file of Array.from(files)) {
        const res = await api.uploadDocument(file, strategy, contextual);
        const msg = res.deduplicated
          ? `${res.document.filename}: already archived (SHA-256 deduplicated).`
          : `Archived ${res.document.filename} — ${res.document.child_chunk_count} child chunks in ${res.duration_ms.toFixed(0)}ms.`;
        setNotice(res.warnings.length ? `${msg} Guardrail: ${res.warnings[0]}` : msg);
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
      setNotice(`Archived ${res.length} reference monograph(s) (${strategy}).`);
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
      setNotice(`Purged ${filename} from Neon Postgres, Qdrant & BM25.`);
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
      <aside
        className="w-[316px] flex flex-col h-full shrink-0"
        style={{
          backgroundColor: 'var(--bg-tray)',
          borderRight: '1px solid var(--border-subtle)',
        }}
      >
        {/* Ingestion Atelier Pad */}
        <div
          className="p-4 space-y-3"
          style={{ borderBottom: '1px solid var(--border-subtle)' }}
        >
          <div className="flex items-center justify-between">
            <span
              className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.16em]"
              style={{ color: 'var(--ink-muted)' }}
            >
              Archive Intake
            </span>
            <span
              className="font-mono-tech text-[9.5px] uppercase"
              style={{ color: 'var(--ink-faint)' }}
            >
              PDF · DOCX · MD · TXT
            </span>
          </div>

          {/* Drag-and-Drop Intake Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFileUpload(e.dataTransfer.files);
            }}
            onClick={() => !busy && fileInputRef.current?.click()}
            className="rounded-xl p-3.5 text-center transition-all cursor-pointer"
            style={{
              backgroundColor: dragging ? 'var(--accent-soft)' : 'var(--bg-surface)',
              border: dragging
                ? '1.5px dashed var(--accent)'
                : '1.5px dashed var(--border-strong)',
            }}
          >
            <div className="flex items-center justify-center gap-2">
              {busy ? (
                <Loader2 className="w-4 h-4 animate-spin" style={{ color: 'var(--accent)' }} />
              ) : (
                <FileUp className="w-4 h-4" style={{ color: 'var(--accent)' }} />
              )}
              <span className="text-xs font-semibold" style={{ color: 'var(--ink-primary)' }}>
                {dragging ? 'Release to index document' : 'Drop files or click to upload'}
              </span>
            </div>
            <p className="text-[10.5px] mt-1" style={{ color: 'var(--ink-muted)' }}>
              Auto-parsed, sanitized &amp; tri-indexed
            </p>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.md,.markdown,.txt,.html,.htm"
            className="hidden"
            onChange={(e) => handleFileUpload(e.target.files)}
          />

          {/* Compact Strategy & Contextual Controls */}
          <div className="space-y-2">
            <select
              aria-label="Chunking Strategy"
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="w-full rounded-lg px-2.5 py-1.5 text-xs font-medium focus:outline-none cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            >
              <option value="parent_child">Chunking: Parent-Child (Small-to-Big)</option>
              <option value="recursive">Chunking: Recursive Structure-Aware</option>
              <option value="semantic">Chunking: Semantic Breakpoint</option>
              <option value="fixed">Chunking: Fixed Token Windows</option>
            </select>

            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setContextual((v) => !v)}
                className="flex-1 flex items-center justify-between px-2.5 py-1.5 rounded-lg text-[11px] font-medium transition-colors cursor-pointer"
                style={{
                  backgroundColor: contextual ? 'var(--pine-soft)' : 'var(--bg-surface)',
                  border: `1px solid ${contextual ? 'var(--pine-border)' : 'var(--border-subtle)'}`,
                  color: contextual ? 'var(--pine)' : 'var(--ink-secondary)',
                }}
                title="Anthropic Contextual Retrieval: prepend document & section headers to every chunk before embedding"
              >
                <span>Contextual Enrichment</span>
                <span className="font-mono-tech text-[9.5px] font-bold">
                  {contextual ? 'ON' : 'OFF'}
                </span>
              </button>

              <button
                type="button"
                disabled={busy}
                onClick={handleLoadSamples}
                className="px-2.5 py-1.5 rounded-lg text-[11px] font-semibold inline-flex items-center gap-1 transition-all disabled:opacity-40 cursor-pointer shrink-0"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  border: '1px solid var(--border-strong)',
                  color: 'var(--ink-primary)',
                }}
                title="Load built-in RAG & Long-Doc Summarization reference guides"
              >
                <BookMarked className="w-3.5 h-3.5" style={{ color: 'var(--ochre)' }} />
                Samples
              </button>
            </div>
          </div>

          {notice && (
            <div
              className="text-[11px] rounded-lg px-2.5 py-2 leading-snug animate-rise"
              style={{
                backgroundColor: 'var(--pine-soft)',
                color: 'var(--pine)',
                border: '1px solid var(--pine-border)',
              }}
            >
              {notice}
            </div>
          )}
          {error && (
            <div
              className="text-[11px] rounded-lg px-2.5 py-2 leading-snug animate-rise"
              style={{
                backgroundColor: 'var(--crimson-soft)',
                color: 'var(--crimson)',
                border: '1px solid rgba(180, 35, 44, 0.30)',
              }}
            >
              {error}
            </div>
          )}
        </div>

        {/* Indexed Library Cards */}
        <div className="flex-1 overflow-y-auto p-3.5 space-y-2.5">
          <div className="flex items-center justify-between px-0.5">
            <span
              className="font-mono-tech text-[10px] font-semibold uppercase tracking-[0.16em]"
              style={{ color: 'var(--ink-muted)' }}
            >
              Folio Library ({documents.length})
            </span>
            {selectedDocIds.length > 0 ? (
              <button
                type="button"
                onClick={onClearDocScope}
                className="font-mono-tech text-[10px] font-semibold underline cursor-pointer"
                style={{ color: 'var(--accent)' }}
              >
                Scope: {selectedDocIds.length} (Reset)
              </button>
            ) : (
              <span className="font-mono-tech text-[10px]" style={{ color: 'var(--ink-faint)' }}>
                All Active
              </span>
            )}
          </div>

          {documents.length === 0 ? (
            <div
              className="rounded-xl p-5 text-center space-y-2.5"
              style={{
                backgroundColor: 'var(--bg-surface-2)',
                border: '1px dashed var(--border-strong)',
              }}
            >
              <FolderOpen className="w-6 h-6 mx-auto" style={{ color: 'var(--ink-faint)' }} />
              <p className="text-xs leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                Your archive is empty. Drop a PDF or Markdown file above, or click{' '}
                <strong style={{ color: 'var(--ink-primary)' }}>Samples</strong> to load the
                built-in RAG monographs.
              </p>
            </div>
          ) : (
            documents.map((doc) => {
              const checked = selectedDocIds.includes(doc.doc_id);
              const spine = fileSpineColor(doc.file_type);
              return (
                <div
                  key={doc.doc_id}
                  className="paper-card rounded-xl overflow-hidden transition-all animate-rise"
                  style={{
                    borderColor: checked ? 'var(--accent)' : 'var(--border-subtle)',
                  }}
                >
                  <div className="flex">
                    {/* Colored Archival Spine Strip */}
                    <div className="w-1 shrink-0" style={{ backgroundColor: spine.bar }} />

                    <div className="flex-1 p-3 min-w-0">
                      <div className="flex items-start gap-2.5">
                        <button
                          type="button"
                          onClick={() => onToggleDocScope(doc.doc_id)}
                          aria-label={`Scope search to ${doc.filename}`}
                          className="mt-0.5 w-4 h-4 rounded flex items-center justify-center shrink-0 transition-colors cursor-pointer"
                          style={
                            checked
                              ? {
                                  backgroundColor: 'var(--accent)',
                                  border: '1px solid var(--accent)',
                                  color: 'var(--accent-ink)',
                                }
                              : {
                                  backgroundColor: 'var(--bg-surface-2)',
                                  border: '1px solid var(--border-strong)',
                                }
                          }
                        >
                          {checked && <Check className="w-3 h-3 stroke-[3]" />}
                        </button>

                        <div className="flex-1 min-w-0">
                          <div className="flex items-center gap-1.5">
                            <span
                              className="font-mono-tech text-[9px] font-bold px-1 py-0.5 rounded shrink-0"
                              style={{
                                backgroundColor: 'var(--bg-tray)',
                                color: 'var(--ink-secondary)',
                              }}
                            >
                              {spine.label}
                            </span>
                            <p
                              className="text-xs font-semibold truncate"
                              style={{ color: 'var(--ink-primary)' }}
                              title={doc.filename}
                            >
                              {doc.filename}
                            </p>
                          </div>

                          <div
                            className="flex flex-wrap gap-x-2 gap-y-1 mt-1.5 font-mono-tech text-[10px]"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            <span>{doc.chunking_strategy}</span>
                            <span>·</span>
                            <span>
                              {doc.parent_chunk_count}P/{doc.child_chunk_count}C
                            </span>
                            <span>·</span>
                            <span>{doc.total_tokens.toLocaleString()} tok</span>
                          </div>
                        </div>
                      </div>

                      <div
                        className="flex items-center justify-between mt-2.5 pt-2"
                        style={{ borderTop: '1px solid var(--border-subtle)' }}
                      >
                        <span
                          className="font-mono-tech text-[9.5px]"
                          style={{ color: 'var(--ink-faint)' }}
                        >
                          {doc.page_count} {doc.page_count === 1 ? 'section' : 'sections'}
                        </span>
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            onClick={() => handleInspect(doc.doc_id)}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium transition-colors cursor-pointer"
                            style={{ color: 'var(--ink-secondary)' }}
                            onMouseEnter={(e) => {
                              e.currentTarget.style.backgroundColor = 'var(--bg-surface-hover)';
                            }}
                            onMouseLeave={(e) => {
                              e.currentTarget.style.backgroundColor = 'transparent';
                            }}
                          >
                            <Eye className="w-3 h-3" />
                            Chunks
                          </button>
                          <button
                            type="button"
                            onClick={() => handleDelete(doc.doc_id, doc.filename)}
                            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium transition-colors cursor-pointer"
                            style={{ color: 'var(--crimson)' }}
                            onMouseEnter={(e) => {
                              e.currentTarget.style.backgroundColor = 'var(--crimson-soft)';
                            }}
                            onMouseLeave={(e) => {
                              e.currentTarget.style.backgroundColor = 'transparent';
                            }}
                          >
                            <Trash2 className="w-3 h-3" />
                            Purge
                          </button>
                        </div>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })
          )}
        </div>

        {/* Live Cloud Infrastructure Dock */}
        {systemInfo && (
          <div
            className="p-3.5 space-y-2"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderTop: '1px solid var(--border-subtle)',
            }}
          >
            <div className="flex items-center justify-between gap-2">
              <span
                className="inline-flex items-center gap-1.5 text-[11px] font-semibold truncate"
                style={{ color: 'var(--ink-primary)' }}
              >
                <span
                  className="w-2 h-2 rounded-full live-dot shrink-0"
                  style={{ backgroundColor: 'var(--pine)' }}
                />
                <span className="truncate">
                  {systemInfo.llm_provider} · {systemInfo.llm_model}
                </span>
              </span>
              <Database className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--ink-faint)' }} />
            </div>

            <div className="flex flex-wrap gap-1 font-mono-tech text-[9.5px]">
              <span
                className="px-1.5 py-0.5 rounded font-medium"
                style={{
                  backgroundColor: 'var(--pine-soft)',
                  color: 'var(--pine)',
                  border: '1px solid var(--pine-border)',
                }}
              >
                {systemInfo.database_backend ?? 'neon_postgres'}
              </span>
              <span
                className="px-1.5 py-0.5 rounded font-medium"
                style={{
                  backgroundColor: 'var(--ochre-soft)',
                  color: 'var(--ochre)',
                  border: '1px solid var(--ochre-border)',
                }}
              >
                {systemInfo.cache_backend ?? 'upstash_redis'}
              </span>
              {systemInfo.prompt_caching_enabled && (
                <span
                  className="px-1.5 py-0.5 rounded font-medium"
                  style={{
                    backgroundColor: 'var(--marine-soft)',
                    color: 'var(--marine)',
                    border: '1px solid var(--marine-border)',
                  }}
                >
                  KV Cache
                </span>
              )}
            </div>

            <div
              className="flex justify-between font-mono-tech text-[10px] pt-0.5"
              style={{ color: 'var(--ink-muted)' }}
            >
              <span>Qdrant: {systemInfo.vector_points_count}</span>
              <span>BM25: {systemInfo.bm25_chunks_count}</span>
              <span>{systemInfo.embedding_dim}d</span>
            </div>
          </div>
        )}
      </aside>

      {/* Archival Chunk Specimen Modal */}
      {inspected && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center p-6 backdrop-blur-sm"
          style={{ backgroundColor: 'rgba(24, 20, 16, 0.58)' }}
          onClick={() => setInspected(null)}
        >
          <div
            className="paper-elevated rounded-2xl max-w-4xl w-full max-h-[85vh] flex flex-col overflow-hidden animate-rise"
            onClick={(e) => e.stopPropagation()}
          >
            <div
              className="px-6 py-4 flex items-center justify-between"
              style={{ borderBottom: '1px solid var(--border-subtle)' }}
            >
              <div>
                <div
                  className="font-mono-tech text-[10px] uppercase tracking-[0.16em]"
                  style={{ color: 'var(--accent)' }}
                >
                  Archival Specimen · Contextual Retrieval Inspector
                </div>
                <h3 className="font-serif-display text-2xl mt-0.5">
                  {inspected.document.filename}
                </h3>
                <p className="font-mono-tech text-[11px] mt-1" style={{ color: 'var(--ink-muted)' }}>
                  Strategy: {inspected.document.chunking_strategy} · {inspected.parent_chunks.length}{' '}
                  Parents · {inspected.child_chunks.length} Children
                </p>
              </div>
              <button
                type="button"
                onClick={() => setInspected(null)}
                className="p-2 rounded-xl transition-colors cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-tray)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-6 space-y-3" style={{ backgroundColor: 'var(--bg-canvas)' }}>
              {inspected.child_chunks.map((c) => (
                <div key={c.chunk_id} className="paper-card rounded-xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between font-mono-tech text-[11px]">
                    <span className="inline-flex items-center gap-1.5 font-semibold" style={{ color: 'var(--ink-primary)' }}>
                      <Layers className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
                      Child #{String(c.chunk_index + 1).padStart(2, '0')} · {c.section_title} · p.{c.page_number}
                    </span>
                    <span
                      className="px-2 py-0.5 rounded"
                      style={{ backgroundColor: 'var(--bg-tray)', color: 'var(--ink-secondary)' }}
                    >
                      {c.token_count} tokens
                    </span>
                  </div>
                  <pre
                    className="font-mono-tech text-[11.5px] leading-relaxed rounded-lg p-3 whitespace-pre-wrap overflow-x-auto"
                    style={{
                      backgroundColor: 'var(--bg-code)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  >
                    {c.enriched_text}
                  </pre>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
