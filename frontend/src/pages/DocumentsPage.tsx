import { useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  BookMarked,
  CheckCircle2,
  FileText,
  FileUp,
  Loader2,
  MessageSquare,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import { useWorkspace } from '../context/WorkspaceContext';

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDate(iso: string): string {
  try {
    return new Date(iso).toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    });
  } catch {
    return '';
  }
}

function badgeTone(fileType: string): { label: string; bg: string; color: string } {
  const ft = fileType.toLowerCase();
  if (ft.includes('pdf')) return { label: 'PDF', bg: 'var(--danger-soft)', color: 'var(--danger)' };
  if (ft.includes('doc')) return { label: 'DOCX', bg: 'var(--info-soft)', color: 'var(--info)' };
  if (ft.includes('md')) return { label: 'MD', bg: 'var(--accent-soft)', color: 'var(--accent)' };
  if (ft.includes('htm')) return { label: 'HTML', bg: 'var(--warning-soft)', color: 'var(--warning)' };
  if (ft.includes('github') || ft.includes('repo')) {
    return { label: 'REPO', bg: 'var(--accent-soft)', color: 'var(--accent)' };
  }
  if (['png', 'jpg', 'jpeg', 'webp'].includes(ft)) {
    return { label: 'IMG', bg: 'var(--success-soft)', color: 'var(--success)' };
  }
  return { label: 'TXT', bg: 'var(--bg-surface-2)', color: 'var(--ink-secondary)' };
}

export function DocumentsPage() {
  const navigate = useNavigate();
  const { documents, documentsLoading, refreshDocuments, setSelectedDocIds } = useWorkspace();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const [search, setSearch] = useState('');
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const filteredDocs = documents.filter((d) =>
    d.filename.toLowerCase().includes(search.trim().toLowerCase()),
  );

  const handleUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      let uploadedCount = 0;
      for (const file of Array.from(files)) {
        await api.uploadDocument(file, 'parent_child', true);
        uploadedCount += 1;
      }
      await refreshDocuments();
      setNotice(
        uploadedCount === 1
          ? `Uploaded "${files[0].name}" and ready for Q&A.`
          : `Uploaded ${uploadedCount} documents and ready for Q&A.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed. Please try again.');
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
      const res = await api.loadSampleDocuments();
      await refreshDocuments();
      setNotice(`Added ${res.length} sample ${res.length === 1 ? 'document' : 'documents'} to your library.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load sample documents.');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (docId: string, filename: string) => {
    setDeletingId(docId);
    setError(null);
    try {
      await api.deleteDocument(docId);
      await refreshDocuments();
      setNotice(`Removed "${filename}" from your library.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not delete document.');
    } finally {
      setDeletingId(null);
    }
  };

  const handleAskInChat = (docId: string) => {
    setSelectedDocIds([docId]);
    navigate('/chat');
  };

  return (
    <div className="flex-1 overflow-y-auto px-5 md:px-10 py-8">
      <div className="max-w-5xl mx-auto space-y-6 animate-fade-up">
        {/* Page Header */}
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="font-display text-2xl font-bold tracking-tight">Documents</h1>
            <p className="text-sm mt-1" style={{ color: 'var(--ink-secondary)' }}>
              Upload files to your private library and use them in Chat or Summaries.
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              disabled={busy}
              onClick={handleLoadSamples}
              className="px-3.5 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 transition-colors disabled:opacity-40 cursor-pointer"
              style={{
                backgroundColor: 'var(--bg-surface)',
                border: '1px solid var(--border-subtle)',
                color: 'var(--ink-primary)',
              }}
            >
              <BookMarked className="w-3.5 h-3.5" style={{ color: 'var(--accent)' }} />
              Load Samples
            </button>

            <button
              type="button"
              disabled={busy}
              onClick={() => fileInputRef.current?.click()}
              className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 transition-opacity disabled:opacity-40 cursor-pointer"
              style={{
                backgroundColor: 'var(--accent)',
                color: 'var(--accent-ink)',
              }}
            >
              {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <FileUp className="w-3.5 h-3.5" />}
              Upload Files
            </button>
          </div>
        </div>

        {/* Drag & Drop Zone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleUpload(e.dataTransfer.files);
          }}
          onClick={() => !busy && fileInputRef.current?.click()}
          className="surface-card rounded-2xl p-8 text-center transition-all cursor-pointer"
          style={{
            borderStyle: 'dashed',
            borderWidth: '1.5px',
            borderColor: dragging ? 'var(--accent)' : 'var(--border-strong)',
            backgroundColor: dragging ? 'var(--accent-soft)' : 'var(--bg-surface)',
          }}
        >
          <div
            className="w-11 h-11 rounded-xl mx-auto flex items-center justify-center mb-3"
            style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
          >
            {busy ? <Loader2 className="w-5 h-5 animate-spin" /> : <FileUp className="w-5 h-5" />}
          </div>
          <p className="text-sm font-semibold">
            {busy
              ? 'Processing your documents...'
              : dragging
                ? 'Drop files to upload'
                : 'Drag and drop files here, or click to browse'}
          </p>
          <p className="text-xs mt-1" style={{ color: 'var(--ink-muted)' }}>
            Supports PDF, DOCX, Markdown, HTML, TXT, and Images (PNG, JPG, WEBP) up to 25 MB
          </p>
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".pdf,.docx,.md,.markdown,.txt,.html,.htm,.png,.jpg,.jpeg,.webp"
            className="hidden"
            onChange={(e) => handleUpload(e.target.files)}
          />
        </div>

        {notice && (
          <div
            className="flex items-center gap-2.5 rounded-xl px-4 py-3 text-xs font-medium"
            style={{
              backgroundColor: 'var(--success-soft)',
              border: '1px solid var(--success-border)',
              color: 'var(--success)',
            }}
          >
            <CheckCircle2 className="w-4 h-4 shrink-0" />
            <span>{notice}</span>
          </div>
        )}

        {error && (
          <div
            className="flex items-center gap-2.5 rounded-xl px-4 py-3 text-xs font-medium"
            style={{
              backgroundColor: 'var(--danger-soft)',
              border: '1px solid var(--danger-border)',
              color: 'var(--danger)',
            }}
          >
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Search & Library Table */}
        <div className="surface-card rounded-2xl overflow-hidden">
          <div
            className="px-4 py-3.5 flex flex-wrap items-center justify-between gap-3"
            style={{ borderBottom: '1px solid var(--border-subtle)' }}
          >
            <div className="relative flex-1 min-w-[220px] max-w-sm">
              <Search
                className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2"
                style={{ color: 'var(--ink-muted)' }}
              />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Filter documents..."
                className="w-full rounded-xl pl-9 pr-3 py-2 text-xs focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              />
            </div>

            <span className="text-xs font-medium" style={{ color: 'var(--ink-muted)' }}>
              {filteredDocs.length} {filteredDocs.length === 1 ? 'file' : 'files'}
            </span>
          </div>

          {documentsLoading && documents.length === 0 ? (
            <div className="p-12 text-center">
              <Loader2 className="w-6 h-6 animate-spin mx-auto" style={{ color: 'var(--accent)' }} />
            </div>
          ) : filteredDocs.length === 0 ? (
            <div className="p-12 text-center space-y-2">
              <FileText className="w-8 h-8 mx-auto" style={{ color: 'var(--ink-faint)' }} />
              <p className="text-sm font-medium">
                {documents.length === 0 ? 'Your library is empty' : 'No matching documents'}
              </p>
              <p className="text-xs" style={{ color: 'var(--ink-muted)' }}>
                {documents.length === 0
                  ? 'Upload your own files above or click "Load Samples" to get started.'
                  : 'Try a different filename search.'}
              </p>
            </div>
          ) : (
            <div className="divide-y" style={{ borderColor: 'var(--border-subtle)' }}>
              {filteredDocs.map((doc) => {
                const badge = badgeTone(doc.file_type);
                const isDeleting = deletingId === doc.doc_id;
                return (
                  <div
                    key={doc.doc_id}
                    className="px-5 py-4 flex flex-wrap items-center justify-between gap-4 transition-colors"
                    style={{ borderColor: 'var(--border-subtle)' }}
                  >
                    <div className="flex items-center gap-3.5 min-w-0 flex-1">
                      <span
                        className="font-mono-tech text-[10px] font-bold px-2 py-1 rounded-lg shrink-0"
                        style={{ backgroundColor: badge.bg, color: badge.color }}
                      >
                        {badge.label}
                      </span>

                      <div className="min-w-0">
                        <p className="text-sm font-semibold truncate" title={doc.filename}>
                          {doc.filename}
                        </p>
                        <p className="text-xs mt-0.5" style={{ color: 'var(--ink-muted)' }}>
                          {doc.page_count} {doc.page_count === 1 ? 'section' : 'sections'} ·{' '}
                          {formatBytes(doc.file_size_bytes)} · Added {formatDate(doc.created_at)}
                        </p>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => handleAskInChat(doc.doc_id)}
                        className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                        style={{
                          backgroundColor: 'var(--accent-soft)',
                          color: 'var(--accent)',
                        }}
                      >
                        <MessageSquare className="w-3.5 h-3.5" />
                        Chat
                      </button>

                      <button
                        type="button"
                        onClick={() => navigate(`/summarize?doc=${encodeURIComponent(doc.doc_id)}`)}
                        className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                        style={{
                          backgroundColor: 'var(--bg-surface-2)',
                          border: '1px solid var(--border-subtle)',
                          color: 'var(--ink-primary)',
                        }}
                      >
                        <Sparkles className="w-3.5 h-3.5" />
                        Summarize
                      </button>

                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => handleDelete(doc.doc_id, doc.filename)}
                        className="p-2 rounded-lg transition-colors disabled:opacity-40 cursor-pointer"
                        style={{ color: 'var(--danger)' }}
                        title="Delete document"
                        aria-label={`Delete ${doc.filename}`}
                      >
                        {isDeleting ? (
                          <Loader2 className="w-4 h-4 animate-spin" />
                        ) : (
                          <Trash2 className="w-4 h-4" />
                        )}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
