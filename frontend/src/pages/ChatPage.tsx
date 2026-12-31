import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ClipboardEvent,
  type DragEvent,
  type MouseEvent as ReactMouseEvent,
  type ReactNode,
} from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowUp,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  FileText,
  FolderUp,
  GitBranch,
  Globe,
  ImagePlus,
  Loader2,
  Mic,
  Plug,
  RotateCcw,
  Sparkles,
  Square,
  Volume2,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import { SourcesPanel } from '../components/SourcesPanel';
import { useAuth } from '../context/AuthContext';
import { useWorkspace } from '../context/WorkspaceContext';
import type { ChatImagePreview, Citation } from '../types/rag';
import { WavVoiceRecorder } from '../utils/audioRecorder';

const MAX_ATTACHED_IMAGES = 4;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ALLOWED_IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);

function formatDuration(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error(`Could not read "${file.name}".`));
    reader.readAsDataURL(file);
  });
}

const STARTER_PROMPTS = [
  'Summarize the key insights across my uploaded documents.',
  'What are the main recommendations or action items mentioned?',
  'Compare the core concepts discussed in these files.',
  'Extract the most important metrics, dates, and definitions.',
];

function getGreeting(): string {
  const hour = new Date().getHours();
  if (hour < 12) return 'Good morning';
  if (hour < 18) return 'Good afternoon';
  return 'Good evening';
}

function renderInline(
  line: string,
  citations: Citation[],
  onClickCitation: (index: number) => void,
): ReactNode[] {
  const tokenRegex = /(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = line.split(tokenRegex);

  return parts.map((part, idx) => {
    const match = /^\[(\d+)\]$/.exec(part);
    if (match) {
      const num = Number(match[1]);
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

function FormattedAnswer({
  text,
  citations,
  onClickCitation,
}: {
  text: string;
  citations: Citation[];
  onClickCitation: (index: number) => void;
}) {
  const lines = text.split('\n');
  const elements: ReactNode[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      elements.push(<div key={`sp-${i}`} className="h-1" />);
      continue;
    }

    // Markdown Table block: header row + separator row + 1+ body rows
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

    if (trimmed.startsWith('### ')) {
      elements.push(
        <h4 key={`h4-${i}`} className="font-display text-base font-bold pt-2">
          {renderInline(trimmed.slice(4), citations, onClickCitation)}
        </h4>,
      );
      continue;
    }

    if (trimmed.startsWith('## ') || trimmed.startsWith('# ')) {
      elements.push(
        <h3 key={`h3-${i}`} className="font-display text-lg font-bold pt-2">
          {renderInline(trimmed.replace(/^#{1,2}\s+/, ''), citations, onClickCitation)}
        </h3>,
      );
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      elements.push(
        <div key={`ul-${i}`} className="flex items-start gap-2.5 pl-1">
          <span
            className="mt-[10px] w-1.5 h-1.5 rounded-full shrink-0"
            style={{ backgroundColor: 'var(--accent)' }}
          />
          <p className="flex-1">
            {renderInline(trimmed.replace(/^[-*•]\s+/, ''), citations, onClickCitation)}
          </p>
        </div>,
      );
      continue;
    }

    const orderedMatch = /^(\d+)\.\s+(.*)$/.exec(trimmed);
    if (orderedMatch) {
      elements.push(
        <div key={`ol-${i}`} className="flex items-start gap-2.5 pl-1">
          <span
            className="font-mono-tech text-xs font-semibold mt-[4px] shrink-0"
            style={{ color: 'var(--accent)' }}
          >
            {orderedMatch[1]}.
          </span>
          <p className="flex-1">{renderInline(orderedMatch[2], citations, onClickCitation)}</p>
        </div>,
      );
      continue;
    }

    if (trimmed.startsWith('> ')) {
      elements.push(
        <blockquote
          key={`bq-${i}`}
          className="pl-3.5 py-1 text-[13.5px]"
          style={{
            borderLeft: '2.5px solid var(--accent)',
            color: 'var(--ink-secondary)',
          }}
        >
          {renderInline(trimmed.slice(2), citations, onClickCitation)}
        </blockquote>,
      );
      continue;
    }

    elements.push(<p key={`p-${i}`}>{renderInline(rawLine, citations, onClickCitation)}</p>);
  }

  return (
    <div className="space-y-2.5 text-[14.5px] leading-[1.72]" style={{ color: 'var(--ink-primary)' }}>
      {elements}
    </div>
  );
}

export function ChatPage() {
  const { user, preferences } = useAuth();
  const {
    documents,
    selectedDocIds,
    setSelectedDocIds,
    toggleDocScope,
    webSearchEnabled,
    setWebSearchEnabled,
    mcpEnabled,
    setMcpEnabled,
    mcpServers,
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
  } = useWorkspace();

  const [input, setInput] = useState('');
  const [attachedImages, setAttachedImages] = useState<ChatImagePreview[]>([]);
  const [isDraggingImage, setIsDraggingImage] = useState(false);
  const [scopeOpen, setScopeOpen] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  // Sarvam AI Voice Input (STT) state
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [isTranscribing, setIsTranscribing] = useState(false);

  // Sarvam AI Click-to-Speak (TTS) state
  const [speakingTurnId, setSpeakingTurnId] = useState<string | null>(null);
  const [loadingTtsTurnId, setLoadingTtsTurnId] = useState<string | null>(null);

  const [mediaNotice, setMediaNotice] = useState<string | null>(null);

  const bottomRef = useRef<HTMLDivElement>(null);
  const scopeRef = useRef<HTMLDivElement>(null);
  const imageInputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<WavVoiceRecorder | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const ttsCacheRef = useRef<Map<string, string>>(new Map());
  const attachedImagesRef = useRef<ChatImagePreview[]>([]);
  const inputRef = useRef('');

  useEffect(() => {
    attachedImagesRef.current = attachedImages;
  }, [attachedImages]);

  useEffect(() => {
    inputRef.current = input;
  }, [input]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns]);

  useEffect(() => {
    if (!scopeOpen) return;
    const onDocClick = (e: MouseEvent) => {
      if (scopeRef.current && !scopeRef.current.contains(e.target as Node)) {
        setScopeOpen(false);
      }
    };
    window.addEventListener('mousedown', onDocClick);
    return () => window.removeEventListener('mousedown', onDocClick);
  }, [scopeOpen]);

  // Clean up mic recorder, active audio, and cached audio Blob URLs on unmount
  useEffect(() => {
    const cache = ttsCacheRef.current;
    return () => {
      recorderRef.current?.cancel().catch(() => {});
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      for (const url of cache.values()) {
        URL.revokeObjectURL(url);
      }
      cache.clear();
    };
  }, []);

  const firstName = user?.full_name.split(' ')[0] || 'there';

  const stopSpeech = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
      audioRef.current = null;
    }
    setSpeakingTurnId(null);
    setLoadingTtsTurnId(null);
  }, []);

  const handleSpeakMessage = useCallback(
    async (turnId: string, text: string) => {
      if (!text.trim()) return;
      setMediaNotice(null);

      // Clicking the message currently playing (or loading) stops playback cleanly
      if (speakingTurnId === turnId || loadingTtsTurnId === turnId) {
        stopSpeech();
        return;
      }

      stopSpeech();
      const speaker = preferences.voiceSpeaker || 'shubh';
      const language = preferences.voiceLanguage || 'auto';
      const cacheKey = `${turnId}:${speaker}:${language}`;

      try {
        let blobUrl = ttsCacheRef.current.get(cacheKey);
        if (!blobUrl) {
          setLoadingTtsTurnId(turnId);
          const audioBlob = await api.synthesizeSpeech({
            text,
            language_code: language,
            speaker,
          });
          blobUrl = URL.createObjectURL(audioBlob);
          ttsCacheRef.current.set(cacheKey, blobUrl);
        }

        const audio = new Audio(blobUrl);
        audioRef.current = audio;
        setLoadingTtsTurnId(null);
        setSpeakingTurnId(turnId);

        audio.onended = () => {
          if (audioRef.current === audio) {
            audioRef.current = null;
            setSpeakingTurnId(null);
          }
        };
        audio.onerror = () => {
          if (audioRef.current === audio) {
            audioRef.current = null;
            setSpeakingTurnId(null);
            setMediaNotice('Unable to play synthesized audio.');
          }
        };

        await audio.play();
      } catch (err) {
        stopSpeech();
        setMediaNotice(
          err instanceof Error ? err.message : 'Unable to synthesize speech right now.',
        );
      }
    },
    [loadingTtsTurnId, preferences.voiceLanguage, preferences.voiceSpeaker, speakingTurnId, stopSpeech],
  );

  const handleCardClickToSpeak = (
    e: ReactMouseEvent<HTMLElement>,
    turnId: string,
    text: string,
    streaming?: boolean,
  ) => {
    if (streaming || !text.trim()) return;
    const target = e.target as HTMLElement | null;
    // Never hijack clicks on citations, copy buttons, links, or text highlight selections
    if (target?.closest('button, a, input, textarea')) return;
    const selection = window.getSelection()?.toString().trim();
    if (selection) return;
    handleSpeakMessage(turnId, text);
  };

  const addImageFiles = async (files: FileList | File[]) => {
    setMediaNotice(null);
    const list = Array.from(files);
    if (list.length === 0) return;

    const remaining = MAX_ATTACHED_IMAGES - attachedImagesRef.current.length;
    if (remaining <= 0) {
      setMediaNotice(`You can attach up to ${MAX_ATTACHED_IMAGES} images per message.`);
      return;
    }

    const added: ChatImagePreview[] = [];
    for (const file of list.slice(0, remaining)) {
      const mime = file.type.toLowerCase();
      if (!ALLOWED_IMAGE_TYPES.has(mime)) {
        setMediaNotice(`"${file.name}" is not a supported image (use PNG, JPEG, WEBP, or GIF).`);
        continue;
      }
      if (file.size > MAX_IMAGE_BYTES) {
        setMediaNotice(`"${file.name}" exceeds the 10 MB image limit.`);
        continue;
      }
      try {
        const dataUrl = await readFileAsDataUrl(file);
        const commaIdx = dataUrl.indexOf(',');
        const rawBase64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl;
        added.push({
          filename: file.name || `image_${Date.now()}.png`,
          mime_type: mime,
          data_base64: rawBase64,
          previewUrl: dataUrl,
        });
      } catch (err) {
        setMediaNotice(err instanceof Error ? err.message : 'Could not attach image.');
      }
    }

    if (added.length > 0) {
      setAttachedImages((prev) => [...prev, ...added].slice(0, MAX_ATTACHED_IMAGES));
    }
  };

  const removeAttachedImage = (idx: number) => {
    setAttachedImages((prev) => prev.filter((_, i) => i !== idx));
  };

  const handlePaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const imageFiles: File[] = [];
    for (const item of Array.from(items)) {
      if (item.type.startsWith('image/')) {
        const file = item.getAsFile();
        if (file) imageFiles.push(file);
      }
    }
    if (imageFiles.length > 0) {
      e.preventDefault();
      addImageFiles(imageFiles);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDraggingImage(false);
    const files = Array.from(e.dataTransfer.files).filter((f) => f.type.startsWith('image/'));
    if (files.length > 0) {
      addImageFiles(files);
    }
  };

  const handleSubmit = (preset?: string, overrideImages?: ChatImagePreview[]) => {
    const q = (preset ?? inputRef.current).trim();
    const imgs = overrideImages ?? attachedImagesRef.current;
    if ((!q && imgs.length === 0) || isStreaming) return;
    stopSpeech();
    setMediaNotice(null);
    setInput('');
    setAttachedImages([]);
    sendMessage(q, imgs);
  };

  const stopAndTranscribe = useCallback(async () => {
    const recorder = recorderRef.current;
    if (!recorder) return;
    recorderRef.current = null;
    setIsRecording(false);
    setRecordingSec(0);
    setIsTranscribing(true);
    setMediaNotice(null);

    try {
      const wavBlob = await recorder.stop();
      if (wavBlob.size <= 1024) {
        setMediaNotice('No audio detected. Please try speaking again.');
        return;
      }
      const res = await api.transcribeAudio(wavBlob, preferences.voiceLanguage || 'auto');
      const spoken = res.transcript.trim();
      if (!spoken) {
        setMediaNotice('Could not hear speech clearly. Please try again.');
        return;
      }

      const existingText = inputRef.current.trim();
      const combined = existingText ? `${existingText} ${spoken}` : spoken;
      if (preferences.autoSendVoice && !isStreaming) {
        const imgs = attachedImagesRef.current;
        setInput('');
        setAttachedImages([]);
        sendMessage(combined, imgs);
      } else {
        setInput(combined);
      }
    } catch (err) {
      setMediaNotice(
        err instanceof Error ? err.message : 'Voice transcription failed. Please try again.',
      );
    } finally {
      setIsTranscribing(false);
    }
  }, [isStreaming, preferences.autoSendVoice, preferences.voiceLanguage, sendMessage]);

  const cancelRecording = async () => {
    const recorder = recorderRef.current;
    recorderRef.current = null;
    setIsRecording(false);
    setRecordingSec(0);
    if (recorder) {
      await recorder.cancel();
    }
  };

  const toggleMicRecording = async () => {
    if (isTranscribing || isStreaming) return;
    if (isRecording) {
      await stopAndTranscribe();
      return;
    }

    stopSpeech();
    setMediaNotice(null);
    const recorder = new WavVoiceRecorder();
    recorderRef.current = recorder;
    try {
      await recorder.start({
        onTick: (sec) => setRecordingSec(sec),
        onAutoStop: () => {
          stopAndTranscribe();
        },
      });
      setIsRecording(true);
      setRecordingSec(0);
    } catch (err) {
      recorderRef.current = null;
      setIsRecording(false);
      setMediaNotice(
        err instanceof Error
          ? err.message
          : 'Microphone access was blocked. Allow mic permission in your browser.',
      );
    }
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId((curr) => (curr === id ? null : curr)), 1600);
    } catch {
      // Clipboard unavailable
    }
  };

  const scopeLabel =
    selectedDocIds.length === 0
      ? documents.length > 0
        ? `All documents (${documents.length})`
        : 'No documents'
      : selectedDocIds.length === 1
        ? documents.find((d) => d.doc_id === selectedDocIds[0])?.filename ?? '1 document'
        : `${selectedDocIds.length} documents selected`;

  return (
    <div className="flex-1 flex min-w-0 h-full">
      <div className="flex-1 flex flex-col min-w-0 h-full">
        {/* Minimal Context Header */}
        <div
          className="h-14 px-5 md:px-8 flex items-center justify-between gap-3 shrink-0"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <h1 className="font-display text-sm font-bold truncate">Chat</h1>
            <span className="text-xs" style={{ color: 'var(--border-strong)' }}>
              /
            </span>

            {/* Clean Document Scope Dropdown */}
            <div className="relative" ref={scopeRef}>
              <button
                type="button"
                onClick={() => setScopeOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium transition-colors max-w-[240px] cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
                <span className="truncate">{scopeLabel}</span>
                <ChevronDown className="w-3.5 h-3.5 shrink-0 opacity-70" />
              </button>

              {scopeOpen && (
                <div
                  className="absolute left-0 mt-1.5 w-72 rounded-xl surface-elevated p-2 z-30 animate-fade-up"
                >
                  <div className="flex items-center justify-between px-2 py-1.5">
                    <span className="text-xs font-semibold">Search Scope</span>
                    {selectedDocIds.length > 0 && (
                      <button
                        type="button"
                        onClick={() => setSelectedDocIds([])}
                        className="text-xs font-medium hover:underline cursor-pointer"
                        style={{ color: 'var(--accent)' }}
                      >
                        Use all
                      </button>
                    )}
                  </div>

                  {documents.length === 0 ? (
                    <div className="px-2 py-3 text-xs space-y-2" style={{ color: 'var(--ink-muted)' }}>
                      <p>No documents uploaded yet.</p>
                      <Link
                        to="/documents"
                        onClick={() => setScopeOpen(false)}
                        className="inline-flex items-center gap-1.5 font-semibold"
                        style={{ color: 'var(--accent)' }}
                      >
                        <FolderUp className="w-3.5 h-3.5" />
                        Go to Documents
                      </Link>
                    </div>
                  ) : (
                    <div className="max-h-56 overflow-y-auto space-y-0.5 mt-1">
                      {documents.map((doc) => {
                        const checked = selectedDocIds.includes(doc.doc_id);
                        return (
                          <button
                            key={doc.doc_id}
                            type="button"
                            onClick={() => toggleDocScope(doc.doc_id)}
                            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left text-xs transition-colors cursor-pointer"
                            style={{
                              backgroundColor: checked ? 'var(--accent-soft)' : 'transparent',
                              color: 'var(--ink-primary)',
                            }}
                          >
                            <span
                              className="w-4 h-4 rounded flex items-center justify-center shrink-0"
                              style={
                                checked
                                  ? { backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }
                                  : { border: '1px solid var(--border-strong)' }
                              }
                            >
                              {checked && <Check className="w-3 h-3 stroke-[3]" />}
                            </span>
                            <span className="truncate flex-1 font-medium">{doc.filename}</span>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2">
            {activeCitations.length > 0 && activeCitationIndex === null && (
              <button
                type="button"
                onClick={() => openCitation(activeCitations, activeCitations[0].index)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                  border: '1px solid var(--border-accent)',
                }}
              >
                <BookOpen className="w-3.5 h-3.5" />
                Sources ({activeCitations.length})
              </button>
            )}

            {turns.length > 0 && (
              <button
                type="button"
                disabled={isStreaming}
                onClick={startNewChat}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium transition-colors disabled:opacity-40 cursor-pointer"
                style={{
                  backgroundColor: 'var(--bg-surface-2)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-secondary)',
                }}
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span className="hidden sm:inline">Clear</span>
              </button>
            )}
          </div>
        </div>

        {/* Scrollable Conversation Area */}
        <div className="flex-1 overflow-y-auto px-5 md:px-10 py-8">
          {turns.length === 0 ? (
            <div className="max-w-2xl mx-auto pt-8 md:pt-14 space-y-8 animate-fade-up">
              <div className="space-y-2.5 text-center">
                <div
                  className="w-11 h-11 rounded-2xl mx-auto flex items-center justify-center mb-4"
                  style={{
                    backgroundColor: 'var(--accent-soft)',
                    border: '1px solid var(--border-accent)',
                  }}
                >
                  <Sparkles className="w-5 h-5" style={{ color: 'var(--accent)' }} />
                </div>
                <h2 className="font-display text-3xl font-bold tracking-tight">
                  {getGreeting()}, {firstName}
                </h2>
                <p className="text-sm max-w-md mx-auto" style={{ color: 'var(--ink-secondary)' }}>
                  {documents.length > 0
                    ? `Ask anything across your ${documents.length} uploaded ${documents.length === 1 ? 'document' : 'documents'} — every claim includes clickable source citations.`
                    : 'Upload documents to ask grounded questions, or turn on Web Search below to explore live topics.'}
                </p>
              </div>

              {documents.length === 0 ? (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  <Link
                    to="/documents"
                    className="surface-card rounded-2xl p-5 flex items-start gap-3.5 transition-all hover:-translate-y-0.5"
                  >
                    <div
                      className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                      style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
                    >
                      <FolderUp className="w-5 h-5" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold">Upload documents</h3>
                      <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        Add PDFs, Word docs, or notes to your private workspace library.
                      </p>
                    </div>
                  </Link>

                  <button
                    type="button"
                    onClick={() => setWebSearchEnabled(true)}
                    className="surface-card rounded-2xl p-5 flex items-start gap-3.5 text-left transition-all hover:-translate-y-0.5 cursor-pointer"
                  >
                    <div
                      className="w-10 h-10 rounded-xl flex items-center justify-center shrink-0"
                      style={{ backgroundColor: 'var(--info-soft)', color: 'var(--info)' }}
                    >
                      <Globe className="w-5 h-5" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold">Enable Web Search</h3>
                      <p className="text-xs mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                        Search live public sources with clickable links right inside chat.
                      </p>
                    </div>
                  </button>
                </div>
              ) : (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => handleSubmit(prompt)}
                      className="surface-card rounded-xl p-4 text-left text-xs leading-relaxed font-medium transition-all hover:-translate-y-0.5 cursor-pointer"
                      style={{ color: 'var(--ink-primary)' }}
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-6 pb-4">
              {turns.map((turn) => {
                const isSpeaking = speakingTurnId === turn.id;
                const isLoadingSpeech = loadingTtsTurnId === turn.id;

                if (turn.role === 'user') {
                  return (
                    <div key={turn.id} className="flex justify-end animate-fade-up">
                      <div
                        onClick={(e) => handleCardClickToSpeak(e, turn.id, turn.content, false)}
                        title="Click message to listen"
                        className="max-w-xl rounded-2xl rounded-br-sm px-4 py-3 text-sm leading-relaxed space-y-2.5 cursor-pointer transition-opacity hover:opacity-95"
                        style={{
                          backgroundColor: 'var(--accent)',
                          color: 'var(--accent-ink)',
                          boxShadow: isSpeaking ? '0 0 0 2px var(--accent-soft)' : undefined,
                        }}
                      >
                        {turn.images && turn.images.length > 0 && (
                          <div className="flex flex-wrap gap-2">
                            {turn.images.map((img, i) => (
                              <img
                                key={`${turn.id}-img-${i}`}
                                src={img.previewUrl}
                                alt={img.filename}
                                className="w-28 h-28 object-cover rounded-xl border border-white/25"
                              />
                            ))}
                          </div>
                        )}
                        <div className="flex items-end justify-between gap-3">
                          <span className="whitespace-pre-wrap">{turn.content}</span>
                          {(isSpeaking || isLoadingSpeech) && (
                            <span className="inline-flex items-center gap-1 text-[11px] opacity-90 shrink-0">
                              {isLoadingSpeech ? (
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                              ) : (
                                <Volume2 className="w-3.5 h-3.5 animate-pulse" />
                              )}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                }

                const citations = turn.response?.citations ?? [];

                return (
                  <div
                    key={turn.id}
                    onClick={(e) =>
                      handleCardClickToSpeak(e, turn.id, turn.content, turn.isStreaming)
                    }
                    title={!turn.isStreaming && turn.content ? 'Click message to listen' : undefined}
                    className={`surface-card rounded-2xl p-5 md:p-6 space-y-4 animate-fade-up transition-colors ${
                      !turn.isStreaming && turn.content ? 'cursor-pointer' : ''
                    }`}
                    style={{
                      borderColor: isSpeaking ? 'var(--accent)' : undefined,
                    }}
                  >
                    {turn.content ? (
                      <FormattedAnswer
                        text={turn.content}
                        citations={citations}
                        onClickCitation={(idx) => openCitation(citations, idx)}
                      />
                    ) : (
                      <div
                        className="flex items-center gap-2.5 py-1 text-sm"
                        style={{ color: 'var(--ink-secondary)' }}
                      >
                        <span
                          className="w-2 h-2 rounded-full animate-soft-pulse"
                          style={{ backgroundColor: 'var(--accent)' }}
                        />
                        <span>{turn.statusLabel || 'Thinking...'}</span>
                      </div>
                    )}

                    {!turn.isStreaming && turn.content && (
                      <div
                        className="pt-3 flex flex-wrap items-center justify-between gap-2"
                        style={{ borderTop: '1px solid var(--border-subtle)' }}
                      >
                        <div className="flex flex-wrap items-center gap-1.5">
                          {citations.map((c) => {
                            const isWeb = c.source_type === 'web';
                            const isMcp = c.source_type === 'mcp';
                            return (
                              <button
                                key={`${c.chunk_id}-${c.index}`}
                                type="button"
                                onClick={() => openCitation(citations, c.index)}
                                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs transition-colors cursor-pointer"
                                style={
                                  isWeb
                                    ? {
                                        backgroundColor: 'var(--info-soft)',
                                        border: '1px solid var(--info-border)',
                                        color: 'var(--info)',
                                      }
                                    : isMcp
                                      ? {
                                          backgroundColor: 'var(--accent-soft)',
                                          border: '1px solid var(--border-accent)',
                                          color: 'var(--accent)',
                                        }
                                      : {
                                          backgroundColor: 'var(--bg-surface-2)',
                                          border: '1px solid var(--border-subtle)',
                                          color: 'var(--ink-primary)',
                                        }
                                }
                              >
                                <span
                                  className="font-mono-tech text-[11px] font-semibold"
                                  style={{ color: isWeb ? 'var(--info)' : 'var(--accent)' }}
                                >
                                  [{c.index}]
                                </span>
                                {isWeb && <Globe className="w-3 h-3 shrink-0" />}
                                {isMcp && <Plug className="w-3 h-3 shrink-0" />}
                                <span className="max-w-[160px] truncate font-medium">
                                  {isMcp ? c.section_title || c.document_name : c.document_name}
                                </span>
                                {!isWeb && !isMcp && (
                                  <span style={{ color: 'var(--ink-muted)' }}>p.{c.page_number}</span>
                                )}
                              </button>
                            );
                          })}
                        </div>

                        <div className="flex items-center gap-1 ml-auto">
                          <button
                            type="button"
                            onClick={() => handleSpeakMessage(turn.id, turn.content)}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                            style={
                              isSpeaking || isLoadingSpeech
                                ? {
                                    backgroundColor: 'var(--accent-soft)',
                                    color: 'var(--accent)',
                                    border: '1px solid var(--border-accent)',
                                  }
                                : {
                                    color: 'var(--ink-muted)',
                                  }
                            }
                          >
                            {isLoadingSpeech ? (
                              <>
                                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                                <span>Loading...</span>
                              </>
                            ) : isSpeaking ? (
                              <>
                                <Square className="w-3 h-3 fill-current" />
                                <span>Stop</span>
                              </>
                            ) : (
                              <>
                                <Volume2 className="w-3.5 h-3.5" />
                                <span>Listen</span>
                              </>
                            )}
                          </button>

                          <button
                            type="button"
                            onClick={() => handleCopy(turn.id, turn.content)}
                            className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                            style={{ color: 'var(--ink-muted)' }}
                          >
                            {copiedId === turn.id ? (
                              <>
                                <Check className="w-3.5 h-3.5" style={{ color: 'var(--success)' }} />
                                <span style={{ color: 'var(--success)' }}>Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy className="w-3.5 h-3.5" />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Clean Floating Multimodal + Voice Composer */}
        <div className="px-5 md:px-10 pb-5 pt-2 shrink-0">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDraggingImage(true);
            }}
            onDragLeave={() => setIsDraggingImage(false)}
            onDrop={handleDrop}
            className="max-w-3xl mx-auto surface-elevated rounded-2xl p-2.5 space-y-2 transition-colors"
            style={{
              borderColor: isDraggingImage ? 'var(--accent)' : undefined,
            }}
          >
            {/* Media / Voice inline feedback notice */}
            {mediaNotice && (
              <div
                className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--danger-soft)',
                  border: '1px solid var(--danger-border)',
                  color: 'var(--danger)',
                }}
              >
                <span>{mediaNotice}</span>
                <button
                  type="button"
                  onClick={() => setMediaNotice(null)}
                  className="p-0.5 rounded hover:opacity-75 cursor-pointer"
                  aria-label="Dismiss notice"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {/* Active GitHub Repository Context Banner */}
            {activeGithubRepo && (
              <div
                className="flex items-center justify-between gap-2 px-3 py-1.5 rounded-xl text-xs"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  border: '1px solid var(--border-accent)',
                  color: 'var(--accent)',
                }}
              >
                <span className="inline-flex items-center gap-1.5 truncate font-medium">
                  <GitBranch className="w-3.5 h-3.5 shrink-0" />
                  <span className="truncate font-mono-tech">{activeGithubRepo.fullName}</span>
                  <span className="opacity-75">@{activeGithubRepo.ref}</span>
                </span>
                <button
                  type="button"
                  onClick={() => setActiveGithubRepo(null)}
                  className="p-0.5 rounded hover:opacity-75 cursor-pointer shrink-0"
                  title="Detach repository from chat"
                  aria-label="Detach repository"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}

            {/* Attached Image Thumbnails */}
            {attachedImages.length > 0 && (
              <div className="flex flex-wrap gap-2 px-2 pt-1">
                {attachedImages.map((img, idx) => (
                  <div
                    key={`${img.filename}-${idx}`}
                    className="relative group rounded-xl overflow-hidden"
                    style={{ border: '1px solid var(--border-subtle)' }}
                  >
                    <img
                      src={img.previewUrl}
                      alt={img.filename}
                      className="w-16 h-16 object-cover block"
                    />
                    <button
                      type="button"
                      onClick={() => removeAttachedImage(idx)}
                      className="absolute top-1 right-1 w-5 h-5 rounded-full flex items-center justify-center bg-black/70 text-white opacity-90 hover:opacity-100 cursor-pointer"
                      aria-label={`Remove ${img.filename}`}
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}

            {/* Live Recording / Transcribing Indicator */}
            {(isRecording || isTranscribing) && (
              <div
                className="flex items-center justify-between gap-3 px-3 py-2 rounded-xl text-xs font-medium"
                style={{
                  backgroundColor: isRecording ? 'var(--danger-soft)' : 'var(--accent-soft)',
                  border: `1px solid ${isRecording ? 'var(--danger-border)' : 'var(--border-accent)'}`,
                  color: isRecording ? 'var(--danger)' : 'var(--accent)',
                }}
              >
                <div className="flex items-center gap-2">
                  {isRecording ? (
                    <>
                      <span
                        className="w-2 h-2 rounded-full animate-pulse"
                        style={{ backgroundColor: 'var(--danger)' }}
                      />
                      <span>Listening... {formatDuration(recordingSec)}</span>
                    </>
                  ) : (
                    <>
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                      <span>Transcribing speech...</span>
                    </>
                  )}
                </div>

                {isRecording && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={cancelRecording}
                      className="px-2 py-1 rounded-lg text-[11px] font-semibold hover:opacity-80 cursor-pointer"
                      style={{ color: 'var(--ink-secondary)' }}
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={stopAndTranscribe}
                      className="px-2.5 py-1 rounded-lg text-[11px] font-semibold cursor-pointer"
                      style={{
                        backgroundColor: 'var(--danger)',
                        color: '#ffffff',
                      }}
                    >
                      Stop &amp; Send
                    </button>
                  </div>
                )}
              </div>
            )}

            <div className="flex items-end gap-2">
              <textarea
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={handlePaste}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder={
                  activeGithubRepo
                    ? `Ask anything about ${activeGithubRepo.fullName} (any file, architecture, or compare with docs)...`
                    : attachedImages.length > 0
                      ? 'Ask a question about the attached image(s)...'
                      : webSearchEnabled
                        ? 'Ask, speak, paste an image, or paste a GitHub repo URL...'
                        : 'Ask about docs, paste an image or GitHub URL, or click mic to speak...'
                }
                className="flex-1 bg-transparent px-3 py-2 text-sm resize-none focus:outline-none max-h-36"
                style={{ color: 'var(--ink-primary)' }}
              />

              {/* Voice Input Mic Button (Sarvam STT) */}
              <button
                type="button"
                onClick={toggleMicRecording}
                disabled={isStreaming || isTranscribing}
                className="w-9 h-9 rounded-xl flex items-center justify-center transition-all disabled:opacity-35 cursor-pointer shrink-0"
                style={
                  isRecording
                    ? {
                        backgroundColor: 'var(--danger)',
                        color: '#ffffff',
                      }
                    : {
                        backgroundColor: 'var(--bg-surface-2)',
                        color: 'var(--ink-secondary)',
                        border: '1px solid var(--border-subtle)',
                      }
                }
                title={isRecording ? 'Stop recording' : 'Ask by speaking'}
                aria-label={isRecording ? 'Stop voice recording' : 'Start voice recording'}
              >
                {isTranscribing ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : isRecording ? (
                  <Square className="w-3.5 h-3.5 fill-current" />
                ) : (
                  <Mic className="w-4 h-4" />
                )}
              </button>

              <button
                type="button"
                onClick={() => handleSubmit()}
                disabled={(!input.trim() && attachedImages.length === 0) || isStreaming || isRecording}
                className="w-9 h-9 rounded-xl flex items-center justify-center transition-opacity disabled:opacity-35 cursor-pointer shrink-0"
                style={{
                  backgroundColor: 'var(--accent)',
                  color: 'var(--accent-ink)',
                }}
                aria-label="Send message"
              >
                <ArrowUp className="w-4 h-4" />
              </button>
            </div>

            <div className="flex items-center justify-between gap-2 px-2 pt-0.5">
              <div className="flex items-center gap-1.5">
                {/* Attach Image Button */}
                <button
                  type="button"
                  disabled={isStreaming || attachedImages.length >= MAX_ATTACHED_IMAGES}
                  onClick={() => imageInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors disabled:opacity-40 cursor-pointer"
                  style={
                    attachedImages.length > 0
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
                  title="Attach or paste images (PNG, JPEG, WEBP)"
                >
                  <ImagePlus className="w-3.5 h-3.5" />
                  <span>
                    {attachedImages.length > 0
                      ? `Images (${attachedImages.length})`
                      : 'Add Image'}
                  </span>
                </button>
                <input
                  ref={imageInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/webp,image/gif"
                  multiple
                  className="hidden"
                  onChange={(e) => {
                    if (e.target.files) addImageFiles(e.target.files);
                    e.target.value = '';
                  }}
                />

                {/* Web Search Toggle */}
                <button
                  type="button"
                  onClick={() => setWebSearchEnabled(!webSearchEnabled)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                  style={
                    webSearchEnabled
                      ? {
                          backgroundColor: 'var(--info-soft)',
                          color: 'var(--info)',
                          border: '1px solid var(--info-border)',
                        }
                      : {
                          backgroundColor: 'var(--bg-surface-2)',
                          color: 'var(--ink-muted)',
                          border: '1px solid var(--border-subtle)',
                        }
                  }
                >
                  <Globe className="w-3.5 h-3.5" />
                  <span>{webSearchEnabled ? 'Web: On' : 'Web: Off'}</span>
                </button>

                {/* Universal MCP Connectors Toggle */}
                <button
                  type="button"
                  onClick={() => setMcpEnabled(!mcpEnabled)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs font-medium transition-colors cursor-pointer"
                  style={
                    mcpEnabled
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
                  title="Enable/disable connected MCP servers (GitHub & custom connectors)"
                >
                  <Plug className="w-3.5 h-3.5" />
                  <span>
                    {mcpEnabled
                      ? `MCP (${mcpServers.filter((s) => s.enabled).length})`
                      : 'MCP: Off'}
                  </span>
                </button>

                <Link
                  to="/connectors"
                  className="hidden sm:inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11.5px] font-medium hover:underline"
                  style={{ color: 'var(--ink-muted)' }}
                >
                  <span>Repos &amp; Servers</span>
                </Link>
              </div>

              <span className="text-[11px] hidden sm:inline" style={{ color: 'var(--ink-muted)' }}>
                Click any message to listen · Paste images with Ctrl+V
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Slide-Over Sources Panel (Opens Only When Clicking a Citation) */}
      {activeCitationIndex !== null && (
        <SourcesPanel
          citations={activeCitations}
          activeIndex={activeCitationIndex}
          onSelect={(idx) => openCitation(activeCitations, idx)}
          onClose={closeCitations}
        />
      )}
    </div>
  );
}
