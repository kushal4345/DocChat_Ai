/**
 * ============================================================================
 * TYPED API & SERVER-SENT EVENTS (SSE) STREAMING CLIENT
 * ============================================================================
 * Handles all REST calls plus an incremental Fetch ReadableStream SSE parser
 * for `POST /api/chat/stream`, delivering live `step`, `token`, and `done`
 * events directly into React state without buffering.
 */

import type {
  AgentStep,
  ChatResponse,
  ChunkingStrategy,
  DocumentChunksResponse,
  DocumentRecord,
  EvalReport,
  IngestionResult,
  RetrievalConfig,
  SummarizationMode,
  SummarizeResponse,
  SystemInfo,
  TelemetrySummary,
} from '../types/rag';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = await resp.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      detail = await resp.text();
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  async getSystemInfo(): Promise<SystemInfo> {
    return handleJson<SystemInfo>(await fetch(`${API_BASE}/api/system/info`));
  },

  async listDocuments(): Promise<DocumentRecord[]> {
    return handleJson<DocumentRecord[]>(await fetch(`${API_BASE}/api/documents`));
  },

  async uploadDocument(
    file: File,
    strategy: ChunkingStrategy,
    contextualEnrichment: boolean,
  ): Promise<IngestionResult> {
    const form = new FormData();
    form.append('file', file);
    form.append('chunking_strategy', strategy);
    form.append('contextual_enrichment', String(contextualEnrichment));
    return handleJson<IngestionResult>(
      await fetch(`${API_BASE}/api/documents/upload`, {
        method: 'POST',
        body: form,
      }),
    );
  },

  async loadSampleDocuments(strategy: ChunkingStrategy = 'parent_child'): Promise<IngestionResult[]> {
    return handleJson<IngestionResult[]>(
      await fetch(`${API_BASE}/api/documents/load-samples?chunking_strategy=${strategy}`, {
        method: 'POST',
      }),
    );
  },

  async inspectChunks(docId: string): Promise<DocumentChunksResponse> {
    return handleJson<DocumentChunksResponse>(
      await fetch(`${API_BASE}/api/documents/${docId}/chunks`),
    );
  },

  async deleteDocument(docId: string): Promise<void> {
    await handleJson(await fetch(`${API_BASE}/api/documents/${docId}`, { method: 'DELETE' }));
  },

  async clearChatHistory(sessionId: string): Promise<void> {
    await handleJson(
      await fetch(`${API_BASE}/api/chat/history/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
      }),
    );
  },

  async summarizeDocument(params: {
    doc_id: string;
    mode: SummarizationMode;
    focus_query?: string;
    max_words: number;
  }): Promise<SummarizeResponse> {
    return handleJson<SummarizeResponse>(
      await fetch(`${API_BASE}/api/summarize`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      }),
    );
  },

  async runEvaluation(config: RetrievalConfig): Promise<EvalReport> {
    return handleJson<EvalReport>(
      await fetch(`${API_BASE}/api/eval/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config }),
      }),
    );
  },

  async getTelemetry(): Promise<TelemetrySummary> {
    return handleJson<TelemetrySummary>(await fetch(`${API_BASE}/api/eval/telemetry`));
  },

  async clearSemanticCache(): Promise<void> {
    await handleJson(await fetch(`${API_BASE}/api/eval/cache`, { method: 'DELETE' }));
  },

  /**
   * Stream Agentic RAG execution live over SSE (`POST /api/chat/stream`).
   * Parses `event:` and `data:` SSE frames incrementally as chunks arrive.
   */
  async streamChat(
    params: {
      query: string;
      session_id: string;
      config: RetrievalConfig;
    },
    callbacks: {
      onStep: (step: AgentStep) => void;
      onToken: (token: string) => void;
      onDone: (response: ChatResponse) => void;
      onError: (message: string) => void;
    },
  ): Promise<void> {
    const resp = await fetch(`${API_BASE}/api/chat/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });

    if (!resp.ok || !resp.body) {
      const txt = await resp.text();
      callbacks.onError(txt || `HTTP ${resp.status}`);
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    const processFrame = (frame: string) => {
      const lines = frame.split(/\r?\n/);
      let eventName = 'message';
      const dataLines: string[] = [];

      for (const line of lines) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length === 0) return;

      try {
        const parsed = JSON.parse(dataLines.join('\n'));
        if (eventName === 'step') {
          callbacks.onStep(parsed as AgentStep);
        } else if (eventName === 'token') {
          callbacks.onToken((parsed as { text: string }).text || '');
        } else if (eventName === 'done') {
          callbacks.onDone(parsed as ChatResponse);
        } else if (eventName === 'error') {
          callbacks.onError((parsed as { message: string }).message || 'Unknown stream error');
        }
      } catch {
        // Ignore malformed partial frame
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';
      for (const frame of frames) {
        if (frame.trim()) processFrame(frame);
      }
    }
    if (buffer.trim()) {
      processFrame(buffer);
    }
  },
};
