/**
 * ============================================================================
 * AUTHENTICATED API & SSE STREAMING CLIENT (JWT + Automatic Token Refresh)
 * ============================================================================
 */

import type {
  AgentStep,
  AuthProvidersResponse,
  AuthResponse,
  ChatResponse,
  ChunkingStrategy,
  DocumentRecord,
  ImageAttachment,
  IngestionResult,
  RetrievalConfig,
  SpeechStatusResponse,
  STTResponse,
  SummarizationMode,
  SummarizeResponse,
  UserPublic,
} from '../types/rag';

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';
const ACCESS_KEY = 'docchat_access_token';
const REFRESH_KEY = 'docchat_refresh_token';

type UnauthorizedListener = () => void;
let unauthorizedListener: UnauthorizedListener | null = null;
let inflightRefresh: Promise<string | null> | null = null;

export const tokenStorage = {
  getAccessToken(): string | null {
    return window.localStorage.getItem(ACCESS_KEY);
  },
  getRefreshToken(): string | null {
    return window.localStorage.getItem(REFRESH_KEY);
  },
  setTokens(accessToken: string, refreshToken: string): void {
    window.localStorage.setItem(ACCESS_KEY, accessToken);
    window.localStorage.setItem(REFRESH_KEY, refreshToken);
  },
  clear(): void {
    window.localStorage.removeItem(ACCESS_KEY);
    window.localStorage.removeItem(REFRESH_KEY);
  },
};

export function setUnauthorizedListener(fn: UnauthorizedListener | null): void {
  unauthorizedListener = fn;
}

async function tryRefreshAccessToken(): Promise<string | null> {
  if (inflightRefresh) return inflightRefresh;

  const refreshToken = tokenStorage.getRefreshToken();
  if (!refreshToken) return null;

  inflightRefresh = (async () => {
    try {
      const resp = await fetch(`${API_BASE}/api/auth/refresh`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ refresh_token: refreshToken }),
      });
      if (!resp.ok) {
        tokenStorage.clear();
        unauthorizedListener?.();
        return null;
      }
      const data = (await resp.json()) as AuthResponse;
      tokenStorage.setTokens(data.access_token, data.refresh_token);
      return data.access_token;
    } catch {
      return null;
    } finally {
      inflightRefresh = null;
    }
  })();

  return inflightRefresh;
}

async function authFetch(input: string, init: RequestInit = {}, retryOn401 = true): Promise<Response> {
  const headers = new Headers(init.headers);
  const accessToken = tokenStorage.getAccessToken();
  if (accessToken && !headers.has('Authorization')) {
    headers.set('Authorization', `Bearer ${accessToken}`);
  }

  const resp = await fetch(`${API_BASE}${input}`, { ...init, headers });

  if (resp.status === 401 && retryOn401) {
    const newToken = await tryRefreshAccessToken();
    if (newToken) {
      const retryHeaders = new Headers(init.headers);
      retryHeaders.set('Authorization', `Bearer ${newToken}`);
      return fetch(`${API_BASE}${input}`, { ...init, headers: retryHeaders });
    }
    tokenStorage.clear();
    unauthorizedListener?.();
  }

  return resp;
}

async function handleJson<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const err = await resp.json();
      if (typeof err.detail === 'string') {
        detail = err.detail;
      } else if (Array.isArray(err.detail) && err.detail[0]?.msg) {
        detail = String(err.detail[0].msg);
      } else {
        detail = JSON.stringify(err);
      }
    } catch {
      const txt = await resp.text();
      if (txt) detail = txt;
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  // -------------------------------------------------------------------------
  // Authentication
  // -------------------------------------------------------------------------
  async getAuthProviders(): Promise<AuthProvidersResponse> {
    return handleJson<AuthProvidersResponse>(await fetch(`${API_BASE}/api/auth/providers`));
  },

  getGithubAuthUrl(): string {
    return `${API_BASE}/api/auth/github/start`;
  },

  async signup(payload: {
    full_name: string;
    email: string;
    password: string;
  }): Promise<AuthResponse> {
    return handleJson<AuthResponse>(
      await fetch(`${API_BASE}/api/auth/signup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
    );
  },

  async login(payload: { email: string; password: string }): Promise<AuthResponse> {
    return handleJson<AuthResponse>(
      await fetch(`${API_BASE}/api/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
    );
  },

  async logout(): Promise<void> {
    const refreshToken = tokenStorage.getRefreshToken();
    try {
      if (refreshToken) {
        await fetch(`${API_BASE}/api/auth/logout`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ refresh_token: refreshToken }),
        });
      }
    } finally {
      tokenStorage.clear();
    }
  },

  async getMe(): Promise<UserPublic> {
    return handleJson<UserPublic>(await authFetch('/api/auth/me'));
  },

  async updateProfile(payload: {
    full_name?: string;
    current_password?: string;
    new_password?: string;
  }): Promise<UserPublic> {
    return handleJson<UserPublic>(
      await authFetch('/api/auth/me', {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }),
    );
  },

  // -------------------------------------------------------------------------
  // Documents
  // -------------------------------------------------------------------------
  async listDocuments(): Promise<DocumentRecord[]> {
    return handleJson<DocumentRecord[]>(await authFetch('/api/documents'));
  },

  async uploadDocument(
    file: File,
    strategy: ChunkingStrategy = 'parent_child',
    contextualEnrichment = true,
  ): Promise<IngestionResult> {
    const form = new FormData();
    form.append('file', file);
    form.append('chunking_strategy', strategy);
    form.append('contextual_enrichment', String(contextualEnrichment));
    return handleJson<IngestionResult>(
      await authFetch('/api/documents/upload', {
        method: 'POST',
        body: form,
      }),
    );
  },

  async loadSampleDocuments(): Promise<IngestionResult[]> {
    return handleJson<IngestionResult[]>(
      await authFetch('/api/documents/load-samples?chunking_strategy=parent_child', {
        method: 'POST',
      }),
    );
  },

  async deleteDocument(docId: string): Promise<void> {
    await handleJson(await authFetch(`/api/documents/${docId}`, { method: 'DELETE' }));
  },

  // -------------------------------------------------------------------------
  // Chat & Summaries
  // -------------------------------------------------------------------------
  async clearChatHistory(sessionId: string): Promise<void> {
    await handleJson(
      await authFetch(`/api/chat/history/${encodeURIComponent(sessionId)}`, {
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
      await authFetch('/api/summarize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(params),
      }),
    );
  },

  async streamChat(
    params: {
      query: string;
      session_id: string;
      config: RetrievalConfig;
      images?: ImageAttachment[];
    },
    callbacks: {
      onStep: (step: AgentStep) => void;
      onToken: (token: string) => void;
      onDone: (response: ChatResponse) => void;
      onError: (message: string) => void;
    },
  ): Promise<void> {
    const resp = await authFetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });

    if (!resp.ok || !resp.body) {
      let msg = `Request failed (${resp.status})`;
      try {
        const err = await resp.json();
        msg = err.detail || msg;
      } catch {
        const txt = await resp.text();
        if (txt) msg = txt;
      }
      callbacks.onError(msg);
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
          callbacks.onError((parsed as { message: string }).message || 'Something went wrong');
        }
      } catch {
        // Ignore partial SSE JSON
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

  // -------------------------------------------------------------------------
  // Sarvam AI Speech (STT & TTS)
  // -------------------------------------------------------------------------
  async getSpeechStatus(): Promise<SpeechStatusResponse> {
    return handleJson<SpeechStatusResponse>(await authFetch('/api/speech/status'));
  },

  async transcribeAudio(audioBlob: Blob, languageCode = 'unknown'): Promise<STTResponse> {
    const form = new FormData();
    form.append('file', audioBlob, 'recording.wav');
    form.append('language_code', languageCode === 'auto' ? 'unknown' : languageCode);
    return handleJson<STTResponse>(
      await authFetch('/api/speech/stt', {
        method: 'POST',
        body: form,
      }),
    );
  },

  async synthesizeSpeech(params: {
    text: string;
    language_code?: string;
    speaker?: string;
    pace?: number;
  }): Promise<Blob> {
    const resp = await authFetch('/api/speech/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    if (!resp.ok) {
      let detail = `Speech synthesis failed (${resp.status})`;
      try {
        const err = await resp.json();
        if (typeof err.detail === 'string') detail = err.detail;
      } catch {
        // Ignore non-JSON error
      }
      throw new Error(detail);
    }
    return resp.blob();
  },
};
