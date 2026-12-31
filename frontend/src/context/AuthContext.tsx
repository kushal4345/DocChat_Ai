import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import { api, setUnauthorizedListener, tokenStorage } from '../api/client';
import {
  DEFAULT_USER_PREFERENCES,
  type UserPreferences,
  type UserPublic,
} from '../types/rag';

interface AuthContextValue {
  user: UserPublic | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  preferences: UserPreferences;
  updatePreferences: (patch: Partial<UserPreferences>) => void;
  login: (email: string, password: string) => Promise<void>;
  signup: (fullName: string, email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  completeOAuth: (accessToken: string, refreshToken: string) => Promise<void>;
  updateProfile: (payload: {
    full_name?: string;
    current_password?: string;
    new_password?: string;
  }) => Promise<UserPublic>;
}

const PREFS_PREFIX = 'docchat_prefs_';
const AuthContext = createContext<AuthContextValue | null>(null);

function loadPreferences(userId: string): UserPreferences {
  try {
    const raw = window.localStorage.getItem(`${PREFS_PREFIX}${userId}`);
    if (!raw) return DEFAULT_USER_PREFERENCES;
    return { ...DEFAULT_USER_PREFERENCES, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_USER_PREFERENCES;
  }
}

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<UserPublic | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [preferences, setPreferences] = useState<UserPreferences>(DEFAULT_USER_PREFERENCES);

  const hydrateUser = useCallback(async () => {
    const token = tokenStorage.getAccessToken();
    if (!token) {
      setUser(null);
      setIsLoading(false);
      return;
    }
    try {
      const me = await api.getMe();
      setUser(me);
      setPreferences(loadPreferences(me.user_id));
    } catch {
      tokenStorage.clear();
      setUser(null);
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    setUnauthorizedListener(() => {
      setUser(null);
    });
    hydrateUser();
    return () => setUnauthorizedListener(null);
  }, [hydrateUser]);

  const updatePreferences = useCallback(
    (patch: Partial<UserPreferences>) => {
      setPreferences((prev) => {
        const next = { ...prev, ...patch };
        if (user) {
          window.localStorage.setItem(`${PREFS_PREFIX}${user.user_id}`, JSON.stringify(next));
        }
        return next;
      });
    },
    [user],
  );

  const login = useCallback(async (email: string, password: string) => {
    const session = await api.login({ email, password });
    tokenStorage.setTokens(session.access_token, session.refresh_token);
    setUser(session.user);
    setPreferences(loadPreferences(session.user.user_id));
  }, []);

  const signup = useCallback(async (fullName: string, email: string, password: string) => {
    const session = await api.signup({ full_name: fullName, email, password });
    tokenStorage.setTokens(session.access_token, session.refresh_token);
    setUser(session.user);
    setPreferences(loadPreferences(session.user.user_id));
  }, []);

  const completeOAuth = useCallback(async (accessToken: string, refreshToken: string) => {
    tokenStorage.setTokens(accessToken, refreshToken);
    const me = await api.getMe();
    setUser(me);
    setPreferences(loadPreferences(me.user_id));
  }, []);

  const logout = useCallback(async () => {
    await api.logout();
    setUser(null);
  }, []);

  const updateProfile = useCallback(
    async (payload: {
      full_name?: string;
      current_password?: string;
      new_password?: string;
    }) => {
      const updated = await api.updateProfile(payload);
      setUser(updated);
      return updated;
    },
    [],
  );

  return (
    <AuthContext.Provider
      value={{
        user,
        isLoading,
        isAuthenticated: user !== null,
        preferences,
        updatePreferences,
        login,
        signup,
        logout,
        completeOAuth,
        updateProfile,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
