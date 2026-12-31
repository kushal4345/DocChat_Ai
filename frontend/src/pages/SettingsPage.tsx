import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  CheckCircle2,
  Globe,
  Laptop,
  Loader2,
  Lock,
  LogOut,
  Mic,
  Moon,
  Sun,
  User,
  Volume2,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useTheme, type ThemeMode } from '../context/ThemeContext';
import type { AnswerStyle } from '../types/rag';

const THEME_OPTIONS: Array<{ id: ThemeMode; label: string; icon: typeof Sun }> = [
  { id: 'light', label: 'Light', icon: Sun },
  { id: 'dark', label: 'Dark', icon: Moon },
  { id: 'system', label: 'System', icon: Laptop },
];

const ANSWER_STYLES: Array<{ id: AnswerStyle; title: string; desc: string }> = [
  {
    id: 'balanced',
    title: 'Balanced',
    desc: 'Best mix of thorough citations and fast responses.',
  },
  {
    id: 'thorough',
    title: 'Thorough',
    desc: 'Cross-checks more passages for complex research questions.',
  },
  {
    id: 'concise',
    title: 'Quick & Concise',
    desc: 'Streamlined answers for rapid document lookups.',
  },
];

const VOICE_SPEAKERS = [
  { id: 'shubh', label: 'Shubh (Male)' },
  { id: 'priya', label: 'Priya (Female)' },
  { id: 'ritu', label: 'Ritu (Female)' },
  { id: 'rahul', label: 'Rahul (Male)' },
  { id: 'rohan', label: 'Rohan (Male)' },
  { id: 'neha', label: 'Neha (Female)' },
];

const VOICE_LANGUAGES = [
  { code: 'auto', label: 'Auto-detect language' },
  { code: 'en-IN', label: 'English (India)' },
  { code: 'hi-IN', label: 'Hindi' },
  { code: 'bn-IN', label: 'Bengali' },
  { code: 'ta-IN', label: 'Tamil' },
  { code: 'te-IN', label: 'Telugu' },
  { code: 'mr-IN', label: 'Marathi' },
  { code: 'gu-IN', label: 'Gujarati' },
  { code: 'kn-IN', label: 'Kannada' },
  { code: 'ml-IN', label: 'Malayalam' },
  { code: 'pa-IN', label: 'Punjabi' },
  { code: 'od-IN', label: 'Odia' },
];

export function SettingsPage() {
  const navigate = useNavigate();
  const { user, preferences, updatePreferences, updateProfile, logout } = useAuth();
  const { mode, setMode } = useTheme();

  const [fullName, setFullName] = useState(user?.full_name ?? '');
  const [savingName, setSavingName] = useState(false);
  const [nameFeedback, setNameFeedback] = useState<{ ok: boolean; text: string } | null>(null);

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [savingPw, setSavingPw] = useState(false);
  const [pwFeedback, setPwFeedback] = useState<{ ok: boolean; text: string } | null>(null);

  const handleSaveName = async (e: FormEvent) => {
    e.preventDefault();
    setSavingName(true);
    setNameFeedback(null);
    try {
      await updateProfile({ full_name: fullName.trim() });
      setNameFeedback({ ok: true, text: 'Profile updated.' });
    } catch (err) {
      setNameFeedback({
        ok: false,
        text: err instanceof Error ? err.message : 'Unable to update profile.',
      });
    } finally {
      setSavingName(false);
    }
  };

  const handleChangePassword = async (e: FormEvent) => {
    e.preventDefault();
    setPwFeedback(null);
    if (newPassword.length < 8) {
      setPwFeedback({ ok: false, text: 'New password must be at least 8 characters.' });
      return;
    }
    if (newPassword !== confirmPassword) {
      setPwFeedback({ ok: false, text: 'New passwords do not match.' });
      return;
    }
    setSavingPw(true);
    try {
      await updateProfile({ current_password: currentPassword, new_password: newPassword });
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      setPwFeedback({ ok: true, text: 'Password updated successfully.' });
    } catch (err) {
      setPwFeedback({
        ok: false,
        text: err instanceof Error ? err.message : 'Could not update password.',
      });
    } finally {
      setSavingPw(false);
    }
  };

  const handleSignOut = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  return (
    <div className="flex-1 overflow-y-auto px-5 md:px-10 py-8">
      <div className="max-w-3xl mx-auto space-y-6 animate-fade-up">
        <div>
          <h1 className="font-display text-2xl font-bold tracking-tight">Settings</h1>
          <p className="text-sm mt-1" style={{ color: 'var(--ink-secondary)' }}>
            Manage your account profile, theme appearance, and assistant preferences.
          </p>
        </div>

        {/* Profile Section */}
        <section className="surface-card rounded-2xl p-6 space-y-4">
          <div className="flex items-center gap-2.5">
            <User className="w-4 h-4" style={{ color: 'var(--accent)' }} />
            <h2 className="font-display text-base font-bold">Profile</h2>
          </div>

          <form onSubmit={handleSaveName} className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <label className="space-y-1.5">
                <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                  Full name
                </span>
                <input
                  type="text"
                  required
                  minLength={2}
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-input)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                />
              </label>

              <label className="space-y-1.5">
                <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                  Email address
                </span>
                <input
                  type="email"
                  disabled
                  value={user?.email ?? ''}
                  className="w-full rounded-xl px-3.5 py-2.5 text-sm opacity-70 cursor-not-allowed"
                  style={{
                    backgroundColor: 'var(--bg-surface-2)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-secondary)',
                  }}
                />
              </label>
            </div>

            {nameFeedback && (
              <div
                className="flex items-center gap-2 text-xs font-medium"
                style={{ color: nameFeedback.ok ? 'var(--success)' : 'var(--danger)' }}
              >
                {nameFeedback.ok ? (
                  <CheckCircle2 className="w-4 h-4" />
                ) : (
                  <AlertCircle className="w-4 h-4" />
                )}
                <span>{nameFeedback.text}</span>
              </div>
            )}

            <div className="flex items-center justify-between pt-1">
              <span className="text-xs" style={{ color: 'var(--ink-muted)' }}>
                Signed in via {user?.auth_provider === 'github' ? 'GitHub' : 'Email & Password'}
              </span>
              <button
                type="submit"
                disabled={savingName || !fullName.trim()}
                className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 disabled:opacity-40 cursor-pointer"
                style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
              >
                {savingName && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                Save changes
              </button>
            </div>
          </form>
        </section>

        {/* Appearance Section */}
        <section className="surface-card rounded-2xl p-6 space-y-4">
          <div>
            <h2 className="font-display text-base font-bold">Appearance</h2>
            <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
              Choose how DocChat AI looks on this device.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-3">
            {THEME_OPTIONS.map(({ id, label, icon: Icon }) => {
              const active = mode === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setMode(id)}
                  className="p-3.5 rounded-xl flex flex-col items-center gap-2 text-xs font-semibold transition-all cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-surface-2)',
                    border: `1.5px solid ${active ? 'var(--accent)' : 'var(--border-subtle)'}`,
                    color: active ? 'var(--accent)' : 'var(--ink-primary)',
                  }}
                >
                  <Icon className="w-4 h-4" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Assistant Preferences */}
        <section className="surface-card rounded-2xl p-6 space-y-5">
          <div>
            <h2 className="font-display text-base font-bold">Assistant Preferences</h2>
            <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
              Customize default chat behavior across your workspace.
            </p>
          </div>

          <div className="space-y-2.5">
            <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
              Response style
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {ANSWER_STYLES.map((style) => {
                const active = preferences.answerStyle === style.id;
                return (
                  <button
                    key={style.id}
                    type="button"
                    onClick={() => updatePreferences({ answerStyle: style.id })}
                    className="p-3.5 rounded-xl text-left transition-all cursor-pointer"
                    style={{
                      backgroundColor: active ? 'var(--accent-soft)' : 'var(--bg-surface-2)',
                      border: `1.5px solid ${active ? 'var(--accent)' : 'var(--border-subtle)'}`,
                    }}
                  >
                    <div className="text-xs font-semibold">{style.title}</div>
                    <p className="text-[11px] mt-1 leading-relaxed" style={{ color: 'var(--ink-secondary)' }}>
                      {style.desc}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          <div
            className="flex items-center justify-between gap-4 pt-4"
            style={{ borderTop: '1px solid var(--border-subtle)' }}
          >
            <div className="flex items-start gap-3">
              <div
                className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0"
                style={{ backgroundColor: 'var(--info-soft)', color: 'var(--info)' }}
              >
                <Globe className="w-4 h-4" />
              </div>
              <div>
                <p className="text-sm font-semibold">Enable Web Search by default</p>
                <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                  Automatically supplement answers with live web results when information isn&apos;t in your files.
                </p>
              </div>
            </div>

            <button
              type="button"
              role="switch"
              aria-checked={preferences.defaultWebSearch}
              onClick={() =>
                updatePreferences({ defaultWebSearch: !preferences.defaultWebSearch })
              }
              className="w-11 h-6 rounded-full p-0.5 transition-colors flex items-center shrink-0 cursor-pointer"
              style={{
                backgroundColor: preferences.defaultWebSearch
                  ? 'var(--accent)'
                  : 'var(--border-strong)',
                justifyContent: preferences.defaultWebSearch ? 'flex-end' : 'flex-start',
              }}
            >
              <span className="w-5 h-5 rounded-full bg-white shadow-sm block" />
            </button>
          </div>
        </section>

        {/* Voice & Speech Section */}
        <section className="surface-card rounded-2xl p-6 space-y-5">
          <div className="flex items-center gap-2.5">
            <Volume2 className="w-4 h-4" style={{ color: 'var(--accent)' }} />
            <div>
              <h2 className="font-display text-base font-bold">Voice &amp; Speech</h2>
              <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                Configure voice input (mic) and click-to-speak playback on chat messages.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <label className="space-y-1.5">
              <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Voice speaker
              </span>
              <select
                value={preferences.voiceSpeaker}
                onChange={(e) => updatePreferences({ voiceSpeaker: e.target.value })}
                className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-input)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              >
                {VOICE_SPEAKERS.map((sp) => (
                  <option key={sp.id} value={sp.id}>
                    {sp.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="space-y-1.5">
              <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                Speech language
              </span>
              <select
                value={preferences.voiceLanguage}
                onChange={(e) => updatePreferences({ voiceLanguage: e.target.value })}
                className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                style={{
                  backgroundColor: 'var(--bg-input)',
                  border: '1px solid var(--border-subtle)',
                  color: 'var(--ink-primary)',
                }}
              >
                {VOICE_LANGUAGES.map((lang) => (
                  <option key={lang.code} value={lang.code}>
                    {lang.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div
            className="flex items-center justify-between gap-4 pt-4"
            style={{ borderTop: '1px solid var(--border-subtle)' }}
          >
            <div className="flex items-start gap-3">
              <div
                className="w-9 h-9 rounded-xl flex items-center justify-center shrink-0"
                style={{ backgroundColor: 'var(--accent-soft)', color: 'var(--accent)' }}
              >
                <Mic className="w-4 h-4" />
              </div>
              <div>
                <p className="text-sm font-semibold">Auto-send after voice recording</p>
                <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
                  Automatically send your spoken question as soon as transcription finishes.
                </p>
              </div>
            </div>

            <button
              type="button"
              role="switch"
              aria-checked={preferences.autoSendVoice}
              onClick={() => updatePreferences({ autoSendVoice: !preferences.autoSendVoice })}
              className="w-11 h-6 rounded-full p-0.5 transition-colors flex items-center shrink-0 cursor-pointer"
              style={{
                backgroundColor: preferences.autoSendVoice
                  ? 'var(--accent)'
                  : 'var(--border-strong)',
                justifyContent: preferences.autoSendVoice ? 'flex-end' : 'flex-start',
              }}
            >
              <span className="w-5 h-5 rounded-full bg-white shadow-sm block" />
            </button>
          </div>
        </section>

        {/* Security & Password */}
        {user?.auth_provider === 'email' && (
          <section className="surface-card rounded-2xl p-6 space-y-4">
            <div className="flex items-center gap-2.5">
              <Lock className="w-4 h-4" style={{ color: 'var(--accent)' }} />
              <h2 className="font-display text-base font-bold">Password &amp; Security</h2>
            </div>

            <form onSubmit={handleChangePassword} className="space-y-3.5">
              <label className="block space-y-1.5">
                <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                  Current password
                </span>
                <input
                  type="password"
                  required
                  value={currentPassword}
                  onChange={(e) => setCurrentPassword(e.target.value)}
                  className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                  style={{
                    backgroundColor: 'var(--bg-input)',
                    border: '1px solid var(--border-subtle)',
                    color: 'var(--ink-primary)',
                  }}
                />
              </label>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                <label className="space-y-1.5">
                  <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                    New password
                  </span>
                  <input
                    type="password"
                    required
                    minLength={8}
                    value={newPassword}
                    onChange={(e) => setNewPassword(e.target.value)}
                    placeholder="Minimum 8 characters"
                    className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  />
                </label>

                <label className="space-y-1.5">
                  <span className="block text-xs font-medium" style={{ color: 'var(--ink-secondary)' }}>
                    Confirm new password
                  </span>
                  <input
                    type="password"
                    required
                    minLength={8}
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    className="w-full rounded-xl px-3.5 py-2.5 text-sm focus:outline-none"
                    style={{
                      backgroundColor: 'var(--bg-input)',
                      border: '1px solid var(--border-subtle)',
                      color: 'var(--ink-primary)',
                    }}
                  />
                </label>
              </div>

              {pwFeedback && (
                <div
                  className="flex items-center gap-2 text-xs font-medium"
                  style={{ color: pwFeedback.ok ? 'var(--success)' : 'var(--danger)' }}
                >
                  {pwFeedback.ok ? (
                    <CheckCircle2 className="w-4 h-4" />
                  ) : (
                    <AlertCircle className="w-4 h-4" />
                  )}
                  <span>{pwFeedback.text}</span>
                </div>
              )}

              <div className="flex justify-end pt-1">
                <button
                  type="submit"
                  disabled={savingPw}
                  className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 disabled:opacity-40 cursor-pointer"
                  style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
                >
                  {savingPw && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  Update password
                </button>
              </div>
            </form>
          </section>
        )}

        {/* Session Sign Out */}
        <section className="surface-card rounded-2xl p-6 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-sm font-bold">Sign out of DocChat AI</h2>
            <p className="text-xs mt-0.5" style={{ color: 'var(--ink-secondary)' }}>
              End your current session on this browser.
            </p>
          </div>
          <button
            type="button"
            onClick={handleSignOut}
            className="px-4 py-2 rounded-xl text-xs font-semibold inline-flex items-center gap-2 cursor-pointer"
            style={{
              backgroundColor: 'var(--danger-soft)',
              border: '1px solid var(--danger-border)',
              color: 'var(--danger)',
            }}
          >
            <LogOut className="w-3.5 h-3.5" />
            Sign out
          </button>
        </section>
      </div>
    </div>
  );
}
