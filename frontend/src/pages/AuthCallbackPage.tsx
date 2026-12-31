import { useEffect, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Loader2 } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export function AuthCallbackPage() {
  const navigate = useNavigate();
  const { completeOAuth } = useAuth();
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const hash = window.location.hash.replace(/^#/, '');
    const params = new URLSearchParams(hash);
    const accessToken = params.get('access_token');
    const refreshToken = params.get('refresh_token');

    if (!accessToken || !refreshToken) {
      setError('Sign-in did not return valid credentials. Please try again.');
      return;
    }

    completeOAuth(accessToken, refreshToken)
      .then(() => {
        window.history.replaceState(null, '', '/chat');
        navigate('/chat', { replace: true });
      })
      .catch(() => {
        setError('Could not complete sign-in. Please try again.');
      });
  }, [completeOAuth, navigate]);

  return (
    <div
      className="min-h-screen flex items-center justify-center p-6"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-primary)' }}
    >
      <div className="surface-card rounded-2xl p-8 max-w-sm w-full text-center space-y-4">
        {error ? (
          <>
            <h2 className="font-display text-lg font-bold">Sign-in interrupted</h2>
            <p className="text-sm" style={{ color: 'var(--ink-secondary)' }}>
              {error}
            </p>
            <Link
              to="/login"
              className="inline-flex items-center justify-center px-4 py-2 rounded-xl text-sm font-semibold"
              style={{ backgroundColor: 'var(--accent)', color: 'var(--accent-ink)' }}
            >
              Back to Sign in
            </Link>
          </>
        ) : (
          <>
            <Loader2
              className="w-7 h-7 animate-spin mx-auto"
              style={{ color: 'var(--accent)' }}
            />
            <p className="text-sm font-medium">Completing sign-in...</p>
          </>
        )}
      </div>
    </div>
  );
}
