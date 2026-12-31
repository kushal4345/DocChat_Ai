import { useState } from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import {
  FileText,
  FolderOpen,
  LogOut,
  Menu,
  MessageSquare,
  Moon,
  Plug,
  Plus,
  Settings,
  Sun,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';
import { useWorkspace } from '../context/WorkspaceContext';
import { BrandMark } from './BrandMark';

function initialsFromName(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return 'U';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export function AppLayout() {
  const navigate = useNavigate();
  const { user, logout } = useAuth();
  const { resolvedTheme, toggleTheme } = useTheme();
  const { documents, mcpServers, startNewChat } = useWorkspace();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const enabledMcpCount = mcpServers.filter((s) => s.enabled).length;

  const navItems = [
    { to: '/chat', label: 'Chat', icon: MessageSquare },
    { to: '/documents', label: 'Documents', icon: FolderOpen, count: documents.length },
    { to: '/connectors', label: 'Connectors', icon: Plug, count: enabledMcpCount },
    { to: '/summarize', label: 'Summaries', icon: FileText },
    { to: '/settings', label: 'Settings', icon: Settings },
  ];

  const handleNewChat = async () => {
    await startNewChat();
    setMobileMenuOpen(false);
    navigate('/chat');
  };

  const handleSignOut = async () => {
    await logout();
    navigate('/login', { replace: true });
  };

  const renderNavContent = () => (
    <div className="flex flex-col h-full">
      {/* Top Brand & Primary New Chat CTA */}
      <div className="px-4 pt-5 pb-4 space-y-4">
        <div className="flex items-center justify-between px-1">
          <BrandMark size="sm" />
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="md:hidden p-1.5 rounded-lg"
            style={{ color: 'var(--ink-secondary)' }}
            aria-label="Close navigation"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <button
          type="button"
          onClick={handleNewChat}
          className="w-full py-2.5 px-3.5 rounded-xl text-sm font-semibold inline-flex items-center justify-center gap-2 transition-opacity hover:opacity-92 cursor-pointer"
          style={{
            backgroundColor: 'var(--accent)',
            color: 'var(--accent-ink)',
          }}
        >
          <Plus className="w-4 h-4" />
          New Chat
        </button>
      </div>

      {/* Primary Multi-Page Navigation */}
      <nav className="flex-1 px-3 py-2 space-y-1">
        {navItems.map(({ to, label, icon: Icon, count }) => (
          <NavLink
            key={to}
            to={to}
            onClick={() => setMobileMenuOpen(false)}
            className="flex items-center justify-between px-3 py-2.5 rounded-xl text-sm font-medium transition-colors"
            style={({ isActive }) =>
              isActive
                ? {
                    backgroundColor: 'var(--accent-soft)',
                    color: 'var(--accent)',
                    fontWeight: 600,
                  }
                : {
                    color: 'var(--ink-secondary)',
                  }
            }
          >
            <span className="inline-flex items-center gap-3">
              <Icon className="w-4 h-4 shrink-0" />
              <span>{label}</span>
            </span>
            {typeof count === 'number' && count > 0 && (
              <span
                className="font-mono-tech text-[11px] font-medium px-2 py-0.5 rounded-full"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  color: 'var(--ink-muted)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                {count}
              </span>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Bottom Theme Toggle & Account Card */}
      <div
        className="p-3 space-y-2.5"
        style={{ borderTop: '1px solid var(--border-subtle)' }}
      >
        <button
          type="button"
          onClick={toggleTheme}
          className="w-full flex items-center justify-between px-3 py-2 rounded-xl text-xs font-medium transition-colors cursor-pointer"
          style={{
            backgroundColor: 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
            color: 'var(--ink-secondary)',
          }}
        >
          <span className="inline-flex items-center gap-2">
            {resolvedTheme === 'dark' ? (
              <Sun className="w-3.5 h-3.5" style={{ color: 'var(--warning)' }} />
            ) : (
              <Moon className="w-3.5 h-3.5" />
            )}
            <span>{resolvedTheme === 'dark' ? 'Light Mode' : 'Dark Mode'}</span>
          </span>
          <span className="text-[11px]" style={{ color: 'var(--ink-muted)' }}>
            {resolvedTheme === 'dark' ? 'Off' : 'On'}
          </span>
        </button>

        {user && (
          <div
            className="flex items-center gap-2.5 p-2 rounded-xl"
            style={{
              backgroundColor: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
            }}
          >
            {user.avatar_url ? (
              <img
                src={user.avatar_url}
                alt={user.full_name}
                className="w-8 h-8 rounded-lg object-cover shrink-0"
              />
            ) : (
              <div
                className="w-8 h-8 rounded-lg flex items-center justify-center text-xs font-bold shrink-0"
                style={{
                  backgroundColor: 'var(--accent-soft)',
                  color: 'var(--accent)',
                }}
              >
                {initialsFromName(user.full_name)}
              </div>
            )}

            <div className="min-w-0 flex-1">
              <p className="text-xs font-semibold truncate" style={{ color: 'var(--ink-primary)' }}>
                {user.full_name}
              </p>
              <p className="text-[11px] truncate" style={{ color: 'var(--ink-muted)' }}>
                {user.email}
              </p>
            </div>

            <button
              type="button"
              onClick={handleSignOut}
              title="Sign out"
              className="p-1.5 rounded-lg transition-colors cursor-pointer shrink-0"
              style={{ color: 'var(--ink-muted)' }}
              aria-label="Sign out"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div
      className="h-screen w-screen flex overflow-hidden"
      style={{ backgroundColor: 'var(--bg-canvas)', color: 'var(--ink-primary)' }}
    >
      {/* Desktop Left Navigation Rail */}
      <aside
        className="hidden md:flex w-[248px] flex-col shrink-0"
        style={{
          backgroundColor: 'var(--bg-sidebar)',
          borderRight: '1px solid var(--border-subtle)',
        }}
      >
        {renderNavContent()}
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-50 md:hidden flex"
          style={{ backgroundColor: 'rgba(9, 13, 22, 0.55)' }}
          onClick={() => setMobileMenuOpen(false)}
        >
          <aside
            className="w-[264px] h-full"
            style={{
              backgroundColor: 'var(--bg-sidebar)',
              borderRight: '1px solid var(--border-subtle)',
            }}
            onClick={(e) => e.stopPropagation()}
          >
            {renderNavContent()}
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0 h-full">
        {/* Compact Mobile Top Bar */}
        <header
          className="md:hidden h-14 px-4 flex items-center justify-between shrink-0"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderBottom: '1px solid var(--border-subtle)',
          }}
        >
          <button
            type="button"
            onClick={() => setMobileMenuOpen(true)}
            className="p-2 -ml-2 rounded-lg"
            style={{ color: 'var(--ink-primary)' }}
            aria-label="Open menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          <BrandMark size="sm" />
          <button
            type="button"
            onClick={toggleTheme}
            className="p-2 -mr-2 rounded-lg"
            style={{ color: 'var(--ink-secondary)' }}
            aria-label="Toggle dark mode"
          >
            {resolvedTheme === 'dark' ? (
              <Sun className="w-4 h-4" style={{ color: 'var(--warning)' }} />
            ) : (
              <Moon className="w-4 h-4" />
            )}
          </button>
        </header>

        <main className="flex-1 flex min-h-0 overflow-hidden">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
