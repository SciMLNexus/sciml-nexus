import React, { useState } from "react";
import { X, Sun, Moon, LogIn } from "lucide-react";
import { apiFetch, getStoredApiKey, setStoredApiKey } from "../lib/api";
import { DOMAIN_META } from "../lib/domains";
import { NexiMascot } from "../components/NexiMascot";

interface SettingsModalProps {
  open: boolean;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  onClose: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  theme,
  onToggleTheme,
  onClose
}) => {
  const [apiKey, setApiKey] = useState(getStoredApiKey());
  const [status, setStatus] = useState<string | null>(null);

  if (!open) return null;

  const saveKey = () => {
    setStoredApiKey(apiKey.trim());
    setStatus("Saved API key for this browser session.");
  };

  const sandboxLogin = async () => {
    try {
      const res = await apiFetch<{ user: { email: string; role: string } }>("/v1/auth/oidc/login", {
        method: "POST",
        body: JSON.stringify({ email: "demo@sciml-nexus.local", org_id: "org_demo", role: "owner" })
      });
      setStatus(`Signed in via OIDC Sandbox as ${res.user.email} (${res.user.role}).`);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Settings and Design System Preview"
      className="fixed inset-0 z-50 bg-black/40 flex items-center justify-center p-4"
    >
      <div className="nexi-card w-full max-w-2xl p-6 space-y-6 max-h-[90vh] overflow-y-auto">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold">Settings &amp; Design System Preview</h2>
          <button type="button" onClick={onClose} aria-label="Close settings" className="p-2 nexi-pill bg-[var(--surface-subtle)]">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex items-center justify-between p-4 rounded-[14px] bg-[var(--surface-subtle)]">
          <div>
            <div className="text-sm font-bold">Appearance Theme</div>
            <div className="text-xs text-[var(--text-muted)]">Warm light paper or calm dark slate</div>
          </div>
          <button
            type="button"
            onClick={onToggleTheme}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)]"
          >
            {theme === "light" ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
            {theme === "light" ? "Switch to Dark" : "Switch to Light"}
          </button>
        </div>

        <div className="space-y-2">
          <label className="text-xs font-bold block">API Key / OIDC Session</label>
          <div className="flex gap-2">
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              className="nexi-input flex-1 px-3 py-2 text-xs font-mono"
              aria-label="API Key"
            />
            <button
              type="button"
              onClick={saveKey}
              className="px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)]"
            >
              Save
            </button>
            <button
              type="button"
              onClick={sandboxLogin}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--surface-subtle)] border border-[var(--border)]"
            >
              <LogIn className="w-3.5 h-3.5" />
              OIDC Login
            </button>
          </div>
          {status && <p className="text-xs text-[var(--success)]">{status}</p>}
        </div>

        {/* Design System Preview */}
        <div className="space-y-3 pt-2 border-t border-[var(--border)]">
          <h3 className="text-sm font-bold">Nexi Mascot Moods &amp; Domain Tokens</h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {(["happy", "thinking", "oops", "sleepy"] as const).map((m) => (
              <div key={m} className="p-3 rounded-[14px] bg-[var(--surface-subtle)] flex flex-col items-center gap-1">
                <NexiMascot mood={m} size={48} />
                <span className="text-xs capitalize text-[var(--text-muted)]">{m}</span>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap gap-2 pt-2">
            {Object.values(DOMAIN_META).map((d) => (
              <span
                key={d.key}
                className="px-3 py-1 text-xs font-semibold nexi-pill text-[#2B2833]"
                style={{ backgroundColor: d.color }}
              >
                {d.label}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
