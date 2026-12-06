import React, { useEffect, useState } from "react";
import { KeyRound, Plus, Trash2, Copy } from "lucide-react";
import { apiFetch } from "../lib/api";

interface UsageSummary {
  org_id: string;
  plan: string;
  total_units: number;
  total_compute_seconds: number;
  total_calls: number;
  by_model: { model_id: string; units: number; compute_seconds: number; calls: number }[];
}

interface ApiKeyItem {
  id: string;
  name: string;
  key_prefix: string;
  scopes: string[];
  revoked_at: string | null;
  last_used_at: string | null;
  created_at: string;
}

export const UsageKeysScreen: React.FC = () => {
  const [usage, setUsage] = useState<UsageSummary | null>(null);
  const [keys, setKeys] = useState<ApiKeyItem[]>([]);
  const [newName, setNewName] = useState("");
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = async () => {
    try {
      const [u, k] = await Promise.all([
        apiFetch<UsageSummary>("/v1/usage"),
        apiFetch<{ keys: ApiKeyItem[] }>("/v1/keys")
      ]);
      setUsage(u);
      setKeys(k.keys);
      setErr(null);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    void refresh();
  }, []);

  const createKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim()) return;
    try {
      const res = await apiFetch<{ secret_key: string }>("/v1/keys", {
        method: "POST",
        body: JSON.stringify({ name: newName.trim(), scopes: ["predict", "jobs", "usage"] })
      });
      setCreatedSecret(res.secret_key);
      setNewName("");
      await refresh();
    } catch (ex) {
      setErr(ex instanceof Error ? ex.message : String(ex));
    }
  };

  const revokeKey = async (id: string) => {
    await apiFetch(`/v1/keys/${id}`, { method: "DELETE" });
    await refresh();
  };

  return (
    <section aria-label="Usage and API Keys" className="space-y-6">
      <h1 className="text-2xl font-bold">Usage &amp; API Keys</h1>
      {err && <div className="nexi-card p-4 text-sm text-[var(--error)]">{err}</div>}

      {usage && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Prediction Units</div>
            <div className="text-2xl font-bold mt-1">{usage.total_units.toLocaleString()}</div>
          </div>
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Total API Calls</div>
            <div className="text-2xl font-bold mt-1">{usage.total_calls.toLocaleString()}</div>
          </div>
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Compute Seconds</div>
            <div className="text-2xl font-bold mt-1">{usage.total_compute_seconds.toFixed(3)}s</div>
          </div>
        </div>
      )}

      <div className="nexi-card p-6 space-y-4">
        <div className="flex items-center gap-2 font-bold">
          <KeyRound className="w-4 h-4 text-[var(--primary)]" />
          <h2>Create Scoped API Key</h2>
        </div>
        <form onSubmit={createKey} className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            value={newName}
            onChange={(e) => setNewName(e.target.value)}
            placeholder="Key label (e.g., Simulation Pipeline)"
            aria-label="New API key name"
            className="nexi-input flex-1 px-4 py-2 text-sm"
          />
          <button
            type="submit"
            className="inline-flex items-center justify-center gap-2 px-5 py-2 text-sm font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)]"
          >
            <Plus className="w-4 h-4" />
            Generate Key
          </button>
        </form>

        {createdSecret && (
          <div className="p-4 rounded-[14px] bg-[var(--surface-subtle)] border border-[var(--success)] space-y-1">
            <div className="text-xs font-bold text-[var(--success)]">
              Copy this secret now — it will never be shown again:
            </div>
            <div className="flex items-center justify-between gap-2 font-mono text-xs break-all">
              <span>{createdSecret}</span>
              <button
                type="button"
                onClick={() => navigator.clipboard?.writeText(createdSecret)}
                className="p-1.5 nexi-pill bg-[var(--surface)]"
                aria-label="Copy secret key"
              >
                <Copy className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-[var(--text-muted)] border-b border-[var(--border)]">
                <th className="py-2">Name</th>
                <th className="py-2">Prefix</th>
                <th className="py-2">Scopes</th>
                <th className="py-2">Status</th>
                <th className="py-2 text-right">Action</th>
              </tr>
            </thead>
            <tbody>
              {keys.map((k) => (
                <tr key={k.id} className="border-b border-[var(--border)]">
                  <td className="py-2.5 font-semibold">{k.name}</td>
                  <td className="py-2.5 font-mono">{k.key_prefix}...</td>
                  <td className="py-2.5">{k.scopes.join(", ")}</td>
                  <td className="py-2.5">
                    <span
                      className="px-2 py-0.5 nexi-pill text-[11px] font-semibold text-[#2B2833]"
                      style={{ backgroundColor: k.revoked_at ? "var(--error)" : "var(--success)" }}
                    >
                      {k.revoked_at ? "revoked" : "active"}
                    </span>
                  </td>
                  <td className="py-2.5 text-right">
                    {!k.revoked_at && (
                      <button
                        type="button"
                        onClick={() => revokeKey(k.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 nexi-pill bg-[var(--surface-subtle)] hover:text-[var(--error)]"
                      >
                        <Trash2 className="w-3 h-3" />
                        Revoke
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
};
