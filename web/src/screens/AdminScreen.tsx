import React, { useEffect, useState } from "react";
import { Shield, Download, Power, Trash } from "lucide-react";
import { apiFetch, type ModelSummary } from "../lib/api";

interface BusinessMetrics {
  total_units: number;
  avg_est_cost_per_1k_predictions_usd: number;
  job_failure_rate: number;
  by_plan: { plan: string; calls: number; units: number; est_cost_per_1k_units_usd: number }[];
}

interface AuditEntry {
  id: string;
  actor_id: string;
  action: string;
  resource: string;
  created_at: string;
}

export const AdminScreen: React.FC = () => {
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [biz, setBiz] = useState<BusinessMetrics | null>(null);
  const [audits, setAudits] = useState<AuditEntry[]>([]);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const load = async () => {
    try {
      const [m, b, a] = await Promise.all([
        apiFetch<{ models: ModelSummary[] }>("/v1/models?include_hidden=true"),
        apiFetch<BusinessMetrics>("/v1/admin/business-metrics"),
        apiFetch<{ audit_logs: AuditEntry[] }>("/v1/audit?limit=15")
      ]);
      setModels(m.models);
      setBiz(b);
      setAudits(a.audit_logs);
    } catch (e) {
      setStatusMsg(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    void load();
  }, []);

  const toggleKill = async (m: ModelSummary) => {
    const nextKilled = !m.killed;
    await apiFetch(`/v1/admin/models/${m.id}/status`, {
      method: "POST",
      body: JSON.stringify({ killed: nextKilled, reason: nextKilled ? "Admin UI quarantine" : "Restored via Admin UI" })
    });
    setStatusMsg(`Model #${m.id} ${nextKilled ? "quarantined (503)" : "restored"}`);
    await load();
  };

  const purgeOperationalData = async () => {
    const res = await apiFetch<{ deleted_jobs: number }>("/v1/data/delete", { method: "POST" });
    setStatusMsg(`Deleted ${res.deleted_jobs} operational job rows per data policy.`);
    await load();
  };

  return (
    <section aria-label="Admin Controls" className="space-y-6">
      <div className="nexi-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <Shield className="w-6 h-6 text-[var(--primary)]" />
          <div>
            <h1 className="text-2xl font-bold">Admin Operations &amp; Safety</h1>
            <p className="text-xs text-[var(--text-muted)]">
              Zero-redeploy model kill switch, cost telemetry, and compliance audit export.
            </p>
          </div>
        </div>
        <div className="flex gap-2">
          <a
            href="/v1/audit?format=csv"
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--surface-subtle)] border border-[var(--border)]"
          >
            <Download className="w-3.5 h-3.5" />
            Export Audit CSV
          </a>
          <button
            type="button"
            onClick={purgeOperationalData}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--error)] text-[#2B2833]"
          >
            <Trash className="w-3.5 h-3.5" />
            Delete Org Job Data
          </button>
        </div>
      </div>

      {statusMsg && <div className="nexi-card p-3 text-xs font-semibold">{statusMsg}</div>}

      {biz && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Total Metered Units</div>
            <div className="text-2xl font-bold">{biz.total_units.toLocaleString()}</div>
          </div>
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Est. Compute Cost / 1k Predicts</div>
            <div className="text-2xl font-bold">${biz.avg_est_cost_per_1k_predictions_usd.toFixed(5)}</div>
          </div>
          <div className="nexi-card p-5">
            <div className="text-xs text-[var(--text-muted)]">Job Failure Rate</div>
            <div className="text-2xl font-bold">{(biz.job_failure_rate * 100).toFixed(1)}%</div>
          </div>
        </div>
      )}

      <div className="nexi-card p-5 space-y-3">
        <h2 className="font-bold text-sm">Model Kill Switch (First 15 Models)</h2>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-[var(--text-muted)] border-b border-[var(--border)]">
                <th className="py-2">Model</th>
                <th className="py-2">Status</th>
                <th className="py-2">Quarantined</th>
                <th className="py-2 text-right">Toggle</th>
              </tr>
            </thead>
            <tbody>
              {models.slice(0, 15).map((m) => (
                <tr key={m.id} className="border-b border-[var(--border)]">
                  <td className="py-2 font-mono">
                    #{m.id} {m.name}
                  </td>
                  <td className="py-2">{m.release_status}</td>
                  <td className="py-2">{m.killed ? "YES (503)" : "No"}</td>
                  <td className="py-2 text-right">
                    <button
                      type="button"
                      onClick={() => toggleKill(m)}
                      className="inline-flex items-center gap-1 px-3 py-1 nexi-pill text-[#2B2833] font-semibold"
                      style={{ backgroundColor: m.killed ? "var(--success)" : "var(--error)" }}
                    >
                      <Power className="w-3 h-3" />
                      {m.killed ? "Restore" : "Quarantine"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="nexi-card p-5 space-y-3">
        <h2 className="font-bold text-sm">Recent Audit Trail</h2>
        <div className="space-y-1.5 text-xs font-mono">
          {audits.map((a) => (
            <div key={a.id} className="flex flex-wrap justify-between gap-2 py-1 border-b border-[var(--border)]">
              <span>{a.action}</span>
              <span className="text-[var(--text-muted)]">{a.resource}</span>
              <span className="text-[var(--text-muted)]">{a.created_at}</span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
};
