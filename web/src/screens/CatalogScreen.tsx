import React, { useMemo, useState } from "react";
import { Search, Sparkles } from "lucide-react";
import type { ModelSummary } from "../lib/api";
import { DOMAIN_META, getDomainColor, getDomainLabel } from "../lib/domains";
import { NexiMascot } from "../components/NexiMascot";

interface CatalogScreenProps {
  models: ModelSummary[];
  loading: boolean;
  onSelectModel: (id: string) => void;
}

export const CatalogScreen: React.FC<CatalogScreenProps> = ({
  models,
  loading,
  onSelectModel
}) => {
  const [search, setSearch] = useState("");
  const [domain, setDomain] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<string>("all");

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return models.filter((m) => {
      if (domain !== "all" && m.domain !== domain) return false;
      if (statusFilter !== "all" && m.release_status !== statusFilter) return false;
      if (
        q &&
        !m.id.toLowerCase().includes(q) &&
        !m.name.toLowerCase().includes(q) &&
        !m.backbone.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [models, search, domain, statusFilter]);

  const prodCount = useMemo(
    () => models.filter((m) => m.release_status === "production").length,
    [models]
  );

  return (
    <section aria-label="Model Catalog" className="space-y-6">
      <div className="nexi-card p-6 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div className="space-y-2">
          <div className="inline-flex items-center gap-2 px-3 py-1 text-xs font-semibold nexi-pill bg-[var(--surface-subtle)]">
            <Sparkles className="w-3.5 h-3.5 text-[var(--primary)]" />
            <span>{models.length} SciML Models · {prodCount} Production Verified</span>
          </div>
          <h1 className="text-2xl font-bold tracking-tight">
            Physics &amp; Engineering Surrogate Studio
          </h1>
          <p className="text-sm text-[var(--text-muted)] max-w-2xl">
            Explore validated PINNs, Fourier Neural Operators, DeepONets, MeshGraphNets, UDEs, PIKANs, and Transolvers across 8 physical domains.
          </p>
        </div>
        <NexiMascot mood={loading ? "thinking" : "happy"} size={72} label="Ready when you are!" />
      </div>

      {/* Filters */}
      <div className="nexi-card p-4 space-y-4">
        <div className="flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 absolute left-3.5 top-1/2 -translate-y-1/2 text-[var(--text-muted)]" />
            <input
              type="search"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Search models by ID, name, or backbone..."
              aria-label="Search models"
              className="nexi-input w-full pl-10 pr-4 py-2 text-sm"
            />
          </div>
          <div className="flex items-center gap-2">
            {(["all", "production", "preview"] as const).map((st) => (
              <button
                key={st}
                type="button"
                onClick={() => setStatusFilter(st)}
                className={`px-3.5 py-1.5 text-xs font-semibold nexi-pill border transition ${
                  statusFilter === st
                    ? "bg-[var(--primary)] text-[var(--primary-ink)] border-transparent"
                    : "bg-[var(--surface-subtle)] border-[var(--border)] text-[var(--text)]"
                }`}
              >
                {st === "all" ? "All Statuses" : st === "production" ? "Production" : "Preview"}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            onClick={() => setDomain("all")}
            className={`px-3 py-1 text-xs font-semibold nexi-pill border ${
              domain === "all"
                ? "bg-[var(--primary)] text-[var(--primary-ink)] border-transparent"
                : "bg-[var(--surface-subtle)] border-[var(--border)]"
            }`}
          >
            All Domains
          </button>
          {Object.values(DOMAIN_META).map((d) => (
            <button
              key={d.key}
              type="button"
              onClick={() => setDomain(d.key)}
              style={
                domain === d.key
                  ? { backgroundColor: d.color, color: "#2B2833", borderColor: "transparent" }
                  : undefined
              }
              className={`px-3 py-1 text-xs font-semibold nexi-pill border transition ${
                domain === d.key ? "" : "bg-[var(--surface)] border-[var(--border)]"
              }`}
            >
              {d.label}
            </button>
          ))}
        </div>
      </div>

      {/* Empty State */}
      {!loading && filtered.length === 0 && (
        <div className="nexi-card p-10 text-center space-y-3">
          <div className="flex justify-center">
            <NexiMascot mood="sleepy" size={72} />
          </div>
          <h2 className="text-lg font-semibold">No models matched your filter</h2>
          <p className="text-sm text-[var(--text-muted)]">
            Try clearing your search query or switching back to All Domains.
          </p>
          <button
            type="button"
            onClick={() => {
              setSearch("");
              setDomain("all");
              setStatusFilter("all");
            }}
            className="px-4 py-2 text-xs font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)]"
          >
            Reset Filters
          </button>
        </div>
      )}

      {/* Model Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-5">
        {filtered.map((m) => (
          <button
            key={m.id}
            type="button"
            onClick={() => onSelectModel(m.id)}
            className="nexi-card p-5 text-left hover:translate-y-[-2px] transition flex flex-col justify-between gap-4 cursor-pointer"
          >
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span
                  className="px-2.5 py-0.5 text-[11px] font-semibold nexi-pill text-[#2B2833]"
                  style={{ backgroundColor: getDomainColor(m.domain) }}
                >
                  {getDomainLabel(m.domain)}
                </span>
                <span
                  className="px-2.5 py-0.5 text-[11px] font-semibold nexi-pill text-[#2B2833]"
                  style={{
                    backgroundColor:
                      m.release_status === "production" ? "var(--success)" : "var(--warning)"
                  }}
                >
                  {m.release_status}
                </span>
              </div>

              <div>
                <div className="text-xs font-mono text-[var(--text-muted)]">
                  #{m.id} · Tier {m.tier} · {m.backbone}
                </div>
                <h3 className="text-base font-bold mt-0.5 break-all">{m.name}</h3>
              </div>
            </div>

            <div className="pt-3 border-t border-[var(--border)] flex items-center justify-between text-xs text-[var(--text-muted)]">
              <span>
                Rel-L2:{" "}
                <strong className="text-[var(--text)]">
                  {m.rel_l2 != null ? m.rel_l2.toFixed(4) : "N/A"}
                </strong>
              </span>
              <span>Target &le; {m.target_rel_l2}</span>
            </div>
          </button>
        ))}
      </div>
    </section>
  );
};
