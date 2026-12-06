import React, { useEffect, useState } from "react";
import { CreditCard, CheckCircle2 } from "lucide-react";
import { apiFetch } from "../lib/api";

interface BillingPlan {
  id: string;
  name: string;
  monthly_usd: number;
  included_units: number;
  overage_per_1k_usd: number;
  features: string[];
}

interface BillingOverview {
  org_id: string;
  current_plan: string;
  used_units: number;
  included_units: number;
  estimated_bill_usd: number;
  plans: BillingPlan[];
  portal_url: string;
}

const DEFAULT_OVERVIEW: BillingOverview = {
  org_id: "org_demo",
  current_plan: "pro",
  used_units: 0,
  included_units: 250000,
  estimated_bill_usd: 49,
  portal_url: "#sandbox-portal",
  plans: [
    {
      id: "free",
      name: "Free Sandbox",
      monthly_usd: 0,
      included_units: 10000,
      overage_per_1k_usd: 0,
      features: ["10k monthly predict units", "All preview & production models", "Community rate limits"]
    },
    {
      id: "pro",
      name: "Pro Studio",
      monthly_usd: 49,
      included_units: 250000,
      overage_per_1k_usd: 0.25,
      features: ["250k monthly units + metered overage", "Async Postgres jobs & webhooks", "Audit log export"]
    },
    {
      id: "enterprise",
      name: "Enterprise",
      monthly_usd: 499,
      included_units: 5000000,
      overage_per_1k_usd: 0.1,
      features: ["5M monthly units", "Self-hosted offline license & SAML SSO", "Dedicated SLA & audit compliance"]
    }
  ]
};

export const BillingScreen: React.FC = () => {
  const [data, setData] = useState<BillingOverview>(DEFAULT_OVERVIEW);
  const [msg, setMsg] = useState<string | null>(null);

  const loadBilling = async () => {
    try {
      const res = await apiFetch<BillingOverview>("/v1/billing/overview");
      setData(res);
    } catch {
      // Fallback gracefully until billing endpoint or authenticated org is ready
      try {
        const u = await apiFetch<{ org_id: string; plan: string; total_units: number }>("/v1/usage");
        setData((prev) => ({ ...prev, org_id: u.org_id, current_plan: u.plan, used_units: u.total_units }));
      } catch {
        /* keep default preview */
      }
    }
  };

  useEffect(() => {
    void loadBilling();
  }, []);

  const switchPlan = async (planId: string) => {
    setMsg(null);
    try {
      const res = await apiFetch<{ checkout_url: string; plan: string; mode: string }>("/v1/billing/checkout", {
        method: "POST",
        body: JSON.stringify({ plan: planId })
      });
      setMsg(`Checkout session ready (${res.mode}) for plan '${res.plan}'.`);
      await loadBilling();
    } catch (e) {
      setMsg(e instanceof Error ? e.message : String(e));
    }
  };

  const pct = Math.min(100, Math.round((data.used_units / Math.max(data.included_units, 1)) * 100));

  return (
    <section aria-label="Billing and Plan" className="space-y-6">
      <div className="nexi-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Billing &amp; Plan</h1>
          <p className="text-sm text-[var(--text-muted)]">
            Metered point &amp; compute billing with zero card data stored on sciml-nexus servers.
          </p>
        </div>
        <div className="text-right">
          <div className="text-xs text-[var(--text-muted)]">Current Plan</div>
          <div className="text-lg font-bold uppercase text-[var(--primary)]">{data.current_plan}</div>
        </div>
      </div>

      <div className="nexi-card p-5 space-y-2">
        <div className="flex justify-between text-xs font-semibold">
          <span>Monthly Quota Usage ({data.used_units.toLocaleString()} / {data.included_units.toLocaleString()} units)</span>
          <span>Estimated Period Total: ${data.estimated_bill_usd.toFixed(2)}</span>
        </div>
        <div className="w-full h-3 rounded-full bg-[var(--surface-subtle)] overflow-hidden">
          <div className="h-full bg-[var(--primary)] transition-all" style={{ width: `${pct}%` }} />
        </div>
      </div>

      {msg && (
        <div className="nexi-card p-4 text-sm font-medium text-[var(--success)]">{msg}</div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
        {data.plans.map((p) => {
          const active = p.id === data.current_plan;
          return (
            <div key={p.id} className="nexi-card p-6 flex flex-col justify-between gap-5">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-lg font-bold">{p.name}</h2>
                  {active && (
                    <span className="px-2.5 py-0.5 text-[11px] font-semibold nexi-pill bg-[var(--success)] text-[#2B2833]">
                      Active
                    </span>
                  )}
                </div>
                <div className="text-3xl font-extrabold">
                  ${p.monthly_usd}
                  <span className="text-xs font-normal text-[var(--text-muted)]"> / month</span>
                </div>
                <ul className="space-y-1.5 text-xs text-[var(--text-muted)]">
                  {p.features.map((f) => (
                    <li key={f} className="flex items-center gap-2">
                      <CheckCircle2 className="w-3.5 h-3.5 text-[var(--success)] shrink-0" />
                      <span>{f}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <button
                type="button"
                disabled={active}
                onClick={() => switchPlan(p.id)}
                className={`w-full py-2.5 text-sm font-semibold nexi-pill inline-flex items-center justify-center gap-2 ${
                  active
                    ? "bg-[var(--surface-subtle)] text-[var(--text-muted)]"
                    : "bg-[var(--primary)] text-[var(--primary-ink)]"
                }`}
              >
                <CreditCard className="w-4 h-4" />
                {active ? "Current Plan" : `Switch to ${p.name}`}
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
};
