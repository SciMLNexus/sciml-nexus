import React, { useState } from "react";
import { GitCompare } from "lucide-react";
import { apiFetch, type ModelSummary, type PredictResponse } from "../lib/api";
import { PredictionChart } from "../components/PredictionChart";
import { NexiMascot } from "../components/NexiMascot";

interface CompareScreenProps {
  models: ModelSummary[];
}

export const CompareScreen: React.FC<CompareScreenProps> = ({ models }) => {
  const pointwise = models.filter((m) => m.inputs.length === 2 || m.backbone.startsWith("pinn") || m.backbone === "pikan");
  const list = pointwise.length >= 2 ? pointwise : models;
  const [modelA, setModelA] = useState(list[0]?.id ?? "001");
  const [modelB, setModelB] = useState(list[1]?.id ?? "002");
  const [resA, setResA] = useState<PredictResponse | null>(null);
  const [resB, setResB] = useState<PredictResponse | null>(null);
  const [xAxis, setXAxis] = useState<number[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const runCompare = async () => {
    setLoading(true);
    setErr(null);
    try {
      const [detailA, detailB] = await Promise.all([
        apiFetch<{ input_schema: { coord_keys: string[]; coordinates: { name: string; bounds: [number, number] }[] } }>(`/v1/models/${modelA}`),
        apiFetch<{ input_schema: { coord_keys: string[]; coordinates: { name: string; bounds: [number, number] }[] } }>(`/v1/models/${modelB}`)
      ]);
      const mkPoints = (coords: { bounds: [number, number] }[]) => {
        const [lo, hi] = coords[0].bounds;
        return Array.from({ length: 20 }, (_, i) => {
          const v0 = lo + ((hi - lo) * i) / 19;
          return [v0, ...coords.slice(1).map((c) => 0.5 * (c.bounds[0] + c.bounds[1]))];
        });
      };
      const ptsA = mkPoints(detailA.input_schema.coordinates);
      const ptsB = mkPoints(detailB.input_schema.coordinates);
      const [pA, pB] = await Promise.all([
        apiFetch<PredictResponse>(`/v1/models/${modelA}/predict`, {
          method: "POST",
          body: JSON.stringify({ points: ptsA })
        }),
        apiFetch<PredictResponse>(`/v1/models/${modelB}/predict`, {
          method: "POST",
          body: JSON.stringify({ points: ptsB })
        })
      ]);
      setXAxis(ptsA.map((p) => p[0]));
      setResA(pA);
      setResB(pB);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <section aria-label="Compare Models" className="space-y-6">
      <div className="nexi-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Compare Models Side-by-Side</h1>
          <p className="text-sm text-[var(--text-muted)]">
            Benchmark latency, runtime engine, validation accuracy, and response curves side by side.
          </p>
        </div>
        <NexiMascot mood={loading ? "thinking" : err ? "oops" : "happy"} size={56} />
      </div>

      <div className="nexi-card p-5 grid grid-cols-1 md:grid-cols-3 gap-4 items-end">
        <label className="space-y-1 text-xs font-semibold">
          <span>Model A</span>
          <select
            value={modelA}
            onChange={(e) => setModelA(e.target.value)}
            className="nexi-input w-full px-3 py-2 text-sm"
          >
            {list.slice(0, 60).map((m) => (
              <option key={m.id} value={m.id}>
                #{m.id} {m.name} ({m.backbone})
              </option>
            ))}
          </select>
        </label>
        <label className="space-y-1 text-xs font-semibold">
          <span>Model B</span>
          <select
            value={modelB}
            onChange={(e) => setModelB(e.target.value)}
            className="nexi-input w-full px-3 py-2 text-sm"
          >
            {list.slice(0, 60).map((m) => (
              <option key={m.id} value={m.id}>
                #{m.id} {m.name} ({m.backbone})
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          onClick={runCompare}
          disabled={loading}
          className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)]"
        >
          <GitCompare className="w-4 h-4" />
          {loading ? "Comparing..." : "Run Comparison"}
        </button>
      </div>

      {err && <div className="nexi-card p-4 text-sm text-[var(--error)]">{err}</div>}

      {resA && resB && (
        <div className="nexi-card p-6 space-y-5">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
            {[resA, resB].map((r, idx) => (
              <div key={idx} className="p-4 rounded-[14px] bg-[var(--surface-subtle)] space-y-1">
                <div className="font-bold">Model #{r.model_id} ({r.release_status})</div>
                <div className="text-xs text-[var(--text-muted)]">
                  Runtime: <strong>{r.runtime}</strong> · Latency: <strong>{r.latency_ms} ms</strong> · Rel-L2:{" "}
                  <strong>{r.validity.measured_rel_l2 ?? "N/A"}</strong>
                </div>
              </div>
            ))}
          </div>
          <PredictionChart
            xValues={xAxis}
            xLabel="Primary Axis Sweep"
            series={[
              {
                label: `#${resA.model_id} (${resA.outputs[0] ?? "out"})`,
                data: resA.predictions.map((p) => p[0] ?? 0),
                stroke: "#8B7CFF"
              },
              {
                label: `#${resB.model_id} (${resB.outputs[0] ?? "out"})`,
                data: resB.predictions.map((p) => p[0] ?? 0),
                stroke: "#6BCB9B"
              }
            ]}
          />
        </div>
      )}
    </section>
  );
};
