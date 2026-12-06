import React, { useEffect, useState } from "react";
import { ArrowLeft, Code2, Play, ShieldAlert } from "lucide-react";
import {
  ApiClientError,
  apiFetch,
  type ModelDetail,
  type PredictResponse,
  type ResidualResponse
} from "../lib/api";
import { getDomainColor, getDomainLabel } from "../lib/domains";
import { NexiMascot } from "../components/NexiMascot";
import { PredictionChart } from "../components/PredictionChart";

interface ModelScreenProps {
  modelId: string;
  onBack: () => void;
}

export const ModelScreen: React.FC<ModelScreenProps> = ({ modelId, onBack }) => {
  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [coords, setCoords] = useState<Record<string, string>>({});
  const [sweepSteps, setSweepSteps] = useState<number>(24);
  const [allowExtrapolation, setAllowExtrapolation] = useState<boolean>(false);
  const [tab, setTab] = useState<"chart" | "validation" | "card">("chart");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [predRes, setPredRes] = useState<PredictResponse | null>(null);
  const [sweepPoints, setSweepPoints] = useState<number[][]>([]);
  const [residualRes, setResidualRes] = useState<ResidualResponse | null>(null);

  useEffect(() => {
    let active = true;
    setError(null);
    setPredRes(null);
    setResidualRes(null);
    apiFetch<ModelDetail>(`/v1/models/${modelId}`)
      .then((d) => {
        if (!active) return;
        setDetail(d);
        const init: Record<string, string> = {};
        d.input_schema.coordinates.forEach((c) => {
          const mid = 0.5 * (c.bounds[0] + c.bounds[1]);
          init[c.name] = mid.toFixed(3);
        });
        setCoords(init);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load model");
      });
    return () => {
      active = false;
    };
  }, [modelId]);

  const buildSweep = (d: ModelDetail): number[][] => {
    const keys = d.input_schema.coord_keys;
    const base = keys.map((k) => Number(coords[k] ?? 0));
    const [lo, hi] = d.spec.bounds[keys[0]] ?? [0, 1];
    const pts: number[][] = [];
    for (let i = 0; i < sweepSteps; i++) {
      const x0 = lo + ((hi - lo) * i) / Math.max(sweepSteps - 1, 1);
      const row = [...base];
      row[0] = Number.isFinite(Number(coords[keys[0]])) && sweepSteps === 1 ? base[0] : x0;
      pts.push(row);
    }
    if (allowExtrapolation && pts.length > 0) {
      // Append the exact user coordinate row at the end when manually testing out-of-bounds
      pts[0] = base;
    }
    return pts;
  };

  const runPredict = async () => {
    if (!detail) return;
    setLoading(true);
    setError(null);
    try {
      const pts = buildSweep(detail);
      setSweepPoints(pts);
      const resp = await apiFetch<PredictResponse>(`/v1/models/${detail.model_id}/predict`, {
        method: "POST",
        body: JSON.stringify({ points: pts, allow_extrapolation: allowExtrapolation })
      });
      setPredRes(resp);
      setTab("chart");
    } catch (err) {
      setError(err instanceof ApiClientError ? `[${err.code}] ${err.message}` : String(err));
    } finally {
      setLoading(false);
    }
  };

  const runResidual = async () => {
    if (!detail) return;
    setLoading(true);
    setError(null);
    try {
      const keys = detail.input_schema.coord_keys;
      const single = [keys.map((k) => Number(coords[k] ?? 0))];
      const resp = await apiFetch<ResidualResponse>(`/v1/models/${detail.model_id}/residual`, {
        method: "POST",
        body: JSON.stringify({ points: single, allow_extrapolation: allowExtrapolation })
      });
      setResidualRes(resp);
      setTab("validation");
    } catch (err) {
      setError(err instanceof ApiClientError ? `[${err.code}] ${err.message}` : String(err));
    } finally {
      setLoading(false);
    }
  };

  if (!detail && !error) {
    return (
      <div className="nexi-card p-10 flex justify-center">
        <NexiMascot mood="thinking" label={`Loading model ${modelId}...`} />
      </div>
    );
  }

  const primaryAxis = detail?.input_schema.coord_keys[0] ?? "x";
  const xVals = sweepPoints.map((p) => p[0]);
  const chartSeries =
    predRes && detail
      ? detail.input_schema.outputs.map((outName, colIdx) => ({
          label: outName,
          data: predRes.predictions.map((row) => row[colIdx] ?? 0),
          stroke: colIdx === 0 ? "#8B7CFF" : colIdx === 1 ? "#6BCB9B" : "#FFB39A"
        }))
      : [];

  return (
    <section aria-label={`Model ${modelId}`} className="space-y-6">
      <button
        type="button"
        onClick={onBack}
        className="inline-flex items-center gap-2 text-sm font-semibold text-[var(--primary)] hover:underline"
      >
        <ArrowLeft className="w-4 h-4" />
        Back to Catalog
      </button>

      {detail && (
        <>
          <div className="nexi-card p-6 flex flex-col md:flex-row md:items-center justify-between gap-4">
            <div className="space-y-2">
              <div className="flex flex-wrap items-center gap-2">
                <span
                  className="px-3 py-1 text-xs font-semibold nexi-pill text-[#2B2833]"
                  style={{ backgroundColor: getDomainColor(detail.spec.domain) }}
                >
                  {getDomainLabel(detail.spec.domain)}
                </span>
                <span
                  className="px-3 py-1 text-xs font-semibold nexi-pill text-[#2B2833]"
                  style={{
                    backgroundColor:
                      detail.release_status === "production" ? "var(--success)" : "var(--warning)"
                  }}
                >
                  {detail.release_status}
                </span>
                <span className="px-3 py-1 text-xs font-mono nexi-pill bg-[var(--surface-subtle)]">
                  Tier {detail.spec.tier} · {detail.spec.backbone}
                </span>
              </div>
              <h1 className="text-2xl font-bold break-all">
                #{detail.model_id} — {detail.spec.name}
              </h1>
              <p className="text-xs text-[var(--text-muted)]">
                Reference: {detail.spec.reference.kind} ({detail.spec.reference.method}) · Measured Rel-L2:{" "}
                <strong>{detail.validation.rel_l2 ?? "N/A"}</strong> (Target &le; {detail.spec.target_rel_l2})
              </p>
            </div>
            <NexiMascot
              mood={error ? "oops" : loading ? "thinking" : "happy"}
              size={64}
              label={error ? "Input check needed" : predRes ? `${predRes.latency_ms} ms (${predRes.runtime})` : "Ready"}
            />
          </div>

          {error && (
            <div
              role="alert"
              className="nexi-card p-4 border-l-4 flex items-center gap-3"
              style={{ borderLeftColor: "var(--error)" }}
            >
              <ShieldAlert className="w-5 h-5 shrink-0 text-[var(--error)]" />
              <span className="text-sm font-medium">{error}</span>
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Input Panel */}
            <div className="lg:col-span-4 nexi-card p-5 space-y-4">
              <h2 className="text-base font-bold">Inputs &amp; Domain Bounds</h2>
              <div className="space-y-3">
                {detail.input_schema.coordinates.map((c) => (
                  <label key={c.name} className="block space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="font-semibold">
                        {c.name} <span className="text-[var(--text-muted)]">({c.unit})</span>
                      </span>
                      <span className="font-mono text-[var(--text-muted)]">
                        [{c.bounds[0]}, {c.bounds[1]}]
                      </span>
                    </div>
                    <input
                      type="number"
                      step="any"
                      value={coords[c.name] ?? ""}
                      onChange={(e) => setCoords({ ...coords, [c.name]: e.target.value })}
                      className="nexi-input w-full px-3 py-2 text-sm font-mono"
                    />
                  </label>
                ))}

                <label className="block space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="font-semibold">Sweep Points ({primaryAxis})</span>
                    <span className="font-mono">{sweepSteps}</span>
                  </div>
                  <input
                    type="range"
                    min={4}
                    max={64}
                    value={sweepSteps}
                    onChange={(e) => setSweepSteps(Number(e.target.value))}
                    className="w-full accent-[var(--primary)]"
                  />
                </label>

                <label className="flex items-center gap-2 text-xs font-medium cursor-pointer pt-1">
                  <input
                    type="checkbox"
                    checked={allowExtrapolation}
                    onChange={(e) => setAllowExtrapolation(e.target.checked)}
                    className="rounded accent-[var(--primary)]"
                  />
                  <span>Allow extrapolation outside bounds (flags warning)</span>
                </label>
              </div>

              <div className="flex flex-wrap gap-2 pt-2">
                <button
                  type="button"
                  onClick={runPredict}
                  disabled={loading}
                  className="flex-1 inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold nexi-pill bg-[var(--primary)] text-[var(--primary-ink)] disabled:opacity-60"
                >
                  <Play className="w-4 h-4" />
                  {loading ? "Running..." : "Run Prediction"}
                </button>
                <button
                  type="button"
                  onClick={runResidual}
                  disabled={loading}
                  className="px-4 py-2.5 text-sm font-semibold nexi-pill bg-[var(--surface-subtle)] border border-[var(--border)]"
                >
                  Check Residual
                </button>
              </div>

              <div className="pt-3 border-t border-[var(--border)] space-y-2">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--text-muted)]">
                  <Code2 className="w-3.5 h-3.5" />
                  Python SDK Snippet
                </div>
                <pre className="p-3 rounded-[14px] bg-[var(--surface-subtle)] text-[11px] font-mono overflow-x-auto">
{`client = ScimlNexusClient("http://localhost:8000", api_key)
res = client.predict("${detail.model_id}", [${JSON.stringify(
                  detail.input_schema.coord_keys.map((k) => Number(coords[k] ?? 0))
                )}])`}
                </pre>
              </div>
            </div>

            {/* Output Tabs Panel */}
            <div className="lg:col-span-8 nexi-card p-5 space-y-4">
              <div className="flex flex-wrap gap-2 border-b border-[var(--border)] pb-3">
                {[
                  { id: "chart", label: "Prediction & Chart" },
                  { id: "validation", label: "Validation & Residual" },
                  { id: "card", label: "Model Card & Limits" }
                ].map((t) => (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => setTab(t.id as typeof tab)}
                    className={`px-4 py-1.5 text-xs font-semibold nexi-pill ${
                      tab === t.id
                        ? "bg-[var(--primary)] text-[var(--primary-ink)]"
                        : "bg-[var(--surface-subtle)] text-[var(--text)]"
                    }`}
                  >
                    {t.label}
                  </button>
                ))}
              </div>

              {tab === "chart" && (
                <div className="space-y-4">
                  {predRes ? (
                    <>
                      <div className="flex flex-wrap items-center gap-3 text-xs">
                        <span className="px-2.5 py-1 nexi-pill bg-[var(--surface-subtle)]">
                          Runtime: <strong>{predRes.runtime}</strong>
                        </span>
                        <span className="px-2.5 py-1 nexi-pill bg-[var(--surface-subtle)]">
                          Latency: <strong>{predRes.latency_ms} ms</strong>
                        </span>
                        <span
                          className="px-2.5 py-1 nexi-pill text-[#2B2833]"
                          style={{
                            backgroundColor: predRes.extrapolating ? "var(--warning)" : "var(--success)"
                          }}
                        >
                          {predRes.extrapolating ? "Extrapolating (Caution)" : "In-Domain Validated"}
                        </span>
                      </div>
                      <PredictionChart xValues={xVals} xLabel={primaryAxis} series={chartSeries} />
                      <div className="max-h-56 overflow-y-auto border border-[var(--border)] rounded-[14px]">
                        <table className="w-full text-xs font-mono">
                          <thead className="bg-[var(--surface-subtle)] sticky top-0">
                            <tr>
                              {detail.input_schema.coord_keys.map((k) => (
                                <th key={k} className="px-3 py-2 text-left">
                                  {k}
                                </th>
                              ))}
                              {predRes.outputs.map((o) => (
                                <th key={o} className="px-3 py-2 text-left text-[var(--primary)]">
                                  {o}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {sweepPoints.slice(0, 12).map((pt, i) => (
                              <tr key={i} className="border-t border-[var(--border)]">
                                {pt.map((v, j) => (
                                  <td key={j} className="px-3 py-1.5">
                                    {v.toFixed(4)}
                                  </td>
                                ))}
                                {(predRes.predictions[i] ?? []).map((v, j) => (
                                  <td key={j} className="px-3 py-1.5 font-semibold">
                                    {v.toFixed(5)}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  ) : (
                    <div className="py-12 text-center text-sm text-[var(--text-muted)]">
                      Click <strong>Run Prediction</strong> to plot outputs across the {primaryAxis} domain.
                    </div>
                  )}
                </div>
              )}

              {tab === "validation" && (
                <div className="space-y-4 text-sm">
                  <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                    <div className="p-3 rounded-[14px] bg-[var(--surface-subtle)]">
                      <div className="text-xs text-[var(--text-muted)]">Measured Rel-L2</div>
                      <div className="text-lg font-bold">{detail.validation.rel_l2 ?? "N/A"}</div>
                    </div>
                    <div className="p-3 rounded-[14px] bg-[var(--surface-subtle)]">
                      <div className="text-xs text-[var(--text-muted)]">Mean Residual Norm</div>
                      <div className="text-lg font-bold font-mono">
                        {detail.validation.residual_norm?.toExponential(2) ?? "N/A"}
                      </div>
                    </div>
                    <div className="p-3 rounded-[14px] bg-[var(--surface-subtle)]">
                      <div className="text-xs text-[var(--text-muted)]">Git Commit</div>
                      <div className="text-lg font-bold font-mono">{detail.validation.git_commit ?? "n/a"}</div>
                    </div>
                  </div>
                  {residualRes && (
                    <div className="p-4 rounded-[14px] bg-[var(--surface-subtle)] space-y-2">
                      <div className="font-semibold text-xs">
                        Live PDE Residual Evaluation ({residualRes.latency_ms} ms)
                      </div>
                      <pre className="text-xs font-mono overflow-x-auto">
                        {JSON.stringify(residualRes.residuals, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              )}

              {tab === "card" && (
                <pre className="whitespace-pre-wrap text-xs font-mono leading-relaxed bg-[var(--surface-subtle)] p-4 rounded-[14px] max-h-96 overflow-y-auto">
                  {detail.model_card}
                </pre>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
};
