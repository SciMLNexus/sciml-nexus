import React, { useEffect, useRef } from "react";
import uPlot from "uplot";

interface SeriesSpec {
  label: string;
  data: number[];
  stroke: string;
}

interface PredictionChartProps {
  xValues: number[];
  xLabel: string;
  series: SeriesSpec[];
  height?: number;
}

export const PredictionChart: React.FC<PredictionChartProps> = ({
  xValues,
  xLabel,
  series,
  height = 260
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || xValues.length === 0 || series.length === 0) return;

    const width = Math.max(320, el.clientWidth || 560);
    const data: uPlot.AlignedData = [xValues, ...series.map((s) => s.data)];
    const opts: uPlot.Options = {
      width,
      height,
      scales: { x: { time: false } },
      axes: [
        { label: xLabel, stroke: "#7A7585" },
        { stroke: "#7A7585" }
      ],
      series: [
        { label: xLabel },
        ...series.map((s) => ({
          label: s.label,
          stroke: s.stroke,
          width: 2.5
        }))
      ]
    };

    const chart = new uPlot(opts, data, el);
    return () => chart.destroy();
  }, [xValues, xLabel, series, height]);

  return <div ref={containerRef} className="w-full overflow-x-auto" aria-label="Interactive SciML output plot" />;
};
