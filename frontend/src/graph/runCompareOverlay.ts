import { SERIES_COLORS, type PlotPoint, type PlotSeries } from "./sweepVizPlot";

export type RunSeriesInput = { runId: string; label: string; data: Record<string, number[]> };

export function runSeriesColor(index: number): string {
  return SERIES_COLORS[index % SERIES_COLORS.length]!;
}

export type RunLegendEntry = { runId: string; title: string; color: string; hasTest: boolean };

export function buildRunLegend(inputs: RunSeriesInput[]): RunLegendEntry[] {
  return inputs.map((input, i) => {
    const test = input.data.test_loss_history;
    return {
      runId: input.runId,
      title: input.label,
      color: runSeriesColor(i),
      hasTest: Array.isArray(test) && test.length > 0,
    };
  });
}

function toPoints(ys: number[], xs: number[], rowId: string): PlotPoint[] {
  return ys
    .map((y, i) => ({ x: xs[i] ?? i, xDisplay: String(xs[i] ?? i), y, rowId }))
    .filter((p) => Number.isFinite(p.y));
}

export function buildRunCompareSeries(inputs: RunSeriesInput[]): PlotSeries[] {
  const series: PlotSeries[] = [];
  inputs.forEach((input, i) => {
    const color = runSeriesColor(i);
    const steps = Array.isArray(input.data.step_ticks) ? input.data.step_ticks : [];
    const loss = Array.isArray(input.data.loss_history) ? input.data.loss_history : [];
    series.push({
      id: input.runId,
      label: input.label,
      color,
      points: toPoints(loss, steps, input.runId),
    });
    const test = Array.isArray(input.data.test_loss_history) ? input.data.test_loss_history : [];
    if (test.length) {
      series.push({
        id: `${input.runId}:test`,
        label: `${input.label} (test)`,
        color,
        strokeDasharray: "4 3",
        points: toPoints(test, steps, input.runId),
      });
    }
  });
  return series;
}
