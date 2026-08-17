import { expect, test } from "vitest";

import { buildRunCompareSeries, buildRunLegend, runSeriesColor } from "../runCompareOverlay";

test("one solid series per run, dashed test series, distinct colors", () => {
  const series = buildRunCompareSeries([
    { runId: "run-a", label: "run-a",
      data: { loss_history: [1, 0.5], test_loss_history: [2, 1], step_ticks: [0, 1] } },
    { runId: "run-b", label: "run-b",
      data: { loss_history: [3, 2, 1], test_loss_history: [], step_ticks: [0, 1, 2] } },
  ]);
  expect(series.map((s) => s.id)).toEqual(["run-a", "run-a:test", "run-b"]);
  expect(series[0].points.map((p) => p.y)).toEqual([1, 0.5]);
  expect(series[0].points.map((p) => p.x)).toEqual([0, 1]);
  expect(series[1].strokeDasharray).toBeTruthy();
  expect(series[1].color).toBe(series[0].color);
  expect(series[2].color).not.toBe(series[0].color);
});

test("falls back to index when step_ticks missing", () => {
  const [s] = buildRunCompareSeries([
    { runId: "run-c", label: "run-c", data: { loss_history: [5, 4], step_ticks: [] } },
  ]);
  expect(s.points.map((p) => p.x)).toEqual([0, 1]);
});

test("buildRunLegend: one entry per run, colors match series, hasTest flags", () => {
  const inputs = [
    { runId: "run-a", label: "Trainer A",
      data: { loss_history: [1], test_loss_history: [2], step_ticks: [0] } },
    { runId: "run-b", label: "Trainer B",
      data: { loss_history: [3], test_loss_history: [], step_ticks: [0] } },
  ];
  const legend = buildRunLegend(inputs);
  expect(legend).toEqual([
    { runId: "run-a", title: "Trainer A", color: runSeriesColor(0), hasTest: true },
    { runId: "run-b", title: "Trainer B", color: runSeriesColor(1), hasTest: false },
  ]);
  const series = buildRunCompareSeries(inputs);
  expect(series[0]!.color).toBe(legend[0]!.color);
  expect(series[2]!.color).toBe(legend[1]!.color);
});

test("wrong-type series payload degrades to empty series instead of throwing", () => {
  const badInputs = [
    {
      runId: "run-bad",
      label: "Bad Run",
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      data: { loss_history: null, test_loss_history: "oops", step_ticks: 42 } as any,
    },
  ];
  expect(() => buildRunCompareSeries(badInputs)).not.toThrow();
  expect(() => buildRunLegend(badInputs)).not.toThrow();

  const series = buildRunCompareSeries(badInputs);
  expect(series).toEqual([{ id: "run-bad", label: "Bad Run", color: runSeriesColor(0), points: [] }]);

  const legend = buildRunLegend(badInputs);
  expect(legend).toEqual([{ runId: "run-bad", title: "Bad Run", color: runSeriesColor(0), hasTest: false }]);
});
