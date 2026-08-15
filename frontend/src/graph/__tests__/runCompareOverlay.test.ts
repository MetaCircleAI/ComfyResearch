import { expect, test } from "vitest";

import { buildRunCompareSeries } from "../runCompareOverlay";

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
