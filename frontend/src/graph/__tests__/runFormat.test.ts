import { expect, test } from "vitest";

import { formatDuration, formatRelativeTime, runDisplayTitle } from "../runFormat";

const NOW = 1_700_000_000_000;

test("formatRelativeTime buckets", () => {
  expect(formatRelativeTime(NOW - 10_000, NOW)).toBe("just now");
  expect(formatRelativeTime(NOW - 3 * 60_000, NOW)).toBe("3m ago");
  expect(formatRelativeTime(NOW - 2 * 3_600_000, NOW)).toBe("2h ago");
  expect(formatRelativeTime(NOW - 30 * 3_600_000, NOW)).toBe("yesterday");
  // beyond 48h: a short date, not a relative phrase
  const old = formatRelativeTime(NOW - 10 * 86_400_000, NOW);
  expect(old).not.toMatch(/ago|now|yesterday/);
  expect(old.length).toBeGreaterThan(0);
});

test("formatDuration", () => {
  expect(formatDuration(null)).toBeNull();
  expect(formatDuration(12.4)).toBe("12s");
  expect(formatDuration(252)).toBe("4m12s");
  expect(formatDuration(3780)).toBe("1h03m");
});

test("runDisplayTitle falls back to short hash", () => {
  expect(runDisplayTitle({ trainer_title: "Grokking", run_id: "run-b00420904839" })).toBe("Grokking");
  expect(runDisplayTitle({ trainer_title: "", run_id: "run-b00420904839" })).toBe("run-b004…");
  expect(runDisplayTitle({ run_id: "run-b00420904839" })).toBe("run-b004…");
});
