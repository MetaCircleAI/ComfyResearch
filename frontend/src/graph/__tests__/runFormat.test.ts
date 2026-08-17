import { expect, test } from "vitest";

import { disambiguateTitles, formatDuration, formatRelativeTime, runDisplayTitle } from "../runFormat";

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

test("disambiguateTitles suffixes rows sharing a title, leaves unique titles alone", () => {
  const rows = [
    { run_id: "run-aaaa00000001", trainer_title: "Compare Trainer" },
    { run_id: "run-bbbb00000001", trainer_title: "Compare Trainer" },
    { run_id: "run-cccc00000001", trainer_title: "Unique Trainer" },
  ];
  const titles = disambiguateTitles(rows);
  expect(titles.get("run-aaaa00000001")).toBe("Compare Trainer · run-aaaa");
  expect(titles.get("run-bbbb00000001")).toBe("Compare Trainer · run-bbbb");
  expect(titles.get("run-cccc00000001")).toBe("Unique Trainer");
});

test("disambiguateTitles: three-way collision all get suffixed, empty input returns empty map", () => {
  const rows = [
    { run_id: "run-1111111111", trainer_title: "Sweep Trainer" },
    { run_id: "run-2222222222", trainer_title: "Sweep Trainer" },
    { run_id: "run-3333333333", trainer_title: "Sweep Trainer" },
  ];
  const titles = disambiguateTitles(rows);
  expect(titles.get("run-1111111111")).toBe("Sweep Trainer · run-1111");
  expect(titles.get("run-2222222222")).toBe("Sweep Trainer · run-2222");
  expect(titles.get("run-3333333333")).toBe("Sweep Trainer · run-3333");
  expect(disambiguateTitles([]).size).toBe(0);
});
