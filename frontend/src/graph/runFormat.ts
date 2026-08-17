export function formatRelativeTime(ms: number, nowMs: number = Date.now()): string {
  const delta = Math.max(0, nowMs - ms);
  if (delta < 45_000) return "just now";
  if (delta < 3_600_000) return `${Math.round(delta / 60_000)}m ago`;
  if (delta < 86_400_000) return `${Math.round(delta / 3_600_000)}h ago`;
  if (delta < 2 * 86_400_000) return "yesterday";
  return new Date(ms).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function formatDuration(seconds: number | null): string | null {
  if (seconds == null || !Number.isFinite(seconds)) return null;
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m${String(s % 60).padStart(2, "0")}s`;
  return `${Math.floor(s / 3600)}h${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
}

export function runDisplayTitle(row: { trainer_title?: string; run_id: string }): string {
  const title = (row.trainer_title ?? "").trim();
  return title ? title : `${row.run_id.slice(0, 8)}…`;
}

/**
 * Runs that share a sweep (or otherwise share a trainer_title) all resolve to
 * the same `runDisplayTitle`, which collapses their accessible names and
 * legend labels into indistinguishable duplicates. This computes, per call,
 * the disambiguated DISPLAY title for every row: rows whose base title
 * appears more than once among the given rows get `${title} · ${shortId}`
 * appended; rows with a unique title are left as-is.
 */
export function disambiguateTitles(rows: { run_id: string; trainer_title?: string }[]): Map<string, string> {
  const baseTitles = new Map<string, string>();
  const counts = new Map<string, number>();
  for (const row of rows) {
    const base = runDisplayTitle(row);
    baseTitles.set(row.run_id, base);
    counts.set(base, (counts.get(base) ?? 0) + 1);
  }
  const result = new Map<string, string>();
  for (const row of rows) {
    const base = baseTitles.get(row.run_id)!;
    const isDuplicate = (counts.get(base) ?? 0) > 1;
    result.set(row.run_id, isDuplicate ? `${base} · ${row.run_id.slice(0, 8)}` : base);
  }
  return result;
}
