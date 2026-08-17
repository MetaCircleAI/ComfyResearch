import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { buildRunCompareSeries, buildRunLegend, type RunSeriesInput } from "../graph/runCompareOverlay";
import { disambiguateTitles, formatDuration, formatRelativeTime, runDisplayTitle } from "../graph/runFormat";
import { deleteRun, fetchRunMetrics, fetchRuns, type RunRow } from "../graph/runsApi";
import { SweepVizLinePlot } from "./nodes/SweepVizLinePlot";

const ACTIVE_STATUSES = new Set(["queued", "running"]);
const POLL_MS = 3000;
const TERMINAL_DELETABLE = new Set(["completed", "failed", "aborted", "paused", "crashed"]);

type RunGroup = { key: string; label: string; rows: RunRow[]; collapsedByDefault: boolean };

function groupRuns(rows: RunRow[]): RunGroup[] {
  const ungrouped: RunRow[] = [];
  const byGroup = new Map<string, RunRow[]>();
  for (const row of rows) {
    if (row.group_id) {
      const list = byGroup.get(row.group_id) ?? [];
      list.push(row);
      byGroup.set(row.group_id, list);
    } else {
      ungrouped.push(row);
    }
  }
  const groups: RunGroup[] = [];
  if (ungrouped.length) {
    groups.push({ key: "", label: "Runs", rows: ungrouped, collapsedByDefault: false });
  }
  for (const [key, groupRows] of byGroup) {
    const collapsed = groupRows.every((r) => r.origin === "sweep" || r.origin === "agent");
    groups.push({ key, label: key, rows: groupRows, collapsedByDefault: collapsed });
  }
  return groups;
}

function groupSummary(rows: RunRow[]): string {
  const finite = rows.map((r) => r.final_loss).filter((v): v is number => v != null && Number.isFinite(v));
  const count = `${rows.length} run${rows.length === 1 ? "" : "s"}`;
  if (!finite.length) return count;
  return `${count} · best ${Math.min(...finite).toPrecision(3)}`;
}

export function RunsPanel({
  onOpenRunGraph,
}: {
  onOpenRunGraph: (runId: string) => void;
}) {
  const [rows, setRows] = useState<RunRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [selectedRunIds, setSelectedRunIds] = useState<Set<string>>(new Set());
  const [compareInputs, setCompareInputs] = useState<RunSeriesInput[]>([]);
  const metricsCacheRef = useRef(new Map<string, Record<string, number[]>>());

  const compareSeries = useMemo(() => buildRunCompareSeries(compareInputs), [compareInputs]);
  const legend = useMemo(() => buildRunLegend(compareInputs), [compareInputs]);
  // All runs of a sweep share one instanceTitle; disambiguate duplicates at
  // the display layer so aria-labels/legend don't collapse into identical
  // entries. Computed once per loaded-rows change, reused by row rendering
  // and by the compare-series label below.
  const displayTitles = useMemo(() => disambiguateTitles(rows), [rows]);

  const onToggleSelect = useCallback((runId: string) => {
    setSelectedRunIds((prev) => {
      const next = new Set(prev);
      if (next.has(runId)) {
        next.delete(runId);
      } else {
        next.add(runId);
      }
      return next;
    });
  }, []);

  const load = useCallback(() => {
    fetchRuns({ limit: "200" })
      .then((body) => { setRows(body.runs); setError(null); })
      .catch((e: Error) => setError(e.message))
      .finally(() => setLoaded(true));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const anyActive = useMemo(() => rows.some((r) => ACTIVE_STATUSES.has(r.status)), [rows]);
  useEffect(() => {
    if (!anyActive) return;
    const id = window.setInterval(load, POLL_MS);
    return () => window.clearInterval(id);
  }, [anyActive, load]);

  const groups = useMemo(() => groupRuns(rows), [rows]);

  useEffect(() => {
    if (selectedRunIds.size === 0) {
      setCompareInputs([]);
      return;
    }
    let cancelled = false;
    const ids = Array.from(selectedRunIds);
    void Promise.all(
      ids.map(async (runId) => {
        // Live runs (queued/running) must not serve stale cached metrics: their
        // loss history keeps growing while the row list polls, so always refetch.
        // Terminal runs' metrics are immutable once finished, so caching is safe.
        const row = rows.find((r) => r.run_id === runId);
        const isLive = row != null && ACTIVE_STATUSES.has(row.status);
        if (!isLive) {
          const cached = metricsCacheRef.current.get(runId);
          if (cached) return { runId, data: cached };
        }
        const res = await fetchRunMetrics(runId);
        if (!isLive) {
          metricsCacheRef.current.set(runId, res.data);
        }
        return { runId, data: res.data };
      }),
    )
      .then((results) => {
        if (cancelled) return;
        setCompareInputs(
          results.map((r) => {
            const row = rows.find((row) => row.run_id === r.runId);
            const label = displayTitles.get(r.runId) ?? (row ? runDisplayTitle(row) : runDisplayTitle({ run_id: r.runId }));
            return { runId: r.runId, label, data: r.data };
          }),
        );
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
    // `rows` is included so a poll-driven reload re-runs this effect: live-run
    // metrics bypass the cache above, terminal-run metrics still hit it.
  }, [selectedRunIds, rows, displayTitles]);

  return (
    <aside className="cr-nodes-panel" aria-label="Runs">
      <header className="cr-nodes-panel__header cr-runs-panel__header">
        <h2 className="cr-nodes-panel__title">Runs</h2>
        <button
          type="button"
          className="cr-runs-panel__refresh"
          aria-label="Refresh"
          onClick={load}
        >
          ↻
        </button>
      </header>
      {error ? <p className="cr-runs-panel__error">{error}</p> : null}
      <div className="cr-nodes-panel__scroll">
        {loaded && !error && rows.length === 0 ? (
          <p className="cr-runs-panel__empty">Run a training to see it here.</p>
        ) : null}
        {groups.map((group) => {
          const isExpanded = expanded[group.key] ?? !group.collapsedByDefault;
          return (
            <section key={group.key || "__ungrouped"} className="cr-runs-panel__group">
              {group.key ? (
                <button
                  type="button"
                  className="cr-runs-panel__group-toggle"
                  data-testid={`run-group-toggle-${group.key}`}
                  aria-expanded={isExpanded}
                  onClick={() => setExpanded((s) => ({ ...s, [group.key]: !isExpanded }))}
                >
                  <span className="cr-runs-panel__chevron" data-expanded={isExpanded}>▸</span>
                  <span className="cr-runs-panel__group-label">{group.label}</span>
                  <span className="cr-runs-panel__group-summary">{groupSummary(group.rows)}</span>
                </button>
              ) : null}
              {isExpanded
                ? group.rows.map((row) => {
                    const title = displayTitles.get(row.run_id) ?? runDisplayTitle(row);
                    const selected = selectedRunIds.has(row.run_id);
                    const duration = formatDuration(row.duration_seconds);
                    return (
                      <div
                        key={row.run_id}
                        className="cr-runs-panel__row"
                        data-status={row.status}
                        data-selected={selected || undefined}
                        title={row.run_id}
                      >
                        <label className="cr-runs-panel__row-select">
                          <input
                            type="checkbox"
                            className="cr-visually-hidden"
                            checked={selected}
                            onChange={() => onToggleSelect(row.run_id)}
                            aria-label={`Compare ${title}`}
                          />
                          <span className="cr-runs-panel__status-dot" data-status={row.status} />
                          <span className="cr-runs-panel__row-text">
                            <span className="cr-runs-panel__row-main">
                              <span className="cr-runs-panel__title">{title}</span>
                              <span className="cr-runs-panel__loss">
                                {row.final_loss != null ? row.final_loss.toPrecision(3) : "—"}
                              </span>
                            </span>
                            <span className="cr-runs-panel__row-sub">
                              {formatRelativeTime(row.created_at)}
                              {duration ? ` · ${duration}` : ""}
                            </span>
                          </span>
                        </label>
                        <span className="cr-runs-panel__actions">
                          <button
                            type="button"
                            className="cr-runs-panel__icon-btn"
                            aria-label={`Open graph for ${title}`}
                            onClick={() => onOpenRunGraph(row.run_id)}
                          >
                            ↗
                          </button>
                          {TERMINAL_DELETABLE.has(row.status) ? (
                            <button
                              type="button"
                              className="cr-runs-panel__icon-btn"
                              aria-label={`Delete ${title}`}
                              onClick={() => {
                                void deleteRun(row.run_id)
                                  .then(load)
                                  .catch((e: Error) => setError(e.message));
                              }}
                            >
                              ✕
                            </button>
                          ) : null}
                        </span>
                      </div>
                    );
                  })
                : null}
            </section>
          );
        })}
        {selectedRunIds.size > 0 ? (
          <section className="cr-runs-panel__compare">
            <header className="cr-runs-panel__compare-header">
              <span>Compare ({selectedRunIds.size})</span>
              <button
                type="button"
                className="cr-runs-panel__icon-btn"
                onClick={() => setSelectedRunIds(new Set())}
              >
                Clear
              </button>
            </header>
            <SweepVizLinePlot
              chartId="runs-compare"
              series={compareSeries}
              xKey="step"
              xIsNumeric
              legendSummary=""
              yAxisLabel="loss"
              logScaleX={false}
              logScaleY
              showMarkers={false}
              showLegendList={false}
            />
            <ul className="cr-runs-panel__legend">
              {legend.map((entry) => (
                <li key={entry.runId} className="cr-runs-panel__legend-entry">
                  <svg width="18" height="8" aria-hidden="true">
                    <line x1="0" y1="4" x2="18" y2="4" stroke={entry.color} strokeWidth="2" />
                  </svg>
                  {entry.hasTest ? (
                    <svg width="18" height="8" aria-hidden="true">
                      <line x1="0" y1="4" x2="18" y2="4" stroke={entry.color} strokeWidth="2" strokeDasharray="3 2" />
                    </svg>
                  ) : null}
                  <span>{entry.title}</span>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
      </div>
    </aside>
  );
}
