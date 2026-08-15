import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { buildRunCompareSeries } from "../graph/runCompareOverlay";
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

export function RunsPanel({
  onOpenRunGraph,
}: {
  onOpenRunGraph: (runId: string) => void;
}) {
  const [rows, setRows] = useState<RunRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [selectedRunIds, setSelectedRunIds] = useState<Set<string>>(new Set());
  const [compareSeries, setCompareSeries] = useState<ReturnType<typeof buildRunCompareSeries>>([]);
  const metricsCacheRef = useRef(new Map<string, Record<string, number[]>>());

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
      .catch((e: Error) => setError(e.message));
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
      setCompareSeries([]);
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
        setCompareSeries(
          buildRunCompareSeries(
            results.map((r) => ({ runId: r.runId, label: r.runId, data: r.data })),
          ),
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
  }, [selectedRunIds, rows]);

  return (
    <aside className="cr-nodes-panel" aria-label="Runs">
      <header className="cr-nodes-panel__header">
        <span>Runs</span>
        <button type="button" onClick={load}>Refresh</button>
      </header>
      {error ? <p className="cr-runs-panel__error">{error}</p> : null}
      {groups.map((group) => {
        const isExpanded = expanded[group.key] ?? !group.collapsedByDefault;
        return (
          <section key={group.key || "__ungrouped"} className="cr-runs-panel__group">
            {group.key ? (
              <button
                type="button"
                data-testid={`run-group-toggle-${group.key}`}
                onClick={() => setExpanded((s) => ({ ...s, [group.key]: !isExpanded }))}
              >
                {isExpanded ? "▾" : "▸"} {group.label} ({group.rows.length})
              </button>
            ) : null}
            {isExpanded
              ? group.rows.map((row) => (
                  <div key={row.run_id} className="cr-runs-panel__row" data-status={row.status}>
                    <input
                      type="checkbox"
                      checked={selectedRunIds.has(row.run_id)}
                      onChange={() => onToggleSelect(row.run_id)}
                      aria-label={`Compare ${row.run_id}`}
                    />
                    <span className="cr-runs-panel__status-dot" data-status={row.status} />
                    <button type="button" onClick={() => onOpenRunGraph(row.run_id)}>
                      {row.run_id}
                    </button>
                    <span>{row.status}</span>
                    <span>{row.final_loss != null ? row.final_loss.toPrecision(3) : "—"}</span>
                    {TERMINAL_DELETABLE.has(row.status) ? (
                      <button type="button" aria-label={`Delete ${row.run_id}`}
                        onClick={() => {
                          void deleteRun(row.run_id)
                            .then(load)
                            .catch((e: Error) => setError(e.message));
                        }}>
                        ✕
                      </button>
                    ) : null}
                  </div>
                ))
              : null}
          </section>
        );
      })}
      {selectedRunIds.size > 0 ? (
        <section className="cr-runs-panel__compare">
          <SweepVizLinePlot
            chartId="runs-compare"
            series={compareSeries}
            xKey="step"
            xIsNumeric
            legendSummary={`${compareSeries.length} series`}
            yAxisLabel="loss"
            logScaleX={false}
            logScaleY
            showMarkers={false}
            showLegendList
          />
        </section>
      ) : null}
    </aside>
  );
}
