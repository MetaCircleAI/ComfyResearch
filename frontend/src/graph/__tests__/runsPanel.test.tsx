// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { RunsPanel } from "../../components/RunsPanel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const RUNS = {
  runs: [
    { run_id: "run-aaa", group_id: null, origin: "human", status: "completed",
      created_at: 1, finished_at: 2, trainer_node_id: "t1", final_loss: 0.25,
      final_test_loss: null, steps_completed: 4, duration_seconds: 1.5, hyperparams: {} },
    { run_id: "run-bbb", group_id: "sweep-1", origin: "sweep", status: "failed",
      created_at: 3, finished_at: 4, trainer_node_id: "t1", final_loss: null,
      final_test_loss: null, steps_completed: 0, duration_seconds: null, hyperparams: {} },
  ],
  next_cursor: null,
};

let host: HTMLDivElement;

beforeEach(() => {
  host = document.createElement("div");
  document.body.appendChild(host);
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => RUNS,
  })) as unknown as typeof fetch);
});

afterEach(() => {
  vi.unstubAllGlobals();
  host.remove();
});

test("renders run rows grouped, sweep group collapsed by default", async () => {
  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });
  expect(host.textContent).toContain("run-aaa");
  expect(host.textContent).toContain("sweep-1");
  // collapsed group hides its member row until expanded
  expect(host.textContent).not.toContain("run-bbb");
  const toggle = host.querySelector<HTMLButtonElement>('[data-testid="run-group-toggle-sweep-1"]');
  expect(toggle).not.toBeNull();
  await act(async () => { toggle!.click(); });
  expect(host.textContent).toContain("run-bbb");
  await act(async () => { root.unmount(); });
});

test("surfaces an error and keeps the row when deleting a run fails", async () => {
  vi.stubGlobal("fetch", vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
    if (init?.method === "DELETE") {
      return {
        ok: false,
        status: 500,
        statusText: "Internal Server Error",
        text: async () => "boom",
        json: async () => ({}),
      };
    }
    return { ok: true, json: async () => RUNS };
  }) as unknown as typeof fetch);

  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  const deleteBtn = host.querySelector<HTMLButtonElement>('[aria-label="Delete run-aaa"]');
  expect(deleteBtn).not.toBeNull();
  await act(async () => {
    deleteBtn!.click();
    await Promise.resolve();
    await Promise.resolve();
  });

  const errorEl = host.querySelector(".cr-runs-panel__error");
  expect(errorEl).not.toBeNull();
  expect(errorEl!.textContent).toContain("boom");
  // the row must still be present since the delete failed
  expect(host.textContent).toContain("run-aaa");

  await act(async () => { root.unmount(); });
});

test("refresh re-fetches metrics for a live selected run but reuses the cache for a terminal one", async () => {
  const runsBody = {
    runs: [
      { run_id: "run-live", group_id: null, origin: "human", status: "running",
        created_at: 1, finished_at: null, trainer_node_id: "t1", final_loss: null,
        final_test_loss: null, steps_completed: 2, duration_seconds: null, hyperparams: {} },
      { run_id: "run-done", group_id: null, origin: "human", status: "completed",
        created_at: 1, finished_at: 2, trainer_node_id: "t1", final_loss: 0.1,
        final_test_loss: null, steps_completed: 4, duration_seconds: 1, hyperparams: {} },
    ],
    next_cursor: null,
  };
  const metricsCalls: Record<string, number> = {};
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const m = /\/api\/runs\/([^/]+)\/metrics/.exec(url);
    if (m) {
      const runId = m[1]!;
      metricsCalls[runId] = (metricsCalls[runId] ?? 0) + 1;
      return { ok: true, json: async () => ({ source: "test", data: { loss_history: [1, 2], step_ticks: [0, 1] } }) };
    }
    // Mirror a real fetch: every call decodes a fresh object/array, so the
    // `rows` array reference changes on every poll even when content doesn't.
    return { ok: true, json: async () => JSON.parse(JSON.stringify(runsBody)) };
  }) as unknown as typeof fetch);

  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  const liveCheckbox = host.querySelector<HTMLInputElement>('[aria-label="Compare run-live"]');
  const doneCheckbox = host.querySelector<HTMLInputElement>('[aria-label="Compare run-done"]');
  expect(liveCheckbox).not.toBeNull();
  expect(doneCheckbox).not.toBeNull();

  const flush = async () => {
    for (let i = 0; i < 8; i++) {
      await Promise.resolve();
    }
  };

  await act(async () => {
    liveCheckbox!.click();
    await flush();
  });
  await act(async () => {
    doneCheckbox!.click();
    await flush();
  });

  expect(metricsCalls["run-live"]).toBeGreaterThanOrEqual(1);
  expect(metricsCalls["run-done"]).toBe(1);
  const liveCallsBeforeRefresh = metricsCalls["run-live"]!;

  const refreshBtn = Array.from(host.querySelectorAll("button")).find(
    (b) => b.textContent === "Refresh",
  );
  expect(refreshBtn).toBeTruthy();
  await act(async () => {
    refreshBtn!.click();
    await flush();
  });

  // the live run's metrics must be refetched since its history can still grow
  expect(metricsCalls["run-live"]).toBeGreaterThan(liveCallsBeforeRefresh);
  // the terminal run's metrics are immutable, so the cache is reused
  expect(metricsCalls["run-done"]).toBe(1);

  await act(async () => { root.unmount(); });
});
