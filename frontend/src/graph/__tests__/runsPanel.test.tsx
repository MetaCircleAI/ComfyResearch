// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { RunsPanel } from "../../components/RunsPanel";

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const NOW = Date.now();

const RUNS = {
  runs: [
    { run_id: "run-aaa000000001", group_id: null, origin: "human", status: "completed",
      created_at: NOW, finished_at: NOW + 1, trainer_node_id: "t1", trainer_title: "Trainer A",
      final_loss: 0.25, final_test_loss: null, steps_completed: 4, duration_seconds: 1.5, hyperparams: {} },
    { run_id: "run-bbb000000001", group_id: "sweep-1", origin: "sweep", status: "failed",
      created_at: NOW, finished_at: NOW + 1, trainer_node_id: "t1", trainer_title: "",
      final_loss: null, final_test_loss: null, steps_completed: 0, duration_seconds: null, hyperparams: {} },
  ],
  next_cursor: null,
};

let host: HTMLDivElement;

beforeEach(() => {
  host = document.createElement("div");
  document.body.appendChild(host);
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (/\/api\/runs\/[^/]+\/metrics/.test(url)) {
      return { ok: true, json: async () => ({ source: "test", data: { loss_history: [1, 2], step_ticks: [0, 1] } }) };
    }
    return { ok: true, json: async () => RUNS };
  }) as unknown as typeof fetch);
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

  expect(host.textContent).toContain("Trainer A");
  expect(host.textContent).not.toContain("run-aaa000000001");
  expect(host.textContent).toContain("sweep-1");
  // collapsed group hides its member row until expanded
  expect(host.textContent).not.toContain("run-bbb0…");

  const toggle = host.querySelector<HTMLButtonElement>('[data-testid="run-group-toggle-sweep-1"]');
  expect(toggle).not.toBeNull();
  expect(toggle!.textContent).toContain("1 run");

  await act(async () => { toggle!.click(); });
  expect(host.textContent).toContain("run-bbb0…");

  const checkboxA = host.querySelector<HTMLInputElement>('[aria-label="Compare Trainer A"]');
  expect(checkboxA).not.toBeNull();
  const rowA = checkboxA!.closest(".cr-runs-panel__row");
  expect(rowA).not.toBeNull();
  expect(rowA!.getAttribute("data-selected")).toBeNull();
  await act(async () => { checkboxA!.click(); });
  expect(rowA!.getAttribute("data-selected")).toBe("true");

  expect(host.querySelector('button[aria-label="Open graph for Trainer A"]')).not.toBeNull();
  expect(host.querySelector('button[aria-label="Delete Trainer A"]')).not.toBeNull();

  expect(host.textContent).toMatch(/ago|just now/);

  expect(host.querySelector('button[aria-label="Refresh"]')).not.toBeNull();
  expect(
    Array.from(host.querySelectorAll("button")).some((b) => b.textContent === "Refresh"),
  ).toBe(false);

  await act(async () => { root.unmount(); });
});

test("shows the empty state when there are no runs", async () => {
  vi.stubGlobal("fetch", vi.fn(async () => ({
    ok: true,
    json: async () => ({ runs: [], next_cursor: null }),
  })) as unknown as typeof fetch);

  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  expect(host.textContent).toContain("Run a training to see it here.");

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

  const deleteBtn = host.querySelector<HTMLButtonElement>('button[aria-label="Delete Trainer A"]');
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
  expect(host.textContent).toContain("Trainer A");

  await act(async () => { root.unmount(); });
});

test("refresh re-fetches metrics for a live selected run but reuses the cache for a terminal one", async () => {
  const runsBody = {
    runs: [
      { run_id: "run-live0000001", group_id: null, origin: "human", status: "running",
        created_at: NOW, finished_at: null, trainer_node_id: "t1", trainer_title: "Live Trainer",
        final_loss: null, final_test_loss: null, steps_completed: 2, duration_seconds: null, hyperparams: {} },
      { run_id: "run-done0000001", group_id: null, origin: "human", status: "completed",
        created_at: NOW, finished_at: NOW + 1, trainer_node_id: "t1", trainer_title: "Done Trainer",
        final_loss: 0.1, final_test_loss: null, steps_completed: 4, duration_seconds: 1, hyperparams: {} },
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

  const liveCheckbox = host.querySelector<HTMLInputElement>('[aria-label="Compare Live Trainer"]');
  const doneCheckbox = host.querySelector<HTMLInputElement>('[aria-label="Compare Done Trainer"]');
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

  expect(metricsCalls["run-live0000001"]).toBeGreaterThanOrEqual(1);
  expect(metricsCalls["run-done0000001"]).toBe(1);
  const liveCallsBeforeRefresh = metricsCalls["run-live0000001"]!;

  const refreshBtn = host.querySelector<HTMLButtonElement>('button[aria-label="Refresh"]');
  expect(refreshBtn).toBeTruthy();
  await act(async () => {
    refreshBtn!.click();
    await flush();
  });

  // the live run's metrics must be refetched since its history can still grow
  expect(metricsCalls["run-live0000001"]).toBeGreaterThan(liveCallsBeforeRefresh);
  // the terminal run's metrics are immutable, so the cache is reused
  expect(metricsCalls["run-done0000001"]).toBe(1);

  await act(async () => { root.unmount(); });
});

test("header uses an h2 title and the panel body sits inside a scroll wrapper", async () => {
  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  const heading = host.querySelector("h2.cr-nodes-panel__title");
  expect(heading).not.toBeNull();
  expect(heading!.textContent).toBe("Runs");

  const header = host.querySelector("header.cr-nodes-panel__header.cr-runs-panel__header");
  expect(header).not.toBeNull();
  expect(header!.contains(heading!)).toBe(true);

  const scroll = host.querySelector(".cr-nodes-panel__scroll");
  expect(scroll).not.toBeNull();
  // groups render inside the scroll wrapper, not as direct siblings of it
  expect(scroll!.querySelector(".cr-runs-panel__group")).not.toBeNull();

  await act(async () => { root.unmount(); });
});

test("runs sharing a sweep title get disambiguated aria-labels and legend entries", async () => {
  const dupRuns = {
    runs: [
      { run_id: "run-aaa000000001", group_id: "sweep-dup", origin: "sweep", status: "completed",
        created_at: NOW, finished_at: NOW + 1, trainer_node_id: "t1", trainer_title: "Trainer",
        final_loss: 0.3, final_test_loss: null, steps_completed: 4, duration_seconds: 1, hyperparams: {} },
      { run_id: "run-bbb000000001", group_id: "sweep-dup", origin: "sweep", status: "completed",
        created_at: NOW, finished_at: NOW + 1, trainer_node_id: "t1", trainer_title: "Trainer",
        final_loss: 0.4, final_test_loss: null, steps_completed: 4, duration_seconds: 1, hyperparams: {} },
    ],
    next_cursor: null,
  };
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    if (/\/api\/runs\/[^/]+\/metrics/.test(url)) {
      return { ok: true, json: async () => ({ source: "test", data: { loss_history: [1, 2], step_ticks: [0, 1] } }) };
    }
    return { ok: true, json: async () => dupRuns };
  }) as unknown as typeof fetch);

  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  const toggle = host.querySelector<HTMLButtonElement>('[data-testid="run-group-toggle-sweep-dup"]');
  expect(toggle).not.toBeNull();
  expect(toggle!.getAttribute("aria-expanded")).toBe("false");
  await act(async () => { toggle!.click(); });
  expect(toggle!.getAttribute("aria-expanded")).toBe("true");

  const checkboxA = host.querySelector<HTMLInputElement>('[aria-label="Compare Trainer · run-aaa0"]');
  const checkboxB = host.querySelector<HTMLInputElement>('[aria-label="Compare Trainer · run-bbb0"]');
  expect(checkboxA).not.toBeNull();
  expect(checkboxB).not.toBeNull();
  // the raw, ambiguous title must not appear as an aria-label on its own
  expect(host.querySelector('[aria-label="Compare Trainer"]')).toBeNull();

  const flush = async () => {
    for (let i = 0; i < 8; i++) {
      await Promise.resolve();
    }
  };
  await act(async () => {
    checkboxA!.click();
    await flush();
  });
  await act(async () => {
    checkboxB!.click();
    await flush();
  });

  const legendItems = Array.from(host.querySelectorAll(".cr-runs-panel__legend-entry"));
  expect(legendItems.map((li) => li.textContent)).toEqual([
    "Trainer · run-aaa0",
    "Trainer · run-bbb0",
  ]);

  await act(async () => { root.unmount(); });
});

test("compare section: heading count, legend titles, and Clear resets selection", async () => {
  vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input);
    const m = /\/api\/runs\/([^/]+)\/metrics/.exec(url);
    if (m) {
      return { ok: true, json: async () => ({ source: "test", data: { loss_history: [1, 2], step_ticks: [0, 1] } }) };
    }
    return { ok: true, json: async () => RUNS };
  }) as unknown as typeof fetch);

  const root = createRoot(host);
  await act(async () => {
    root.render(<RunsPanel onOpenRunGraph={() => {}} />);
  });
  await act(async () => { await Promise.resolve(); });

  const toggle = host.querySelector<HTMLButtonElement>('[data-testid="run-group-toggle-sweep-1"]');
  await act(async () => { toggle!.click(); });

  const checkboxA = host.querySelector<HTMLInputElement>('[aria-label="Compare Trainer A"]');
  const checkboxB = host.querySelector<HTMLInputElement>('[aria-label="Compare run-bbb0…"]');
  expect(checkboxA).not.toBeNull();
  expect(checkboxB).not.toBeNull();

  const flush = async () => {
    for (let i = 0; i < 8; i++) {
      await Promise.resolve();
    }
  };

  await act(async () => {
    checkboxA!.click();
    await flush();
  });
  await act(async () => {
    checkboxB!.click();
    await flush();
  });

  const compareSection = host.querySelector(".cr-runs-panel__compare");
  expect(compareSection).not.toBeNull();
  expect(compareSection!.textContent).toContain("Compare (2)");

  const legendItems = Array.from(host.querySelectorAll(".cr-runs-panel__legend-entry"));
  expect(legendItems.length).toBe(2);
  expect(legendItems.map((li) => li.textContent)).toEqual(["Trainer A", "run-bbb0…"]);

  const clearBtn = Array.from(host.querySelectorAll("button")).find((b) => b.textContent === "Clear");
  expect(clearBtn).not.toBeUndefined();
  await act(async () => {
    clearBtn!.click();
    await flush();
  });

  expect(host.querySelectorAll("[data-selected]").length).toBe(0);
  expect(host.querySelector(".cr-runs-panel__compare")).toBeNull();

  await act(async () => { root.unmount(); });
});
