# Runs Panel Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restyle the Runs panel per the approved spec: trainer-title-first two-layer rows with native-checkbox selection semantics, always-visible muted action buttons, group summaries, themed header/empty state, and a panel-owned compare legend with a full-width chart.

**Architecture:** One small backend addition (`trainer_title` on RunRecord + SQLite index with an idempotent ALTER migration in `_connect`), then pure frontend rework of `RunsPanel.tsx` + scoped CSS. Spec: `docs/superpowers/specs/2026-08-17-runs-panel-redesign.md`.

**Tech Stack:** Python/Pydantic/sqlite3 backend; React + TS, plain token-based CSS, vitest/jsdom frontend.

## Global Constraints

- Backend tests: `/opt/homebrew/Caskroom/miniconda/base/envs/comfyresearch/bin/python -m pytest <paths> -v` from the worktree root (`/Users/abroham/Desktop/ComfyResearch/.claude/worktrees/run-store`). Frontend: `cd frontend && npx vitest run <paths>`; CSS gate `npm run verify:css-tokens` (no raw hex — `var(--cr-*)` only).
- The index is never a truth source; index write failures log, never raise. The new column migration must be idempotent and run before any SELECT can touch the column.
- Shared chart CSS (`.cr-tviz-chart`, `.cr-tviz-chart-wrap`) is NEVER modified globally; all stretching lives under `.cr-runs-panel__compare`. `SweepVizLinePlot` already has `viewBox="0 0 232 122"` — do not modify the component.
- Selection stays a real `<input type="checkbox">` (visually hidden, focusable); action buttons are siblings OUTSIDE the label, always visible, with aria-labels.
- Status colors/tokens: completed `--cr-chart-2`; failed/crashed `--cr-chart-1`; running `--cr-accent` + pulse; queued `--cr-text-4`; aborted/paused/unreadable hollow (border `--cr-text-4`, transparent fill).
- Existing behavior preserved except: open-config-graph moves to the ↗ icon button.
- `Date.now()` is fine in app code; formatter tests must inject `nowMs` explicitly (no fake timers needed).

## File Structure

| File | Responsibility |
| --- | --- |
| `comfy_research/schemas/run_record.py` (modify) | `trainer_title` field |
| `comfy_research/engine/runs/run_writer.py` (modify) | extract `instanceTitle` in `build_run_record` |
| `comfy_research/engine/runs/run_index.py` (modify) | column + `_COLUMNS` + upsert + ALTER migration |
| `frontend/src/graph/runFormat.ts` (new) | `formatRelativeTime`, `formatDuration`, `runDisplayTitle` |
| `frontend/src/graph/runsApi.ts` (modify) | `RunRow.trainer_title` |
| `frontend/src/graph/runCompareOverlay.ts` (modify) | shared `runSeriesColor`, `buildRunLegend` |
| `frontend/src/components/RunsPanel.tsx` (modify) | full rework |
| `frontend/src/index.css` (modify) | new `cr-runs-panel__*` styles |
| Tests | `comfy_research/tests/test_run_index.py`, `test_run_record.py` (or writer test file), `test_runs_api.py`; `frontend/src/graph/__tests__/runFormat.test.ts` (new), `runsPanel.test.tsx`, `runCompareOverlay.test.ts` |

---

### Task 1: Backend `trainer_title` + index migration

**Files:**
- Modify: `comfy_research/schemas/run_record.py` (RunRecord), `comfy_research/engine/runs/run_writer.py:88-109` (`build_run_record`), `comfy_research/engine/runs/run_index.py` (`_COLUMNS`, `_SCHEMA`, `_connect`, `upsert_run`)
- Test: `comfy_research/tests/test_run_index.py`, `comfy_research/tests/test_run_writer.py`, `comfy_research/tests/test_runs_api.py`

**Interfaces:**
- Consumes: existing `RunRecord`, `build_run_record`, `_connect`/`upsert_run`/`query_runs`.
- Produces: `RunRecord.trainer_title: str = ""`; `query_runs` rows include `"trainer_title"`; opening a legacy index auto-migrates.

- [ ] **Step 1: Write the failing tests**

Append to `comfy_research/tests/test_run_index.py`:

```python
def test_legacy_index_without_trainer_title_auto_migrates(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    # Build an index with the PRE-trainer_title schema and one row, bypassing _connect.
    import sqlite3

    tmp_path.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(tmp_path / "index.db")
    conn.executescript(
        """
        CREATE TABLE runs (
          run_id TEXT PRIMARY KEY, group_id TEXT, parent_id TEXT,
          origin TEXT NOT NULL, status TEXT NOT NULL,
          created_at REAL NOT NULL, started_at REAL, finished_at REAL,
          last_heartbeat_at REAL, trainer_node_id TEXT NOT NULL,
          device TEXT DEFAULT '', error_detail TEXT DEFAULT '',
          hyperparams_json TEXT NOT NULL DEFAULT '{}',
          final_loss REAL, final_test_loss REAL, best_test_loss REAL,
          steps_completed INTEGER, duration_seconds REAL
        );
        """
    )
    conn.execute(
        "INSERT INTO runs (run_id, origin, status, created_at, trainer_node_id) "
        "VALUES ('run-legacy000001', 'human', 'completed', 1.0, 't1')"
    )
    conn.commit()
    conn.close()

    rows, _ = run_index.query_runs(RunQuery())
    assert [r["run_id"] for r in rows] == ["run-legacy000001"]
    assert rows[0]["trainer_title"] == ""


def test_trainer_title_round_trips_through_index(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    rec = _record(status="completed").model_copy(update={"trainer_title": "Grokking Trainer"})
    run_store.write_run_record(rec)
    run_index.upsert_run(rec)
    rows, _ = run_index.query_runs(RunQuery(ids=[rec.run_id]))
    assert rows[0]["trainer_title"] == "Grokking Trainer"
```

Append to `comfy_research/tests/test_run_writer.py`:

```python
def test_build_run_record_extracts_trainer_title() -> None:
    from comfy_research.engine.runs.run_writer import build_run_record
    from comfy_research.schemas.train_request import TrainRequest
    from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request

    body = minimal_cpu_train_request()
    for n in body["nodes"]:
        if n["id"] == body["trainer_node_id"]:
            n["data"] = {**n["data"], "instanceTitle": "My Trainer"}
    rec = build_run_record(TrainRequest.model_validate(body))
    assert rec.trainer_title == "My Trainer"

    rec2 = build_run_record(TrainRequest.model_validate(minimal_cpu_train_request()))
    assert rec2.trainer_title == ""

    body3 = minimal_cpu_train_request()
    for n in body3["nodes"]:
        if n["id"] == body3["trainer_node_id"]:
            n["data"] = {**n["data"], "instanceTitle": None}
    rec3 = build_run_record(TrainRequest.model_validate(body3))
    assert rec3.trainer_title == ""  # None must not become the string "None"
```

In `comfy_research/tests/test_runs_api.py`, extend `_seed_terminal` (add `trainer_title="Seeded Trainer"` to the `RunRecord(...)` construction) and add to `test_list_filters_and_hyperparam` one assertion: `assert body["runs"][0]["trainer_title"] == "Seeded Trainer"` (place it after the existing status-filter assertion, where `body` holds the completed-run response).

- [ ] **Step 2: Run tests to verify they fail**

Run: `/opt/homebrew/Caskroom/miniconda/base/envs/comfyresearch/bin/python -m pytest comfy_research/tests/test_run_index.py -k "trainer_title or legacy_index" comfy_research/tests/test_run_writer.py -k trainer_title -v`
Expected: FAIL (ValidationError on unknown field / missing column / missing key)

- [ ] **Step 3: Implement**

`run_record.py` — add to `RunRecord` after `device`:

```python
    trainer_title: str = ""
```

`run_writer.py` `build_run_record` — after the `device = ...` line (NOT raw `str()`: that would coerce `None` to `"None"` and non-strings to reprs; only genuine strings count, trimmed):

```python
    raw_title = (trainer.data or {}).get("instanceTitle") if trainer else None
    trainer_title = raw_title.strip() if isinstance(raw_title, str) else ""
```

and pass `trainer_title=trainer_title,` in the `RunRecord(...)` call (after `device=device`).

`run_index.py`:
- `_COLUMNS`: insert `"trainer_title"` immediately after `"device"`.
- `_SCHEMA` CREATE TABLE: add `trainer_title TEXT DEFAULT '',` after the `device` line.
- `upsert_run` values tuple: insert `rec.trainer_title` at the position matching `_COLUMNS` (after `rec.device`).
- `_connect()` — after `conn.executescript(_SCHEMA)`:

```python
    cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    if "trainer_title" not in cols:
        conn.execute("ALTER TABLE runs ADD COLUMN trainer_title TEXT DEFAULT ''")
```

(`_row_to_dict` needs no change — it zips `_COLUMNS`.)

- [ ] **Step 4: Run the full backend run-store suites**

Run: `/opt/homebrew/Caskroom/miniconda/base/envs/comfyresearch/bin/python -m pytest comfy_research/tests/test_run_index.py comfy_research/tests/test_run_writer.py comfy_research/tests/test_runs_api.py comfy_research/tests/test_run_gc.py comfy_research/tests/test_train_run_capture.py -v`
Expected: PASS (the ALTER must not break rebuild/reconcile/GC paths)

- [ ] **Step 5: Commit**

```bash
git add comfy_research/schemas/run_record.py comfy_research/engine/runs/run_writer.py \
  comfy_research/engine/runs/run_index.py comfy_research/tests/test_run_index.py \
  comfy_research/tests/test_run_writer.py comfy_research/tests/test_runs_api.py
git commit -m "feat: persist trainer title on runs with idempotent index migration"
```

---

### Task 2: Formatters + RunRow type

**Files:**
- Create: `frontend/src/graph/runFormat.ts`
- Modify: `frontend/src/graph/runsApi.ts` (`RunRow`)
- Test: `frontend/src/graph/__tests__/runFormat.test.ts`

**Interfaces:**
- Produces: `formatRelativeTime(ms: number, nowMs?: number): string`, `formatDuration(seconds: number | null): string | null`, `runDisplayTitle(row: { trainer_title?: string; run_id: string }): string`; `RunRow` gains `trainer_title: string`.

- [ ] **Step 1: Write the failing test**

```ts
// frontend/src/graph/__tests__/runFormat.test.ts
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd frontend && npx vitest run src/graph/__tests__/runFormat.test.ts`
Expected: FAIL — module not found

- [ ] **Step 3: Implement**

```ts
// frontend/src/graph/runFormat.ts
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
```

In `runsApi.ts`, add `trainer_title: string;` to `RunRow` (after `trainer_node_id`).

- [ ] **Step 4: Run tests**

Run: `cd frontend && npx vitest run src/graph/__tests__/runFormat.test.ts && npx tsc --noEmit -p . 2>&1 | grep -c "runsApi\|runFormat" || true`
Expected: tests PASS; zero tsc errors mentioning the touched files (baseline has pre-existing errors elsewhere).

- [ ] **Step 5: Commit**

```bash
git add frontend/src/graph/runFormat.ts frontend/src/graph/runsApi.ts \
  frontend/src/graph/__tests__/runFormat.test.ts
git commit -m "feat: add run display formatters and trainer_title row field"
```

---

### Task 3: Panel list rework (rows, groups, header, empty state, CSS)

**Files:**
- Modify: `frontend/src/components/RunsPanel.tsx` (list portion; compare section untouched until Task 4), `frontend/src/index.css`
- Test: `frontend/src/graph/__tests__/runsPanel.test.tsx`

**Interfaces:**
- Consumes: Task 2's `formatRelativeTime`/`formatDuration`/`runDisplayTitle`, `RunRow.trainer_title`.
- Produces: new row/group/header/empty DOM structure and `cr-runs-panel__*` classes that Task 4's compare section slots under. Selection state/logic (`selectedRunIds`, `onToggleSelect`, polling, delete handler, metrics effect) unchanged.

- [ ] **Step 1: Update the tests to the new contract (they will fail against current code)**

Rewrite the assertions in `frontend/src/graph/__tests__/runsPanel.test.tsx` (keep the existing fetch-stub scaffolding and the delete-failure + live-metrics tests, updating only selectors):

- Fixture rows gain `trainer_title` (`"Trainer A"` for run-aaa, `""` for run-bbb).
- Grouped/collapse test: unchanged toggle testid; additionally assert the group toggle text contains `1 run` (count) for sweep-1.
- New/updated assertions in the render test:
  - `host.textContent` contains `"Trainer A"`; does NOT contain the full `run-aaa…` id as visible text (fallback rows show `run-bbb0…` style short hash — with the fixture id `run-bbb` shorter than 8 chars, expect `run-bbb…`? No: `slice(0,8)` of `"run-bbb"` is `"run-bbb"`, so expect `"run-bbb…"`. Use realistic 16-char ids in fixtures instead: `run-aaa000000001`, `run-bbb000000001`, and expect `"run-bbb0…"`).
  - Each row has `input[type=checkbox]` with `aria-label` `Compare Trainer A` (title-based, not id-based).
  - Row has a `button[aria-label="Open graph for Trainer A"]` and (terminal row) `button[aria-label="Delete Trainer A"]`.
  - Clicking the checkbox sets the row container's `data-selected="true"`.
  - Sub-line renders relative time text (assert contains `"ago"` or `"just now"` using a `created_at` near `Date.now()` in fixtures).
  - Empty-state test: stub fetch returning `{runs: [], next_cursor: null}`, assert text `"Run a training to see it here."`.
  - Header: `button[aria-label="Refresh"]` exists; old text-"Refresh" button gone.
- Update the delete-failure test's clicked selector to `button[aria-label="Delete Trainer A"]`; update the live-metrics test's checkbox selectors to the new aria-labels.

- [ ] **Step 2: Run to verify failures**

Run: `cd frontend && npx vitest run src/graph/__tests__/runsPanel.test.tsx`
Expected: FAIL on the new selectors

- [ ] **Step 3: Implement the JSX rework**

In `RunsPanel.tsx`, replace the header, group-toggle, and row JSX (state/effects untouched). Imports add: `formatDuration, formatRelativeTime, runDisplayTitle` from `../graph/runFormat`.

Header:

```tsx
      <header className="cr-nodes-panel__header">
        <span>Runs</span>
        <button
          type="button"
          className="cr-runs-panel__refresh"
          aria-label="Refresh"
          onClick={load}
        >
          ↻
        </button>
      </header>
```

Empty state (after the error paragraph):

```tsx
      {!error && rows.length === 0 ? (
        <p className="cr-runs-panel__empty">Run a training to see it here.</p>
      ) : null}
```

Group summary helper (module scope):

```tsx
function groupSummary(rows: RunRow[]): string {
  const finite = rows.map((r) => r.final_loss).filter((v): v is number => v != null && Number.isFinite(v));
  const count = `${rows.length} run${rows.length === 1 ? "" : "s"}`;
  if (!finite.length) return count;
  return `${count} · best ${Math.min(...finite).toPrecision(3)}`;
}
```

Group toggle:

```tsx
              <button
                type="button"
                className="cr-runs-panel__group-toggle"
                data-testid={`run-group-toggle-${group.key}`}
                onClick={() => setExpanded((s) => ({ ...s, [group.key]: !isExpanded }))}
              >
                <span className="cr-runs-panel__chevron" data-expanded={isExpanded}>▸</span>
                <span className="cr-runs-panel__group-label">{group.label}</span>
                <span className="cr-runs-panel__group-summary">{groupSummary(group.rows)}</span>
              </button>
```

Row:

```tsx
                  const title = runDisplayTitle(row);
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
```

(The row map callback changes from an expression to a block body returning this JSX. The old status text `<span>{row.status}</span>` is removed — status is conveyed by the dot color + title attribute; keep `data-status` for styling/tests.)

- [ ] **Step 4: CSS**

Check whether `.cr-visually-hidden` exists in `frontend/src/index.css` (`grep -n "cr-visually-hidden" frontend/src/index.css`); if absent, add the standard clip pattern. Then add (token vars only, adjust the existing `.cr-runs-panel__row`/`__status-dot`/`__error` rules rather than duplicating them):

```css
.cr-visually-hidden {
  position: absolute; width: 1px; height: 1px; margin: -1px;
  padding: 0; border: 0; clip: rect(0 0 0 0); overflow: hidden; white-space: nowrap;
}
.cr-runs-panel__refresh,
.cr-runs-panel__icon-btn {
  background: none; border: none; cursor: pointer;
  color: var(--cr-text-4); font-size: 13px; padding: 2px 4px; border-radius: 4px;
}
.cr-runs-panel__refresh:hover, .cr-runs-panel__refresh:focus-visible,
.cr-runs-panel__icon-btn:hover, .cr-runs-panel__icon-btn:focus-visible {
  color: var(--cr-text-2); background: var(--cr-surface-2);
}
.cr-runs-panel__row {
  display: flex; align-items: center; gap: 4px;
  padding: 5px 8px 5px 6px; border-left: 2px solid transparent; border-radius: 4px;
}
.cr-runs-panel__row[data-selected] {
  border-left-color: var(--cr-accent);
  background: var(--cr-surface-2);
}
.cr-runs-panel__row-select {
  display: flex; align-items: center; gap: 7px; flex: 1; min-width: 0; cursor: pointer;
}
.cr-runs-panel__row-text { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 1px; }
.cr-runs-panel__row-main { display: flex; align-items: baseline; gap: 8px; }
.cr-runs-panel__title {
  flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  font-size: 13px; font-weight: 500; color: var(--cr-text-1);
}
.cr-runs-panel__loss {
  font-family: var(--cr-font-mono, monospace); font-size: 12px; color: var(--cr-text-2);
}
.cr-runs-panel__row-sub { font-size: 11px; color: var(--cr-text-3); }
.cr-runs-panel__actions { display: flex; align-items: center; gap: 0; }
.cr-runs-panel__status-dot {
  width: 8px; height: 8px; border-radius: 50%; flex: none; background: var(--cr-text-4);
}
.cr-runs-panel__status-dot[data-status="completed"] { background: var(--cr-chart-2); }
.cr-runs-panel__status-dot[data-status="failed"],
.cr-runs-panel__status-dot[data-status="crashed"] { background: var(--cr-chart-1); }
.cr-runs-panel__status-dot[data-status="running"] {
  background: var(--cr-accent); animation: cr-runs-pulse 1.4s ease-in-out infinite;
}
.cr-runs-panel__status-dot[data-status="aborted"],
.cr-runs-panel__status-dot[data-status="paused"],
.cr-runs-panel__status-dot[data-status="unreadable"] {
  background: transparent; border: 1.5px solid var(--cr-text-4);
}
@keyframes cr-runs-pulse { 50% { opacity: 0.35; } }
.cr-runs-panel__group-toggle {
  display: flex; align-items: center; gap: 6px; width: 100%;
  background: none; border: none; cursor: pointer; padding: 6px 8px;
  font-size: 12px; color: var(--cr-text-2); text-align: left;
}
.cr-runs-panel__chevron { transition: transform 120ms ease; color: var(--cr-text-4); }
.cr-runs-panel__chevron[data-expanded="true"] { transform: rotate(90deg); }
.cr-runs-panel__group-label { font-weight: 500; }
.cr-runs-panel__group-summary { color: var(--cr-text-3); font-size: 11px; }
.cr-runs-panel__group .cr-runs-panel__row { margin-left: 10px; }
.cr-runs-panel__empty {
  padding: 24px 12px; text-align: center; font-size: 12px; color: var(--cr-text-3);
}
```

Also update the EXISTING `.cr-runs-panel__error` rule (index.css ~line 1586, currently color-only) to the spec's small-text restyle:

```css
.cr-runs-panel__error {
  color: var(--cr-chart-1); font-size: 12px; padding: 6px 10px; margin: 0;
}
```

Check `--cr-font-mono` exists in `tokens.css` (`grep -n "font-mono" frontend/src/tokens.css`); if not, use the plain `monospace` fallback form shown (the `var(--x, fallback)` keyword `monospace` is not a hex and passes the ratchet).

- [ ] **Step 5: Run tests + gates**

Run: `cd frontend && npx vitest run src/graph/__tests__/runsPanel.test.tsx && npm run verify:css-tokens`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add frontend/src/components/RunsPanel.tsx frontend/src/index.css \
  frontend/src/graph/__tests__/runsPanel.test.tsx
git commit -m "feat: redesign runs panel rows, groups, header, and empty state"
```

---

### Task 4: Compare section (legend model, scoped chart stretch, clear button)

**Files:**
- Modify: `frontend/src/graph/runCompareOverlay.ts`, `frontend/src/components/RunsPanel.tsx` (compare section), `frontend/src/index.css`
- Test: `frontend/src/graph/__tests__/runCompareOverlay.test.ts`, `frontend/src/graph/__tests__/runsPanel.test.tsx`

**Interfaces:**
- Consumes: Task 3's DOM/classes; `runDisplayTitle`.
- Produces: `runSeriesColor(index: number): string`; `type RunLegendEntry = { runId: string; title: string; color: string; hasTest: boolean }`; `buildRunLegend(inputs: RunSeriesInput[]): RunLegendEntry[]` where `RunSeriesInput` is the existing exported-or-local input type (export it).

- [ ] **Step 1: Write the failing tests**

Append to `runCompareOverlay.test.ts`:

```ts
import { buildRunCompareSeries, buildRunLegend, runSeriesColor } from "../runCompareOverlay";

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
```

In `runsPanel.test.tsx`, extend the metrics/selection test (or add one): select two runs (metrics stubbed), assert: a heading containing `Compare (2)`; a `button` with text `Clear` that empties selection (after click, `data-selected` rows gone and compare section unmounted); legend list items equal to the two trainer titles (one entry each, no `(test)` suffix text).

- [ ] **Step 2: Run to verify failures**

Run: `cd frontend && npx vitest run src/graph/__tests__/runCompareOverlay.test.ts src/graph/__tests__/runsPanel.test.tsx`
Expected: FAIL

- [ ] **Step 3: Implement**

`runCompareOverlay.ts`:

```ts
export type RunSeriesInput = { runId: string; label: string; data: Record<string, number[]> };

export function runSeriesColor(index: number): string {
  return SERIES_COLORS[index % SERIES_COLORS.length]!;
}

export type RunLegendEntry = { runId: string; title: string; color: string; hasTest: boolean };

export function buildRunLegend(inputs: RunSeriesInput[]): RunLegendEntry[] {
  return inputs.map((input, i) => ({
    runId: input.runId,
    title: input.label,
    color: runSeriesColor(i),
    hasTest: (input.data.test_loss_history ?? []).length > 0,
  }));
}
```

and switch `buildRunCompareSeries`'s color line to `const color = runSeriesColor(i);`.

`RunsPanel.tsx` compare section: keep a `compareInputs` state alongside `compareSeries` (or derive both from one state holding the fetched `{runId, label, data}` list — implementation's choice; the plan's shape: store the inputs array in state, derive `series = buildRunCompareSeries(inputs)` and `legend = buildRunLegend(inputs)` via `useMemo`). The metrics effect's `.then` now builds inputs with `label: runDisplayTitle(row)` (look up the row by id from `rows`; fallback `runDisplayTitle({run_id: runId})` when the row vanished). Replace the section JSX:

```tsx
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
```

CSS additions:

```css
.cr-runs-panel__compare {
  margin-top: 8px; padding: 8px; border-top: 1px solid var(--cr-hairline);
}
.cr-runs-panel__compare .cr-tviz-chart { width: 100%; height: auto; }
.cr-runs-panel__compare-header {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 12px; font-weight: 500; color: var(--cr-text-2); margin-bottom: 6px;
}
.cr-runs-panel__legend { list-style: none; margin: 6px 0 0; padding: 0; display: flex; flex-direction: column; gap: 3px; }
.cr-runs-panel__legend-entry {
  display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--cr-text-2);
}
```

- [ ] **Step 4: Full frontend sweep + gates**

Run: `cd frontend && npx vitest run && npm run verify:css-tokens && npm run build 2>&1 | tail -2`
Expected: all tests PASS, ratchet holds, build succeeds

- [ ] **Step 5: Backend regression sweep**

Run: `/opt/homebrew/Caskroom/miniconda/base/envs/comfyresearch/bin/python -m pytest comfy_research/tests -q -m "not repro and not slow" --deselect "comfy_research/tests/test_information_bottleneck_reproduction.py::InformationBottleneckReproductionTests::test_single_logit_full_batch_updates_match_reference_trajectory"`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add frontend/src/graph/runCompareOverlay.ts frontend/src/components/RunsPanel.tsx \
  frontend/src/index.css frontend/src/graph/__tests__/runCompareOverlay.test.ts \
  frontend/src/graph/__tests__/runsPanel.test.tsx
git commit -m "feat: panel-owned compare legend with full-width chart and clear action"
```
