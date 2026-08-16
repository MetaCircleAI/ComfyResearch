# Runs Panel Redesign

Status: DRAFT rev 2 — revised per Codex review 2026-08-17; pending user approval.
Builds on: the run-store branch (`worktree-run-store`), specifically `frontend/src/components/RunsPanel.tsx`, `frontend/src/graph/runsApi.ts`, `frontend/src/graph/runCompareOverlay.ts`, and the `/api/runs` backend.

## Problem

The current Runs panel is functionally complete but visually raw: native blue checkboxes, run hashes in bordered pills as the primary label, oversized typography with no hierarchy, a 232px chart squeezed by large margins, and a legend that lists every run twice (train + test). It does not match the app's polished warm-paper aesthetic, and run hashes carry no information for the user.

## Scope

Visual refresh + information-hierarchy rework of the existing panel. Behavior preserved: selection→overlay, 3s polling while active, delete, group collapse. One deliberate behavior change: open-config-graph moves from name-click to a dedicated always-visible icon button (name area becomes the selection toggle). One small backend addition (trainer title + index migration). Explicitly excluded: run detail expansion, search/filter, pagination/load-more, in-progress step display.

## 1. Data (the only backend change)

- `RunRecord` gains `trainer_title: str = ""`, extracted in `build_run_record` from the trainer node's `data.instanceTitle` (empty string when absent).
- `run_index` gains a `trainer_title` column in `_COLUMNS`/schema/upsert/row-dict lockstep, returned in `GET /api/runs` rows.
- **Schema-drift migration (required)**: an existing healthy `index.db` without the column will NOT trigger the repair/rebuild hook (it only fires on corruption or row-undercount), and `query_runs`'s SELECT would fail outright. `_connect()` therefore checks `PRAGMA table_info(runs)` after `executescript(_SCHEMA)` and issues `ALTER TABLE runs ADD COLUMN trainer_title TEXT DEFAULT ''` when absent (cheap, idempotent, single check per connection; pre-existing rows show the hash fallback until their next upsert or a rebuild).
- Existing runs persisted before this change have no `trainer_title`; they display the hash fallback. Acceptable — no backfill.
- Frontend formats relative time from `created_at` ("just now", "3m ago", "2h ago", "yesterday", then a short date) and duration from `duration_seconds` ("12s", "4m12s", "1h03m"). No new backend fields for these.
- Group summary line (`8 runs · best 3.2e-3`) is computed client-side from already-fetched rows (min of finite `final_loss` in the group). No backend change. Known limitation, accepted: the panel fetches `limit=200`, so for histories beyond 200 runs the summary reflects loaded rows only (pagination stays out of scope).

## 2. Run row

Two-layer row, full-row click toggles selection:

- **Main line**: status dot · trainer title (medium weight, truncated with ellipsis) · right-aligned final loss in monospace (`toPrecision(3)`; em-dash placeholder when null).
- **Sub line**: `3m ago · 4m12s` in `--cr-text-3`, smaller size. Duration segment omitted when `duration_seconds` is null.
- **Title fallback**: when `trainer_title` is empty, show the run id truncated to `run-b004…` (first 8 chars of the hash + ellipsis).
- **Actions always visible, low emphasis** (hover-only reveal is unusable on touch and hurts discoverability): open-graph (↗) and delete (✕, terminal statuses only, existing handler + error surfacing) render as small muted icon buttons (`--cr-text-4`) at the row's right edge, intensifying to `--cr-text-2` on hover/focus. Both carry `aria-label`s ("Open graph for <title>", "Delete <title>").
- **Selection semantics stay a real checkbox** (a plain button role cannot convey checked state to assistive tech and cannot legally nest the action buttons): each row keeps an `<input type="checkbox">`, visually hidden but focusable (`.cr-visually-hidden` pattern), wrapped in a `<label>` that covers the title + sub-line area (NOT the action buttons, which are sibling `<button>`s outside the label). Native semantics give multiselect, keyboard toggling, and `:checked` state for free; the selected style (2px left accent bar `--cr-accent` + subtle tinted background) is driven by `:has(:checked)` on the row (or a `data-selected` attribute mirror — implementation's choice, same visual).
- **Open-config-graph** moves from "click the run name" to the always-visible ↗ icon button, since the name area now toggles selection. This is the one deliberate behavior change from the current panel.
- Full `run_id` shown via the row's `title` attribute on hover.
- **Status dot colors** (theme tokens only): completed `--cr-chart-2` (green family), failed/crashed `--cr-chart-1` (red family), running = accent-colored dot with a CSS pulse animation, queued `--cr-text-4`, aborted/paused = hollow dot (border, transparent fill), unreadable `--cr-text-4` hollow.

## 3. Group rows, header, empty state

- Group row: `▸ sweep-lr · 8 runs · best 3.2e-3` — chevron rotates on expand, children indented. Collapse default unchanged (all-sweep/agent groups collapsed).
- Panel header matches Nodes/Templates chrome (`cr-nodes-panel__header`): title "Runs" + a small icon-only refresh button (↻) right-aligned (aria-label "Refresh"), replacing the default-styled text button.
- Empty state: centered muted text in the panel body ("Run a training to see it here." — final copy to match the app's existing empty-hint tone, cf. `SavedGraphLibraryPanel` `emptyHint`).
- Error banner keeps existing behavior, restyled to token colors (small text, `--cr-chart-1`).

## 4. Compare section

- Distinct section under the list, separated by a hairline (`--cr-hairline`): header `Compare (2)` + a small "Clear" text button that empties the selection.
- Chart: `SweepVizLinePlot` currently emits `width={232} height={122}` on the shared `.cr-tviz-chart` class with no viewBox and no responsive CSS. Changes: (a) add `viewBox="0 0 232 122"` to the component's `<svg>` (no visual change anywhere — fixed width/height still governs default rendering); (b) scale ONLY inside a runs-panel-scoped wrapper: `.cr-runs-panel__compare .cr-tviz-chart { width: 100%; height: auto; }`. The shared `.cr-tviz-chart` rules are never modified globally — other plots are untouched. Stretched SVG text scales up proportionally; at panel widths (~300-500px, ≤2.2×) this is acceptable and avoids a chart-internals rewrite (explicitly out of scope).
- Legend: built and owned by the panel (it CANNOT come from `SweepVizLinePlot`'s `legendSummary`/`showLegendList` props, and `buildRunCompareSeries` deliberately emits separate train/test series). The panel derives a legend model from the selected runs — `{runId, title (fallback short hash), color, hasTest}` — reusing the same color-assignment order as `buildRunCompareSeries` (extract the color-cycling into a shared helper so the two cannot drift). One entry per run: solid line sample + (when `hasTest`) a dashed sample in the same color, then the title in `--cr-text-2`.
- `showLegendList` is set to false; the `N series` count line is removed.

## Non-goals

Run detail expansion, search, pagination, progress display, chart-internals redesign, changing selection/polling/delete semantics.

## Error handling

Unchanged from current panel (fetch errors → error banner; delete errors → banner via existing catch). New formatting helpers are pure functions; null/undefined inputs render placeholders, never throw.

## Testing

- Backend: `trainer_title` extraction in `build_run_record` (with/without instanceTitle); index column round-trip in `query_runs` rows; rebuild path includes the column; **legacy-schema migration test**: create an index with the OLD schema (no `trainer_title`), insert a row, then open via `_connect()` and assert `query_runs` succeeds and returns `trainer_title: ""` (this is the most dangerous regression and must be covered).
- Frontend (vitest/jsdom): relative-time and duration formatters (unit); row renders title/fallback/sub-line; checkbox toggle updates selection state; action buttons present with correct `aria-label`s; legend renders one entry per run with title text; empty state renders. Existing `runsPanel.test.tsx` selectors hard-code the old checkbox markup — they will be updated, not weakened. Honest gap, accepted: jsdom cannot verify CSS hover-emphasis or the stretched-SVG rendering; those are verified manually in the browser.
- CSS gate: `npm run verify:css-tokens` must stay green (token vars only).
