---
doc_type: reference
doc_status: stable-core
---

:::{div} cr-eyebrow
Reference
:::

# Data contracts

## Graph document

Graph document version: `1`.

```json
{
  "version": 1,
  "nodes": [],
  "edges": [],
  "viewport": { "x": 0, "y": 0, "zoom": 1 }
}
```

A node requires `id` and a generated `type`; it also carries `position`,
validated `data`, and optional parent-layout fields. An edge requires `id`,
`source`, and `target`, with nullable `sourceHandle` and `targetHandle`.

Only serialized edges determine dependencies. Position and viewport are editor
state and do not connect nodes.

Source: `comfy_research/schemas/graph.py`.

## Workspace snapshot

Workspace snapshot version: `3`.

The root contains `active_project_id` and one or more projects. Each project
owns exactly one canvas. `active_project_id` is validated against the project
collection. To compare variants, use one project per variant.

`GET /api/workspace` loads `data/workspace.json` when it exists. If it is
absent, the backend creates and persists a fresh version-3 workspace with one
project and one canvas. An invalid existing workspace is an error rather than
an instruction to silently discard state.

Source: `comfy_research/schemas/workspace.py` and
`comfy_research/api/workspace.py`.

## Saved graph entry

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | Stable library identifier |
| `name` | string | Display name |
| `tier` | `small`, `medium`, or `large` | Export filtering already applied to `document` |
| `document` | GraphDocument | Saved graph version and content |
| `savedAt` | number | Unix time in milliseconds |
| `libraryOrigin` | optional `combined_model` | Origin marker for supported combined-model entries |

Libraries accept at most 200 entries. Workflow JSON lists keep the newest 200
inserts. Canonical Templates use one JSON file per ID under
`data/graph_library/templates/` and trim the oldest valid entries when the same
limit is exceeded.

Template IDs must be non-empty and cannot contain slash, backslash, or a
leading dot when used as canonical filenames.

## Run store (`data/runs/`)

Each training run started through `POST /api/train` or `POST /api/runs` gets
its own directory, keyed by `run_id`:

```
data/runs/
  {run_id}/
    run.json          # RunRecord: metadata, graph config snapshot, hyperparams
    metrics.ndjson     # append-only per-step metric rows
    results.json       # terminal snapshot (complete/paused payload, or last
                        # known snapshot on abort/failure/crash)
  config.json           # GC configuration (see the Runs API reference)
  index.db               # rebuildable read index (see below)
```

`run.json` is written atomically (`write_run_record`) on every status
transition. `metrics.ndjson` is append-only: each line is one delta row
(`{"idx", "loss", ...}`), covering only the metric indices not already
written, so appends stay O(1) instead of re-writing the whole cumulative
history on every event. `results.json` is written once, at the run's terminal
event.

### Metrics authority rule

`results.json` wins over `metrics.ndjson` whenever it is present:
`load_series()` returns `results.json`'s content if the file exists and
parses, otherwise it rebuilds the series (`loss_history`,
`test_loss_history`, `reg_loss_history`, `step_ticks`, `epoch_ticks`) from
`metrics.ndjson`. `GET /api/runs/{run_id}/metrics` reports which source won
as `"source": "results" | "ndjson"`. This is the single rule used everywhere
a run's metrics are read: the API, index rebuild, and stale-run
reconciliation all call the same `load_series()` function, so they never
disagree about which file is authoritative.

### `index.db` is rebuildable, never authoritative

`data/runs/index.db` is a SQLite index over the fields needed to list,
filter, and sort runs quickly. It is derived entirely from the `run.json` and
metrics files in each run directory, and `rebuild_index()` in
`comfy_research/engine/runs/run_index.py` can fully regenerate it at any time
by replaying every `data/runs/run-*/run.json`. A `run.json` that fails to
parse is not skipped during rebuild: it is indexed with a synthetic
`unreadable` status so it stays visible (and deletable) instead of
disappearing from listings.

`rebuild_index()` is wired into the server startup lifespan
(`comfy_research/main.py`), which detects two recovery cases and rebuilds
automatically before serving traffic: a missing or corrupt `index.db` (a
`sqlite3.DatabaseError` opening it), and an index whose row count is lower
than the number of `run-*/run.json` directories actually on disk. It
also runs on demand from `scripts/rebuild_run_index.py`. What runs
automatically after every async-submitted run finishes, in addition to
startup, is `reconcile_stale_running()` (marks stuck `running`/`queued` rows
`crashed`) and the retention GC; both of those read and update existing index
rows rather than rebuilding the whole file. Never hand-edit `index.db`
directly either way: any edit not reflected in the corresponding `run.json`
is discarded the next time the index is rebuilt, and in the meantime it only
leaves the index and the files it's supposed to mirror disagreeing.

### What is never persisted

The run store keeps only training-loop metrics and lightweight metadata. The
following are stripped before anything is written to `data/runs/`:

- **Checkpoints** (`checkpoint_b64` is stripped from both the graph
  snapshot in `run.json` (`RUN_RESULT_DATA_KEYS`) and the terminal payload
  in `results.json` (`_RESULT_STRIP_KEYS`); it never appears in
  `metrics.ndjson` because that file only ever receives per-step metric
  rows, not checkpoint data). `memoryCheckpoint_b64`, the `model_checkpoint`
  node's separate memory-checkpoint field used on both local and remote
  runs, is a different key, stripped only from the `run.json` graph
  snapshot (also via `RUN_RESULT_DATA_KEYS`); it is not part of
  `_RESULT_STRIP_KEYS`, but it also never appears in the trainer's terminal
  event payload in the first place, so it does not reach `results.json`
  either way.
- **Rendered images**: `plot_png_base64` and related preview/plot PNG
  payloads.
- **Embedding and attention histories**: `observable_embedding_histories`,
  `observable_attention_slice_histories`, and per-node
  `embeddingHistory`/`attentionMapFrames` UI blobs.
- Other UI-only result fields the frontend stashes on node `data` (loss/test
  histories, tick arrays, run summaries, last-error text; the full list is
  `RUN_RESULT_DATA_KEYS` in `comfy_research/schemas/run_record.py`) are
  stripped from the graph snapshot stored in `run.json` (`strip_result_data`)
  and from `results.json` (`_RESULT_STRIP_KEYS` in
  `comfy_research/engine/runs/run_store.py`).

`run.json` stores a config-only graph snapshot: node `data` with these
result/UI keys removed, so the run's inputs are reproducible without
carrying the run's outputs back into the graph document.

### `paused` is terminal in the run store

`paused` is one of the run store's terminal statuses (`TERMINAL_STATUSES`
includes it alongside `completed`, `failed`, `aborted`, and `crashed`): a
paused run will not accept further metric events and is eligible for
deletion like any other finished run. Resuming a paused run does not reopen
it: the client submits a **new** run whose `TrainRequest.resume` carries the
checkpoint state from the `paused` event, and whose `run_parent_id` is set to
the paused run's `run_id`. The new run's `RunRecord.parent_id` records that
link, so a resume chain can be traced back through `parent_id` without the
store ever mutating a terminal run in place.

Source: `comfy_research/engine/runs/run_store.py`,
`comfy_research/engine/runs/run_index.py`,
`comfy_research/schemas/run_record.py`. Route contracts:
[Runs API](runs-api.md).

## Export tiers

| Tier | Filtering contract |
| --- | --- |
| Small | Remove checkpoint bytes and known plot, visualization, and runtime histories |
| Medium | Remove checkpoint bytes but retain plot and visualization data |
| Large | Return the full graph document unchanged |

The tier describes filtering, not confidentiality. Inspect all documents before
publishing them.
