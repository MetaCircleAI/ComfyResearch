# Run Store Design (rev 2, post-Codex-review)

Status: DRAFT rev 2 — revised per Codex review 2026-08-15; pending user approval.

## Problem

ComfyResearch persists no training results server-side. `POST /api/train` streams NDJSON and keeps nothing; the browser stashes `lossHistory` / `memoryCheckpoint_b64` back into node `data`, which lands in `workspace.json` or graph-library templates (hence the 21 MB library bloat). Results are lost if the stream drops, there is no run history, no cross-run comparison, and no way for an agent to submit a run and query results later.

## Goals (v1)

1. Every training run is persisted server-side with a `run_id`: metadata, hyperparameters, scalar metric histories, terminal status.
2. Agent-first async API: submit returns `run_id` immediately; execution is detached from any HTTP stream; poll/list/filter/bulk-delete.
3. A runs panel in the canvas UI: run list with grouping, curve-overlay comparison.
4. Supports agent mass-rollouts: thousands of runs, concurrent creation, O(1) write path, grouping, batch GC, crash recovery.

## Non-goals (v1)

- Checkpoint/blob externalization (phase 2; streams pass `checkpoint_b64` through unchanged; the store never persists it).
- Backfill of existing embedded results.
- wandb/MLflow export. Multi-user/auth.
- CRL runs (`post_train`'s CRL generator variant): explicitly excluded from capture in v1; classic trainer runs only.

## Architecture

**Files are the source of truth; SQLite is a rebuildable read index. Persistence happens exclusively in the API-host server process.**

### Capture point: engine layer, not the HTTP generator

`RunWriter` hooks where trainer events are actually produced/consumed — wrapping `iter_trainer_events` / `iter_trainer_events_from_context` consumption sites:

- Single run (`/api/train` local path): the stream generator drives a `RunWriter` alongside yielding.
- **Sweep / coordinate descent**: `train_sweep.py` and `train_coordinate_descent.py` consume inner-run events internally and only emit wrapper events upward; each **inner run gets its own `RunWriter`** (own `run_id`, `group_id` = sweep session id) at that consumption site. An API-level tee cannot see these — this is why capture lives in the engine.
- **Remote runs**: the API-host side consumes the SSH event stream (`remote/ssh.py` iterator); `RunWriter` attaches there. The remote CLI process never writes the store (it runs on the remote host's checkout — writing there would create a split-brain store).
- **Async submit** (below): the worker drives `RunWriter` directly.

### Execution detached from the response stream (agent path)

Starlette cancels streaming work on client disconnect, and the remote iterator kills the SSH process in `finally` — so a tee alone cannot make runs durable. Therefore:

- **`POST /api/runs` (async submit)**: validates via the existing prepare pipeline (400 on bad graph), registers the run, enqueues onto a server-owned worker pool (thread pool, configurable cap, default = 2; excess runs queue as `queued`), returns **202 + `run_id`** synchronously. Optional `Idempotency-Key` header: same key returns the existing run instead of double-submitting. Execution and persistence are independent of any client connection.
- **`POST /api/train` (existing, browser path)**: unchanged semantics — stream drives execution, disconnect aborts (matches "closing the tab cancels"). A `RunWriter` tees what is emitted, and abort-on-disconnect finalizes the run as `aborted` with partial metrics. First event added: `{"type": "run_registered", "run_id"}`.

Agents use submit+poll; the browser keeps its live stream. Both paths converge on the same engine-level capture.

### On-disk layout (source of truth)

```
data/runs/
  {run_id}/                  # "run-" + uuid4().hex[:12]
    run.json                 # RunRecord (atomic write, rewritten on status change)
    metrics.ndjson           # append-only per-step scalar DELTA rows
    results.json             # terminal snapshot: full histories (atomic write, once)
```

### Metrics scheme (delta-based; cumulative-history trap addressed)

The trainer emits **cumulative** histories on every `metrics` event; appending raw payloads would be O(n²) in storage. Instead `RunWriter` keeps the last-seen length per series and appends **only new entries** as scalar rows to `metrics.ndjson`. It also retains the latest cumulative snapshot in memory so that:

- baseline step-0 values recorded before the first `metrics` event are captured from the first emission's full history (deltas start from index 0);
- on `aborted` / `error` — which emit no histories — `results.json` is still written from the last-seen snapshot;
- on `complete`, `results.json` is written from the terminal event's authoritative histories.

**Authority rule**: if `results.json` exists it is the authoritative series; `metrics.ndjson` is authoritative only for runs that died without one (crash). `GET /api/runs/{id}/metrics` serves exactly one source and reports which (`"source": "results" | "ndjson"`), never a merge.

Stripped from all persisted data in v1: `checkpoint_b64`, `plot_png_base64`, embedding/attention histories.

### RunRecord (`run.json`) — new `comfy_research/schemas/run_record.py`

```
run_id, schema_version: 1
group_id: str | None       # sweep session / rollout batch
parent_id: str | None      # originating run (e.g. resume-continuation) or agent session
origin: "human" | "agent" | "sweep"
status: "queued" | "running" | "completed" | "failed" | "aborted" | "paused" | "crashed" | "unreadable"
created_at, started_at, finished_at: float | None (unix ms)
trainer_node_id, device, error_detail
graph: GraphDocument       # config-only snapshot (results/UI blobs stripped via existing tier logic)
hyperparams: dict[str, scalar]  # flattened via generated param models
```

`TrainRequest` gains optional `run_origin` / `run_group_id` / `run_parent_id` (default `origin="human"`) — existing clients unaffected.

**`paused` semantics (v1)**: terminal in the store. Resume still happens through the existing client-held `checkpoint_b64` flow; the continuation is a **new run** with `parent_id` = the paused run. The store does not promise resume-by-run_id (that requires phase-2 checkpoint persistence).

### Crash recovery

- The index carries `last_heartbeat_at`, updated (index-only, coalesced to ≥1 s intervals) on each event batch.
- On server startup — and lazily whenever a `running` row's heartbeat is older than 60 s — the run is reconciled to `crashed` (file rewritten, index updated). No permanently stuck `running` rows.
- Interrupted `metrics.ndjson` tail lines are tolerated on read: a non-parsing final line is dropped with a logged warning.
- A `run.json` that fails to parse surfaces as `status="unreadable"` in listings (id + path) — a deliberate break from the graph-library silent-skip pattern.

### SQLite index (`data/runs/index.db`) — write discipline

- WAL mode, **per-process connection**, `busy_timeout=5000`, transactions kept to single upserts. WAL serializes writers; it does not make many-writer contention free — so index writes are limited to: registration, coalesced heartbeat, terminal upsert (with summary columns). Per-step metrics never touch the index.
- Columns: RunRecord scalars + `hyperparams_json` + summaries materialized at terminal state: `final_loss`, `final_test_loss`, `best_test_loss`, `steps_completed`, `duration_seconds`.
- Not a truth source: validated on startup; missing/corrupt → rebuild by scanning `data/runs/*/run.json` (also `scripts/rebuild_run_index.py`). Write path is file-first; index failure logs a warning, never fails the run.

## HTTP API (new router `api/runs.py`)

| Method | Path | Notes |
| --- | --- | --- |
| POST | `/api/runs` | async submit: body = TrainRequest (+ origin/group/parent), 202 + `{run_id}`; optional `Idempotency-Key` |
| GET | `/api/runs` | filters `status`, `origin`, `group_id`, `since`, `hyperparam.<key>`, `ids=` (bulk fetch); `order_by` (e.g. `-final_loss`); **cursor pagination** (`cursor`/`limit`, default 100) |
| GET | `/api/runs/{run_id}` | RunRecord + summary |
| GET | `/api/runs/{run_id}/metrics` | single-source series (see authority rule), optional `downsample=N` |
| GET | `/api/runs/groups` | per-group status counts + best summaries |
| POST | `/api/runs/{run_id}/abort` | for submitted runs (delegates to existing train control) |
| DELETE | `/api/runs/{run_id}` | refuses `running`/`queued` |
| DELETE | `/api/runs` | bulk; requires ≥1 filter; terminal-state runs only |

Errors use a structured envelope `{"code", "detail"}` (new pattern; existing endpoints migrate later).

## Runs panel UI (frontend)

- Left-rail "Runs" panel: table (status dot, group/trainer title, created, duration, final loss), grouped by `group_id`, `origin=agent` groups collapsed by default.
- Multi-select → overlay loss/test-loss curves (reuse existing curve components), legend annotated with differing hyperparams.
- Row actions: open stored config graph on canvas; delete.
- Polls `GET /api/runs` while any run is non-terminal.

## GC / retention

- **Single-owner**: only the API server process runs GC (startup + periodic), never the CLI.
- Eligible: terminal-state runs only, older than a 10-minute grace period.
- Default policy: keep all `origin=human`; for `origin=agent`, prune oldest beyond `max_runs_agent` (default 2000). Every prune logs what was dropped — no silent caps.
- Agent-facing cleanup: bulk `DELETE /api/runs?group_id=...`.
- Optional `data/runs/config.json`: `max_runs_agent`, `max_age_days_agent`, worker-pool size.

## Testing

- Unit: delta extraction from cumulative emissions (incl. step-0 baseline, abort-without-histories); authority rule; hyperparam flattening; index rebuild equivalence (write N, delete index, rebuild, compare query results).
- API: submit→poll→terminal RunRecord correctness; idempotency key; filters + cursor pagination; bulk-delete guards; unreadable surfacing; abort of queued/running submitted runs.
- Failure: kill worker mid-run → heartbeat reconciliation to `crashed`; truncated ndjson tail tolerated.
- Concurrency: worker pool at cap + interleaved queries against WAL index.
- Sweep: inner runs each captured with `group_id`; wrapper events unchanged.
- Frontend: grouped list from fixture; overlay selection.

## Phasing

- v1: everything above.
- Phase 2: checkpoint/blob persistence in a local content-addressed artifact store (reuse `remote/execution_artifacts.py` design) → real resume-by-run_id; backfill; structured-error migration of existing endpoints; CRL run capture; optional wandb exporter.

## Codex review disposition (2026-08-15)

| # | Finding | Disposition |
| --- | --- | --- |
| 1 | Critical: disconnect cancels training; tee ≠ durability | Added detached execution: `POST /api/runs` worker pool; `/api/train` keeps browser semantics (disconnect = abort, finalized as `aborted`) |
| 2 | High: CLI RunWriter = split-brain on remote host | Persistence is API-host-only; capture attaches to the SSH stream consumer |
| 3 | High: API-level tee misses sweep/CD inner runs | Capture moved to engine-level consumption sites; inner runs get own RunWriter |
| 4 | High: cumulative histories → O(n²) or loss | Delta-based writer + snapshot; explicit single-source authority rule |
| 5 | High: no crash recovery | Heartbeat + `crashed` status + startup/lazy reconciliation |
| 6 | Medium: WAL over-claimed | Write discipline: per-process conn, busy_timeout, start/heartbeat/terminal writes only |
| 7 | Medium: GC races live writers | Single-owner GC, terminal-only, grace period |
| 8 | Medium: stream-first API | 202 submit, idempotency key, cursor pagination, `ids=` bulk fetch, `queued` state |
| 9 | Medium: `paused` misleading without checkpoints | Documented terminal-in-store; resume = new run with `parent_id`; real resume in phase 2 |
| 10 | Medium: CRL variant unaddressed | Explicitly excluded from v1, listed in phase 2 |
