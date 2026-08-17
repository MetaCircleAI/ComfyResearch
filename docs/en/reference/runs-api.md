---
doc_type: reference
doc_status: stable-core
---

:::{div} cr-eyebrow
Reference
:::

# Runs API

The run store persists every training run started through `POST /api/train`
or `POST /api/runs` under `data/runs/{run_id}/`. The routes below query and
manage that store. Files on disk are the source of truth; `data/runs/index.db`
is a rebuildable read index (see
[Data contracts](data-contracts.md) for the on-disk
layout).

CRL (curriculum-reinforcement) trainer runs, submitted through streaming
`POST /api/train` for a `crl_trainer` node, are not captured by the run store
at all: no `run.json` is written and no run ID is returned, so these runs
never appear in `GET /api/runs`, `GET /api/runs/{run_id}`, or the index.

## Async submit contract

`POST /api/runs` accepts the same `TrainRequest` body as `POST /api/train`
but does not stream. It returns immediately with `202 Accepted` and the run
executes detached from the HTTP request:

| Behavior | Contract |
| --- | --- |
| Response | `202` with `{"run_id", "status"}` (`status` is `"queued"`) |
| `Idempotency-Key` header | Optional. Repeating the same key while the first submission is in flight (or after it has been recorded) returns the same run instead of starting a second one. |
| Remote GPU trainer | `400` with `{"detail": {"code": "remote_not_supported", "detail": "..."}}` (see the error envelope section below). Async submit only runs locally; use the streaming `POST /api/train` for a trainer node configured with `computeDevice: "cuda"` and `remoteGpu: true`. |
| Serialization | Runs submitted for the same `trainer_node_id` execute one at a time, FIFO, because the underlying trainer control registry holds one slot per trainer ID. Runs for different trainer IDs execute concurrently up to `worker_slots`. |

## Routes

| Method and path | Contract |
| --- | --- |
| `POST /api/runs` | Submit a run for async execution. See above. |
| `GET /api/runs` | List runs. Query params below. Returns `{"runs": [...], "next_cursor"}`. |
| `GET /api/runs/groups` | Summarize runs by `group_id`: per-group status counts, best test loss, best final loss. |
| `GET /api/runs/{run_id}` | Full run record plus a `summary` (`final_loss`, `final_test_loss`, `best_test_loss`, `steps_completed`) computed from the metrics authority. `404 run_not_found` if the run does not exist. |
| `GET /api/runs/{run_id}/metrics` | The metrics series for one run. See below. `404 run_not_found` if the run does not exist, and also if it is `unreadable` (unlike `GET /api/runs/{run_id}`, this route does not special-case unreadable runs). |
| `POST /api/runs/{run_id}/abort` | Cooperatively abort a run that was submitted through `POST /api/runs` (the async worker pool). Returns `{"ok": true}` if a cancellation was issued, `{"ok": false}` if the worker pool has no active or queued entry for this ID (either because the run is already terminal, or because it was never submitted through `POST /api/runs` in the first place, e.g. it is a streaming `POST /api/train` run; the worker pool doesn't track those). `404 run_not_found` if the run does not exist at all, and also if it is `unreadable`. To abort a run started through streaming `POST /api/train`, use `POST /api/train/control` with its `trainer_node_id` instead. |
| `DELETE /api/runs/{run_id}` | Delete one run's directory and index row. `409 run_active` if the run is not in a terminal or `unreadable` state (abort it first). `404 run_not_found` if the run does not exist. |
| `DELETE /api/runs` | Bulk delete. Requires at least one filter; see below. Returns `{"deleted": <count>}`. |

### List query params (`GET /api/runs`, and filters for `DELETE /api/runs`)

| Param | Meaning |
| --- | --- |
| `status` | Exact match on run status. |
| `origin` | Exact match on `human`, `agent`, or `sweep`. |
| `group_id` | Exact match on group ID. |
| `since` | Unix time in milliseconds; only runs created at or after this time. |
| `ids` | Comma-separated list of run IDs. |
| `hyperparam.{node_id}.{field}` | Filter on a flattened hyperparameter value, e.g. `hyperparam.optimizer.learningRate=0.01`. Compared as text. |
| `order_by` | One of `created_at`, `finished_at`, `final_loss`, `final_test_loss`, `best_test_loss`, `steps_completed`, `duration_seconds`. Prefix with `-` for descending (default: `-created_at`). An unrecognized column falls back to `-created_at`. |
| `limit` | Page size, default `100`, clamped to `1..500`. |
| `cursor` | Opaque cursor from a previous page's `next_cursor`. |

Cursor pagination is keyset-based (not offset), so it stays correct while new
runs are inserted. `next_cursor` is `null` on the last page.

### `GET /api/runs/{run_id}/metrics`

| Param | Meaning |
| --- | --- |
| `downsample` | If set and a series is longer than this value, stride-sample it down to roughly this many points. Response includes `"downsampled": true` when any series was reduced. |

Response shape: `{"source": "results" | "ndjson", "data": {...}, "downsampled": bool}`.
`source` reports which store backed the response; see the authority rule in
[Data contracts](data-contracts.md).

## Status lifecycle

```
queued -> running -> completed | failed | aborted | paused
```

| Status | Meaning |
| --- | --- |
| `queued` | Submitted, not yet started (worker pool is busy with another run on the same trainer, or the run has not been dispatched yet). |
| `running` | Executing. |
| `completed` | Finished normally (`complete` NDJSON event). |
| `failed` | Errored (`error` NDJSON event, an unhandled exception during execution, or a validation failure at submit time). |
| `aborted` | Stopped cooperatively (`POST /api/runs/{run_id}/abort`, `POST /api/train/control`, or the client disconnecting mid-stream). |
| `paused` | Stopped with resumable state. Terminal in the run store: resuming starts a **new** run whose `TrainRequest.resume` carries the checkpoint and whose `run_parent_id` points back at this run. See [Data contracts](data-contracts.md). |
| `crashed` | Reconciliation status. Any run still `running` or `queued` at server startup is marked `crashed` with `finished_at` set (nothing can legitimately still be executing in a fresh process). During normal operation, a run that stays `running` or `queued` past a heartbeat timeout (no progress event for 60 seconds) with no terminal event ever recorded, e.g. the server process died mid-run, is also marked `crashed`. Both cases run through `reconcile_stale_running()`; it is not periodic and it is not the same operation as rebuilding `index.db`. |
| `unreadable` | Not a stored status value; a synthetic state returned by the API/index when `run.json` exists on disk but fails to parse. Unreadable runs are deletable (`DELETE /api/runs/{run_id}` and bulk delete both treat `unreadable` as eligible) so they can be cleared without hand-editing the store. |

`completed`, `failed`, `aborted`, `paused`, and `crashed` are terminal: the
run store will not accept further metric events for them.

## Error envelope

Every error response from `/api/runs*` is a FastAPI `HTTPException`, so the
JSON response body nests the structured error under the top-level `detail`
key that FastAPI always wraps `HTTPException.detail` in: the response is
`{"detail": {"code": ..., "detail": ...}}`, not a flat object:

```json
{"detail": {"code": "run_not_found", "detail": "No run 'run-xxxxxxxxxxxx'."}}
```

| `code` | Status | When |
| --- | --- | --- |
| `run_not_found` | 404 | The run ID does not exist. |
| `invalid_run_id` | 400 | The `run_id` path parameter is not a well-formed run ID (e.g. it contains a path separator). |
| `invalid_cursor` | 400 | The `cursor` query parameter on `GET /api/runs` could not be parsed. |
| `invalid_query_param` | 400 | `since` is not a valid number, or `limit` is not a valid integer. |
| `remote_not_supported` | 400 | `POST /api/runs` was called for a trainer node configured for remote GPU. |
| `run_active` | 409 | `DELETE /api/runs/{run_id}` was called on a run that is not terminal or `unreadable`. |
| `filter_required` | 400 | `DELETE /api/runs` was called with no filter at all. |

## Bulk delete filter requirement

`DELETE /api/runs` refuses to run with zero filters: it always requires at
least one of `status`, `origin`, `group_id`, `since`, `ids`, or a
`hyperparam.*` filter, so an empty query can never wipe the entire store.
Given filters, it paginates through every matching row, deletes those whose
status is terminal or `unreadable`, and skips any active runs the filter also
matched (it does not abort them).

## Garbage collection

A retention sweep for `origin=agent` and `origin=sweep` runs at server
startup and again after every async-submitted run finishes execution.
Configuration is read from
`data/runs/config.json`; any keys not present fall back to defaults:

| Key | Default | Meaning |
| --- | --- | --- |
| `max_runs_agent` | `2000` | Keep at most this many `agent`-origin runs (newest first); older terminal runs past this cap are eligible for pruning. |
| `max_age_days_agent` | `None` (disabled) | If set, also prune terminal `agent`-origin runs older than this many days, even within the cap. |
| `max_runs_sweep` | `2000` | Same cap and grace/terminal rules as `max_runs_agent`, applied to `sweep`-origin runs (the highest-volume producer, since each sweep or coordinate-descent session writes one run per evaluated point). |
| `worker_slots` | `2` | Number of runs the async worker pool can execute concurrently (across distinct `trainer_node_id`s). Read once at process start. |

Only runs that are terminal, have a recorded `finished_at`, and finished more
than 10 minutes ago are eligible for pruning; this grace period keeps a
just-finished run visible before GC can remove it. GC never touches
`human` origin runs.

## Known limitations

The `train_control` registry that backs pause and abort signals holds one
slot per `trainer_node_id`, not one per run. Avoid running the same graph
concurrently through both `POST /api/runs` (the async worker pool) and a
streaming `POST /api/train` request: if two runs share a `trainer_node_id`
while both are active, a pause or abort signal is routed by trainer ID and
can land on the wrong run.

## curl example

Submit a minimal CPU run, poll it, then fetch its metrics. The body shape
below is the same one used by `minimal_cpu_train_request` in the test suite
(`comfy_research/tests/train_test_fixtures.py`): a two-layer MLP trained for
three steps on a tiny synthetic linear dataset.

```bash
# 1. Submit
curl -sS -X POST http://127.0.0.1:8000/api/runs \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: demo-run-1' \
  -d '{
    "trainer_node_id": "trainer",
    "nodes": [
      {"id": "dataset", "type": "linear_dataset", "data": {
        "inputDim": 2, "outputDim": 1, "trainSize": 8, "testSize": 4,
        "noiseLevel": 0, "seed": 0, "samplingMode": "fixed"}},
      {"id": "model", "type": "mlp_model", "data": {
        "inputDim": 2, "outputDim": 1, "depth": 1, "width": 4,
        "activation": "relu", "seed": 0}},
      {"id": "optimizer", "type": "adam_optimizer", "data": {"learningRate": 0.01}},
      {"id": "loss", "type": "mse_loss", "data": {}},
      {"id": "trainer", "type": "trainer", "data": {
        "trainingSteps": 3, "logFrequency": 1, "batchSize": -1,
        "computeDevice": "cpu"}}
    ],
    "edges": [
      {"id": "dataset-trainer", "source": "dataset", "target": "trainer",
       "sourceHandle": "dataset", "targetHandle": "dataset"},
      {"id": "model-trainer", "source": "model", "target": "trainer",
       "sourceHandle": "model", "targetHandle": "model"},
      {"id": "optimizer-trainer", "source": "optimizer", "target": "trainer",
       "sourceHandle": "optimizer", "targetHandle": "optimizer"},
      {"id": "loss-trainer", "source": "loss", "target": "trainer",
       "sourceHandle": "loss", "targetHandle": "loss"}
    ]
  }'
# => {"run_id": "run-xxxxxxxxxxxx", "status": "queued"}

# 2. Poll
curl -sS http://127.0.0.1:8000/api/runs/run-xxxxxxxxxxxx
# => {"run_id": "...", "status": "completed", ..., "summary": {"final_loss": ..., ...}}

# 3. Fetch metrics
curl -sS http://127.0.0.1:8000/api/runs/run-xxxxxxxxxxxx/metrics
# => {"source": "results", "data": {"loss_history": [...], ...}, "downsampled": false}
```
