# comfy_research/api/runs.py
"""Run store API: async submit, query, metrics, abort, delete. Files are truth."""
from __future__ import annotations

import shutil

from fastapi import APIRouter, Header, HTTPException, Request

from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.engine.runs.run_worker import get_worker_pool
from comfy_research.schemas.run_record import TERMINAL_STATUSES
from comfy_research.schemas.train_request import TrainRequest

router = APIRouter(prefix="/api/runs", tags=["runs"])

_HYPERPARAM_PREFIX = "hyperparam."


def _err(status: int, code: str, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "detail": detail})


def _validate_run_id(run_id: str) -> None:
    """Reject a malformed ``run_id`` path param (e.g. path-traversal-shaped) with a
    structured 400 instead of letting ``run_store.run_dir``'s ``ValueError`` surface
    as an unstructured 500 from deeper in the call stack."""
    try:
        run_store.run_dir(run_id)
    except ValueError:
        raise _err(400, "invalid_run_id", f"{run_id!r} is not a valid run ID.")


def _parse_float_param(p, name: str) -> float | None:
    raw = p.get(name)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise _err(400, "invalid_query_param", f"{name}={raw!r} is not a valid number.")


def _parse_int_param(p, name: str, default: int) -> int:
    raw = p.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise _err(400, "invalid_query_param", f"{name}={raw!r} is not a valid integer.")


def _query_from_request(request: Request) -> RunQuery:
    p = request.query_params
    hyper = {k[len(_HYPERPARAM_PREFIX):]: v for k, v in p.items()
             if k.startswith(_HYPERPARAM_PREFIX)}
    ids = [s for s in (p.get("ids") or "").split(",") if s] or None
    return RunQuery(
        status=p.get("status"), origin=p.get("origin"), group_id=p.get("group_id"),
        since_ms=_parse_float_param(p, "since"),
        ids=ids, hyperparams=hyper,
        order_by=p.get("order_by") or "-created_at",
        limit=_parse_int_param(p, "limit", 100), cursor=p.get("cursor"),
    )


@router.post("", status_code=202)
def submit_run(body: TrainRequest,
               idempotency_key: str | None = Header(default=None)) -> dict:
    rec = get_worker_pool().submit(body, idempotency_key=idempotency_key)
    return {"run_id": rec.run_id, "status": rec.status}


@router.get("")
def list_runs(request: Request) -> dict:
    q = _query_from_request(request)
    try:
        rows, next_cursor = run_index.query_runs(q)
    except (ValueError, IndexError):
        raise _err(400, "invalid_cursor", f"cursor {q.cursor!r} could not be parsed.")
    return {"runs": rows, "next_cursor": next_cursor}


@router.get("/groups")
def list_groups() -> dict:
    return {"groups": run_index.group_summary()}


@router.get("/{run_id}")
def get_run(run_id: str) -> dict:
    _validate_run_id(run_id)
    rec = run_store.read_run_record(run_id)
    if rec is None:
        if (run_store.run_dir(run_id) / "run.json").exists():
            # file present but unparseable: surface it, don't 404 (spec: unreadable)
            return {"run_id": run_id, "status": "unreadable", "summary": None}
        raise _err(404, "run_not_found", f"No run {run_id!r}.")
    _, series = run_store.load_series(run_id)
    return {**rec.model_dump(mode="json"), "summary": run_store.summarize(series)}


@router.get("/{run_id}/metrics")
def get_run_metrics(run_id: str, downsample: int | None = None) -> dict:
    _validate_run_id(run_id)
    if run_store.read_run_record(run_id) is None:
        raise _err(404, "run_not_found", f"No run {run_id!r}.")
    source, data = run_store.load_series(run_id)
    downsampled = False
    if downsample and downsample > 0:
        out = {}
        for key, series in data.items():
            if isinstance(series, list) and len(series) > downsample:
                stride = -(-len(series) // downsample)
                out[key] = series[::stride]
                downsampled = True
            else:
                out[key] = series
        data = out
    return {"source": source, "data": data, "downsampled": downsampled}


@router.post("/{run_id}/abort")
def abort_run(run_id: str) -> dict:
    _validate_run_id(run_id)
    ok = get_worker_pool().abort(run_id)
    if not ok:
        rec = run_store.read_run_record(run_id)
        if rec is None:
            raise _err(404, "run_not_found", f"No run {run_id!r}.")
        return {"ok": False}
    return {"ok": True}


def _delete_run_files(run_id: str) -> None:
    shutil.rmtree(run_store.run_dir(run_id), ignore_errors=True)
    run_index.delete_rows([run_id])


_DELETABLE_STATUSES = TERMINAL_STATUSES | {"unreadable"}


@router.delete("/{run_id}")
def delete_run(run_id: str) -> dict:
    _validate_run_id(run_id)
    rec = run_store.read_run_record(run_id)
    if rec is None:
        if (run_store.run_dir(run_id) / "run.json").exists():
            _delete_run_files(run_id)  # unreadable: deletable, that's the point
            return {"ok": True}
        raise _err(404, "run_not_found", f"No run {run_id!r}.")
    if rec.status not in _DELETABLE_STATUSES:
        raise _err(409, "run_active", "Abort the run before deleting it.")
    _delete_run_files(run_id)
    return {"ok": True}


@router.delete("")
def bulk_delete(request: Request) -> dict:
    q = _query_from_request(request)
    if not any([q.status, q.origin, q.group_id, q.since_ms, q.ids, q.hyperparams]):
        raise _err(400, "filter_required",
                   "Bulk delete requires at least one filter (status/origin/group_id/since/ids).")
    # Collect ALL matching ids first (paginate to the end), then delete the deletable
    # ones — deleting while paginating would shift the cursor and skip matches.
    q.limit = 500
    to_delete: list[str] = []
    while True:
        rows, cursor = run_index.query_runs(q)
        to_delete.extend(r["run_id"] for r in rows if r["status"] in _DELETABLE_STATUSES)
        if cursor is None:
            break
        q.cursor = cursor
    for run_id in to_delete:
        _delete_run_files(run_id)
    return {"deleted": len(to_delete)}
