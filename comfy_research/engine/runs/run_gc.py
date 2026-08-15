"""Single-owner retention GC for agent- and sweep-origin runs. Runs only in the API server process."""
from __future__ import annotations

import json
import logging
import shutil

from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.schemas.run_record import TERMINAL_STATUSES, now_ms

logger = logging.getLogger(__name__)

_GRACE_MS = 10 * 60 * 1000.0
_DEFAULTS = {
    "max_runs_agent": 2000, "max_age_days_agent": None,
    "max_runs_sweep": 2000,
    "worker_slots": 2,
}
# (origin, cap-config-key): sweep is the highest-volume producer (one run per
# evaluated point in a sweep or coordinate-descent session), so it gets the same
# cap/grace/terminal treatment as agent-origin runs.
_CAPPED_ORIGINS = (("agent", "max_runs_agent"), ("sweep", "max_runs_sweep"))


def load_gc_config() -> dict:
    path = run_store.runs_root() / "config.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    return {**_DEFAULTS, **{k: raw[k] for k in _DEFAULTS if k in raw}}


def run_gc_once() -> list[str]:
    cfg = load_gc_config()
    cutoff_ms = now_ms() - _GRACE_MS
    max_age = cfg["max_age_days_agent"]
    age_cutoff = now_ms() - max_age * 86_400_000.0 if max_age else None

    def prunable(r: dict) -> bool:
        return (r["status"] in TERMINAL_STATUSES
                and r["finished_at"] is not None and r["finished_at"] < cutoff_ms)

    pruned: list[str] = []
    for origin, cap_key in _CAPPED_ORIGINS:
        rows: list[dict] = []
        q = RunQuery(origin=origin, order_by="-created_at", limit=500)
        while True:
            page, cursor = run_index.query_runs(q)
            rows.extend(page)
            if cursor is None:
                break
            q.cursor = cursor
        cap = cfg[cap_key]
        over_cap = rows[cap:]  # rows are newest-first
        for r in over_cap:
            if prunable(r):
                pruned.append(r["run_id"])
        if origin == "agent" and age_cutoff is not None:
            for r in rows[:cap]:
                if prunable(r) and r["finished_at"] < age_cutoff:
                    pruned.append(r["run_id"])
    for run_id in pruned:
        shutil.rmtree(run_store.run_dir(run_id), ignore_errors=True)
    run_index.delete_rows(pruned)
    for run_id in pruned:
        logger.info("run GC pruned %s", run_id)
    return pruned
