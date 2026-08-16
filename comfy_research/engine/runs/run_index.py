"""Rebuildable SQLite read-index over ``data/runs/*/run.json`` (never a truth source)."""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from comfy_research.engine.runs import run_store
from comfy_research.schemas.run_record import RunRecord, now_ms

logger = logging.getLogger(__name__)

_COLUMNS = (
    "run_id", "group_id", "parent_id", "origin", "status", "created_at",
    "started_at", "finished_at", "last_heartbeat_at", "trainer_node_id",
    "device", "trainer_title", "error_detail", "hyperparams_json", "final_loss",
    "final_test_loss", "best_test_loss", "steps_completed", "duration_seconds",
)
_ORDERABLE = {"created_at", "finished_at", "final_loss", "final_test_loss",
              "best_test_loss", "steps_completed", "duration_seconds"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, group_id TEXT, parent_id TEXT,
  origin TEXT NOT NULL, status TEXT NOT NULL,
  created_at REAL NOT NULL, started_at REAL, finished_at REAL,
  last_heartbeat_at REAL, trainer_node_id TEXT NOT NULL,
  device TEXT DEFAULT '', trainer_title TEXT DEFAULT '', error_detail TEXT DEFAULT '',
  hyperparams_json TEXT NOT NULL DEFAULT '{}',
  final_loss REAL, final_test_loss REAL, best_test_loss REAL,
  steps_completed INTEGER, duration_seconds REAL
);
CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status);
CREATE INDEX IF NOT EXISTS idx_runs_group ON runs(group_id);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);
"""


def index_path() -> Path:
    return run_store.runs_root() / "index.db"


def _connect() -> sqlite3.Connection:
    index_path().parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(index_path(), timeout=5)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    if "trainer_title" not in cols:
        try:
            conn.execute("ALTER TABLE runs ADD COLUMN trainer_title TEXT DEFAULT ''")
        except sqlite3.OperationalError:
            pass
    return conn


def upsert_run(rec: RunRecord, summary: dict | None = None) -> None:
    s = summary or {}
    duration = (
        (rec.finished_at - rec.started_at) / 1000.0
        if rec.finished_at is not None and rec.started_at is not None else None
    )
    try:
        with _connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO runs ({','.join(_COLUMNS)}) "
                f"VALUES ({','.join('?' * len(_COLUMNS))})",
                (rec.run_id, rec.group_id, rec.parent_id, rec.origin, rec.status,
                 rec.created_at, rec.started_at, rec.finished_at, now_ms(),
                 rec.trainer_node_id, rec.device, rec.trainer_title, rec.error_detail,
                 json.dumps(rec.hyperparams), s.get("final_loss"),
                 s.get("final_test_loss"), s.get("best_test_loss"),
                 s.get("steps_completed"), duration),
            )
    except sqlite3.Error:
        logger.warning("run index upsert failed for %s", rec.run_id, exc_info=True)


def touch_heartbeat(run_id: str, at_ms: float) -> None:
    try:
        with _connect() as conn:
            conn.execute("UPDATE runs SET last_heartbeat_at=? WHERE run_id=?", (at_ms, run_id))
    except sqlite3.Error:
        logger.warning("run index heartbeat failed for %s", run_id, exc_info=True)


@dataclass
class RunQuery:
    status: str | None = None
    origin: str | None = None
    group_id: str | None = None
    since_ms: float | None = None
    ids: list[str] | None = None
    hyperparams: dict[str, str] = field(default_factory=dict)
    order_by: str = "-created_at"
    limit: int = 100
    cursor: str | None = None


def _row_to_dict(row: tuple) -> dict:
    d = dict(zip(_COLUMNS, row))
    d["hyperparams"] = json.loads(d.pop("hyperparams_json") or "{}")
    return d


def query_runs(q: RunQuery) -> tuple[list[dict], str | None]:
    key = q.order_by.lstrip("-")
    if key not in _ORDERABLE:
        key, q = "created_at", RunQuery(**{**q.__dict__, "order_by": "-created_at"})
    direction = "DESC" if q.order_by.startswith("-") else "ASC"
    where, params = ["1=1"], []
    for col, val in (("status", q.status), ("origin", q.origin), ("group_id", q.group_id)):
        if val is not None:
            where.append(f"{col}=?")
            params.append(val)
    if q.since_ms is not None:
        where.append("created_at>=?")
        params.append(q.since_ms)
    if q.ids:
        where.append(f"run_id IN ({','.join('?' * len(q.ids))})")
        params.extend(q.ids)
    for hk, hv in q.hyperparams.items():
        where.append("CAST(json_extract(hyperparams_json, ?) AS TEXT)=?")
        params.extend([f'$."{hk}"', hv])

    # Handle cursor pagination with NULL-safe keyset ordering
    if q.cursor:
        if q.cursor.startswith("n:"):  # NULL key cursor
            cid = q.cursor[2:]
            op = "<" if direction == "DESC" else ">"
            where.append(f"{key} IS NULL AND run_id {op} ?")
            params.append(cid)
        else:  # Non-NULL key cursor (format "v:<value>:<run_id>")
            parts = q.cursor.rsplit(":", 1)
            cv_str = parts[0][2:]  # Remove "v:" prefix
            cid = parts[1]
            cv = float(cv_str)
            op = "<" if direction == "DESC" else ">"
            where.append(f"({key} {op} ? OR ({key} = ? AND run_id {op} ?) OR {key} IS NULL)")
            params.extend([cv, cv, cid])

    # Portable NULL ordering: ({key} IS NULL) ASC sorts 0 for non-NULL, 1 for NULL (NULLs last)
    sql = (f"SELECT {','.join(_COLUMNS)} FROM runs WHERE {' AND '.join(where)} "
           f"ORDER BY ({key} IS NULL) ASC, {key} {direction}, run_id {direction} LIMIT ?")
    limit = max(1, min(int(q.limit), 500))
    with _connect() as conn:
        rows = [_row_to_dict(r) for r in conn.execute(sql, [*params, limit + 1])]

    next_cursor = None
    if len(rows) > limit:
        rows = rows[:limit]
        last = rows[-1]
        # Encode cursor: "n:<run_id>" for NULL key, "v:<value>:<run_id>" for non-NULL
        if last[key] is None:
            next_cursor = f"n:{last['run_id']}"
        else:
            next_cursor = f"v:{last[key]}:{last['run_id']}"
    return rows, next_cursor


def group_summary() -> list[dict]:
    with _connect() as conn:
        raw = conn.execute(
            "SELECT group_id, status, COUNT(*), MIN(best_test_loss), MIN(final_loss) "
            "FROM runs WHERE group_id IS NOT NULL GROUP BY group_id, status"
        ).fetchall()
    groups: dict[str, dict] = {}
    for gid, status, count, best_test, best_final in raw:
        g = groups.setdefault(gid, {"group_id": gid, "counts": {},
                                    "best_test_loss": None, "best_final_loss": None})
        g["counts"][status] = count
        for k, v in (("best_test_loss", best_test), ("best_final_loss", best_final)):
            if v is not None and (g[k] is None or v < g[k]):
                g[k] = v
    return sorted(groups.values(), key=lambda g: g["group_id"])


def delete_rows(run_ids: list[str]) -> None:
    if not run_ids:
        return
    with _connect() as conn:
        conn.execute(f"DELETE FROM runs WHERE run_id IN ({','.join('?' * len(run_ids))})", run_ids)


def rebuild_index() -> int:
    root = run_store.runs_root()
    count = 0
    if index_path().exists():
        index_path().unlink()
    for entry in sorted(root.glob("run-*/run.json")):
        run_id = entry.parent.name
        rec = run_store.read_run_record(run_id)
        if rec is None:
            # Corrupted run.json: surface it, don't silently skip (spec: unreadable rows).
            try:
                with _connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO runs (run_id, origin, status, created_at, "
                        "trainer_node_id) VALUES (?, 'human', 'unreadable', 0, '')",
                        (run_id,),
                    )
                count += 1
            except sqlite3.Error:
                logger.warning("could not index unreadable run %s", run_id, exc_info=True)
            continue
        _, series = run_store.load_series(rec.run_id)
        upsert_run(rec, run_store.summarize(series))
        count += 1
    return count


def reconcile_stale_running(timeout_ms: float = 60_000) -> list[str]:
    cutoff = now_ms() - timeout_ms
    with _connect() as conn:
        stale = [r[0] for r in conn.execute(
            "SELECT run_id FROM runs WHERE status IN ('running','queued') "
            "AND (last_heartbeat_at IS NULL OR last_heartbeat_at < ?)", (cutoff,)
        )]
    return _crash_run_ids(stale)


def reconcile_all_active_on_startup() -> list[str]:
    """Mark every ``running``/``queued`` row ``crashed``, regardless of heartbeat age.

    Call this once, at server startup, before serving traffic: nothing can
    legitimately still be executing in a fresh process, so unlike
    ``reconcile_stale_running()`` (which only catches rows whose heartbeat is
    already older than its timeout) this needs no timeout at all to be correct
    here. It closes the gap where a run's heartbeat was still fresh relative to
    the timeout window at the moment the previous process crashed.
    """
    with _connect() as conn:
        active = [r[0] for r in conn.execute(
            "SELECT run_id FROM runs WHERE status IN ('running','queued')"
        )]
    return _crash_run_ids(active)


def _crash_run_ids(run_ids: list[str]) -> list[str]:
    crashed = []
    for run_id in run_ids:
        rec = run_store.read_run_record(run_id)
        if rec is None or rec.status not in ("running", "queued"):
            continue
        rec = rec.model_copy(update={"status": "crashed", "finished_at": now_ms()})
        run_store.write_run_record(rec)
        _, series = run_store.load_series(run_id)
        upsert_run(rec, run_store.summarize(series))
        crashed.append(run_id)
    return crashed


def repair_index_if_needed() -> int | None:
    """Startup self-heal for ``index.db``: rebuild it if it's corrupt, or if its row
    count undercounts the ``run-*/run.json`` directories actually on disk (covers a
    missing file too, since ``_connect()`` creates an empty schema for a fresh path).

    Returns the count from ``rebuild_index()`` if a rebuild happened, else ``None``.
    """
    on_disk = sum(1 for _ in run_store.runs_root().glob("run-*/run.json"))
    try:
        with _connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    except sqlite3.DatabaseError:
        logger.warning("run index corrupt, rebuilding", exc_info=True)
        index_path().unlink(missing_ok=True)
        return rebuild_index()
    if count < on_disk:
        return rebuild_index()
    return None
