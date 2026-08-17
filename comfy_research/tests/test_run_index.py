from __future__ import annotations

from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import RunRecord, new_run_id, now_ms
from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_index import RunQuery


def _record(status: str = "running", origin: str = "agent",
            group: str | None = None, lr: float = 0.01) -> RunRecord:
    return RunRecord(
        run_id=new_run_id(), origin=origin, status=status, created_at=now_ms(),
        group_id=group, trainer_node_id="t1",
        graph=GraphDocument(version=1, nodes=[], edges=[]),
        hyperparams={"opt1.lr": lr},
    )


def _seed(monkeypatch, tmp_path):
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))


def test_upsert_and_query_filters(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a = _record(status="completed", lr=0.01)
    b = _record(status="failed", lr=0.1)
    for r in (a, b):
        run_store.write_run_record(r)
        run_index.upsert_run(r)
    rows, cursor = run_index.query_runs(RunQuery(status="completed"))
    assert [r["run_id"] for r in rows] == [a.run_id]
    assert cursor is None
    rows, _ = run_index.query_runs(RunQuery(hyperparams={"opt1.lr": "0.1"}))
    assert [r["run_id"] for r in rows] == [b.run_id]
    rows, _ = run_index.query_runs(RunQuery(ids=[a.run_id]))
    assert rows[0]["hyperparams"] == {"opt1.lr": 0.01}


def test_cursor_pagination(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    made = []
    for _ in range(5):
        r = _record(status="completed")
        run_store.write_run_record(r)
        run_index.upsert_run(r)
        made.append(r.run_id)
    page1, cur1 = run_index.query_runs(RunQuery(limit=2))
    page2, cur2 = run_index.query_runs(RunQuery(limit=2, cursor=cur1))
    page3, cur3 = run_index.query_runs(RunQuery(limit=2, cursor=cur2))
    ids = [r["run_id"] for r in page1 + page2 + page3]
    assert sorted(ids) == sorted(made) and len(ids) == 5
    assert cur3 is None


def test_summary_columns_and_order_by(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a, b = _record(status="completed"), _record(status="completed")
    for r, loss in ((a, 0.5), (b, 0.1)):
        run_store.write_run_record(r)
        run_index.upsert_run(r, summary={"final_loss": loss, "final_test_loss": None,
                                         "best_test_loss": None, "steps_completed": 3})
    rows, _ = run_index.query_runs(RunQuery(order_by="final_loss"))
    assert [r["run_id"] for r in rows] == [b.run_id, a.run_id]
    assert rows[0]["final_loss"] == 0.1 and rows[0]["steps_completed"] == 3


def test_rebuild_surfaces_unreadable_run(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    good = _record(status="completed")
    run_store.write_run_record(good)
    run_index.upsert_run(good)
    bad_dir = tmp_path / "run-corrupted0001"
    bad_dir.mkdir()
    (bad_dir / "run.json").write_text("{not json", encoding="utf-8")
    assert run_index.rebuild_index() == 2
    rows, _ = run_index.query_runs(RunQuery(status="unreadable"))
    assert [r["run_id"] for r in rows] == ["run-corrupted0001"]


def test_rebuild_from_files(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    recs = [_record(status="completed") for _ in range(3)]
    for r in recs:
        run_store.write_run_record(r)
        run_index.upsert_run(r)
    before, _ = run_index.query_runs(RunQuery())
    run_index.index_path().unlink()
    assert run_index.rebuild_index() == 3
    after, _ = run_index.query_runs(RunQuery())
    assert {r["run_id"] for r in after} == {r["run_id"] for r in before}


def test_reconcile_stale_running(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    stale = _record(status="running")
    run_store.write_run_record(stale)
    run_index.upsert_run(stale)
    run_index.touch_heartbeat(stale.run_id, now_ms() - 120_000)
    fresh = _record(status="running")
    run_store.write_run_record(fresh)
    run_index.upsert_run(fresh)
    run_index.touch_heartbeat(fresh.run_id, now_ms())

    crashed = run_index.reconcile_stale_running(timeout_ms=60_000)
    assert crashed == [stale.run_id]
    assert run_store.read_run_record(stale.run_id).status == "crashed"
    rows, _ = run_index.query_runs(RunQuery(ids=[fresh.run_id]))
    assert rows[0]["status"] == "running"


def test_reconcile_all_active_on_startup_ignores_heartbeat_age(tmp_path, monkeypatch) -> None:
    """A crash where the heartbeat was <60s old must still be reconciled at startup:
    reconcile_stale_running()'s default timeout would miss it (regression coverage for
    that gap), reconcile_all_active_on_startup() must not."""
    _seed(monkeypatch, tmp_path)
    running_fresh_heartbeat = _record(status="running")
    run_store.write_run_record(running_fresh_heartbeat)
    run_index.upsert_run(running_fresh_heartbeat)
    run_index.touch_heartbeat(running_fresh_heartbeat.run_id, now_ms())  # 0s old

    queued_no_heartbeat = _record(status="queued")
    run_store.write_run_record(queued_no_heartbeat)
    run_index.upsert_run(queued_no_heartbeat)

    already_done = _record(status="completed")
    run_store.write_run_record(already_done)
    run_index.upsert_run(already_done)

    # The default-timeout path would NOT catch the fresh-heartbeat run: this is the bug
    # reconcile_all_active_on_startup() exists to close.
    assert run_index.reconcile_stale_running() == []

    crashed = run_index.reconcile_all_active_on_startup()
    assert set(crashed) == {running_fresh_heartbeat.run_id, queued_no_heartbeat.run_id}
    assert run_store.read_run_record(running_fresh_heartbeat.run_id).status == "crashed"
    assert run_store.read_run_record(queued_no_heartbeat.run_id).status == "crashed"
    assert run_store.read_run_record(already_done.run_id).status == "completed"


def test_repair_index_if_needed_rebuilds_after_index_deleted(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a = _record(status="completed")
    b = _record(status="completed")
    for r in (a, b):
        run_store.write_run_record(r)
        run_index.upsert_run(r)

    run_index.index_path().unlink()
    count = run_index.repair_index_if_needed()

    assert count == 2
    rows, _ = run_index.query_runs(RunQuery())
    assert {r["run_id"] for r in rows} == {a.run_id, b.run_id}


def test_repair_index_if_needed_rebuilds_corrupt_index(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a = _record(status="completed")
    run_store.write_run_record(a)
    run_index.upsert_run(a)

    # A leftover WAL/SHM sidecar from the healthy connection above would let sqlite
    # transparently recover past a corrupted main file, masking the case this guards;
    # drop them too so the corruption is actually unrecoverable, the way a truncated or
    # hand-copied single index.db file would be in production.
    for suffix in ("", "-wal", "-shm"):
        path = run_index.index_path().with_name(run_index.index_path().name + suffix)
        path.unlink(missing_ok=True)
    run_index.index_path().write_bytes(b"not a sqlite file at all")
    count = run_index.repair_index_if_needed()

    assert count == 1
    rows, _ = run_index.query_runs(RunQuery())
    assert [r["run_id"] for r in rows] == [a.run_id]


def test_repair_index_if_needed_is_a_noop_when_index_is_current(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a = _record(status="completed")
    run_store.write_run_record(a)
    run_index.upsert_run(a)

    assert run_index.repair_index_if_needed() is None


def test_group_summary_and_delete(tmp_path, monkeypatch) -> None:
    _seed(monkeypatch, tmp_path)
    a = _record(status="completed", group="g1")
    b = _record(status="failed", group="g1")
    for r in (a, b):
        run_store.write_run_record(r)
        run_index.upsert_run(r)
    groups = run_index.group_summary()
    g1 = next(g for g in groups if g["group_id"] == "g1")
    assert g1["counts"] == {"completed": 1, "failed": 1}
    run_index.delete_rows([a.run_id, b.run_id])
    rows, _ = run_index.query_runs(RunQuery(group_id="g1"))
    assert rows == []


def test_cursor_pagination_with_nulls(tmp_path, monkeypatch) -> None:
    """Test cursor pagination with NULL values in order-by column.

    Regression test for crash when cursor ends on row with NULL order key.
    Ensures no dropped or duplicated rows across pages.
    """
    _seed(monkeypatch, tmp_path)
    # Create 3 runs with NULL final_loss and 2 with values
    null_runs = []
    for _ in range(3):
        r = _record(status="completed")
        run_store.write_run_record(r)
        run_index.upsert_run(r, summary={"final_loss": None, "final_test_loss": None,
                                        "best_test_loss": None, "steps_completed": 0})
        null_runs.append(r.run_id)

    value_runs = []
    for i, loss in enumerate([0.5, 0.1]):
        r = _record(status="completed")
        run_store.write_run_record(r)
        run_index.upsert_run(r, summary={"final_loss": loss, "final_test_loss": None,
                                        "best_test_loss": None, "steps_completed": 1})
        value_runs.append(r.run_id)

    all_runs = value_runs + null_runs

    # Query with order_by final_loss (descending), paginate with limit=2
    page1, cur1 = run_index.query_runs(RunQuery(order_by="-final_loss", limit=2))
    page2, cur2 = run_index.query_runs(RunQuery(order_by="-final_loss", limit=2, cursor=cur1))
    page3, cur3 = run_index.query_runs(RunQuery(order_by="-final_loss", limit=2, cursor=cur2))

    # Collect all pages
    pages = [page1, page2, page3]
    all_pages = []
    for p in pages:
        all_pages.extend([r["run_id"] for r in p])

    # Assertions
    assert len(all_pages) == 5, f"Expected 5 rows, got {len(all_pages)}"
    assert sorted(all_pages) == sorted(all_runs), f"Mismatch in collected rows"
    assert len(set(all_pages)) == len(all_pages), "Duplicate rows found across pages"

    # Verify NULL rows come after non-NULL ones (DESC sort means high to low, NULLs last)
    flat_rows = page1 + page2 + page3
    non_null_indices = [i for i, r in enumerate(flat_rows) if r["final_loss"] is not None]
    null_indices = [i for i, r in enumerate(flat_rows) if r["final_loss"] is None]

    if non_null_indices and null_indices:
        assert max(non_null_indices) < min(null_indices), \
            "NULL rows should come after non-NULL rows (NULLS LAST)"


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
