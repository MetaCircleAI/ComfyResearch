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
