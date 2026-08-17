from __future__ import annotations

from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import RunRecord, new_run_id, now_ms
from comfy_research.engine.runs import run_store


def _record(run_id: str) -> RunRecord:
    return RunRecord(
        run_id=run_id, origin="agent", status="running", created_at=now_ms(),
        trainer_node_id="t1", graph=GraphDocument(version=1, nodes=[], edges=[]),
    )


def _metrics_event(n: int) -> dict:
    return {
        "type": "metrics", "step": n,
        "loss_history": [1.0 / (i + 1) for i in range(n)],
        "test_loss_history": [2.0 / (i + 1) for i in range(n)],
        "reg_loss_history": [],
        "step_ticks": list(range(n)),
        "epoch_ticks": [],
        "observable_metric_histories": {"obs1:acc": [float(i) for i in range(n)]},
        "observable_warnings": {},
    }


def test_runs_root_env_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path / "r"))
    assert run_store.runs_root() == tmp_path / "r"


def test_record_roundtrip_and_atomicity(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    rid = new_run_id()
    run_store.write_run_record(_record(rid))
    rec = run_store.read_run_record(rid)
    assert rec is not None and rec.run_id == rid
    assert not list((tmp_path / rid).glob("*.tmp"))
    assert run_store.read_run_record("run-missing00000") is None


def test_delta_tracker_appends_only_new_rows() -> None:
    tracker = run_store.MetricsDeltaTracker()
    rows1 = tracker.extract(_metrics_event(2))
    rows2 = tracker.extract(_metrics_event(5))
    assert len(rows1) == 2 and len(rows2) == 3
    assert rows2[0]["idx"] == 2 and rows2[0]["step"] == 2
    assert rows2[-1]["loss"] == 1.0 / 5
    assert rows2[-1]["obs"]["obs1:acc"] == 4.0
    snap = tracker.snapshot()
    assert len(snap["loss_history"]) == 5


def test_delta_tracker_ignores_non_metrics_events() -> None:
    tracker = run_store.MetricsDeltaTracker()
    assert tracker.extract({"type": "progress", "step": 1, "total": 4}) == []


def test_metrics_ndjson_roundtrip_tolerates_truncated_tail(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    rid = new_run_id()
    run_store.write_run_record(_record(rid))
    run_store.append_metric_rows(rid, [{"idx": 0, "loss": 1.0}, {"idx": 1, "loss": 0.5}])
    path = tmp_path / rid / "metrics.ndjson"
    path.write_text(path.read_text() + '{"idx": 2, "lo', encoding="utf-8")
    rows = run_store.read_metric_rows(rid)
    assert [r["idx"] for r in rows] == [0, 1]


def test_results_sanitized_and_stripped(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    rid = new_run_id()
    run_store.write_run_record(_record(rid))
    run_store.write_results(rid, {
        "loss_history": [1.0, float("nan")],
        "checkpoint_b64": "QUJD",
        "plot_png_base64": "aW1n",
        "observable_embedding_histories": {"a": [1]},
    })
    res = run_store.read_results(rid)
    assert res == {"loss_history": [1.0, None]}


def test_summarize() -> None:
    tracker = run_store.MetricsDeltaTracker()
    tracker.extract(_metrics_event(4))
    s = run_store.summarize(tracker.snapshot())
    assert s["final_loss"] == 0.25
    assert s["best_test_loss"] == 0.5
    assert s["steps_completed"] == 4
