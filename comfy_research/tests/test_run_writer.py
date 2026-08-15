from __future__ import annotations

from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import RunRecord, new_run_id, now_ms
from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.engine.runs.run_writer import RunWriter, capture_events


def _writer(monkeypatch, tmp_path) -> RunWriter:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    return RunWriter(RunRecord(
        run_id=new_run_id(), origin="agent", status="queued", created_at=now_ms(),
        trainer_node_id="t1", graph=GraphDocument(version=1, nodes=[], edges=[]),
    ))


def _events() -> list[dict]:
    return [
        {"type": "progress", "step": 0, "total": 2},
        {"type": "metrics", "step": 2, "loss_history": [1.0, 0.5],
         "test_loss_history": [], "reg_loss_history": [], "step_ticks": [0, 1],
         "epoch_ticks": [], "observable_metric_histories": {}, "observable_warnings": {}},
        {"type": "complete", "checkpoint_b64": "QUJD", "plot_png_base64": "aW1n",
         "loss_history": [1.0, 0.5, 0.25], "test_loss_history": [],
         "reg_loss_history": [], "step_ticks": [0, 1, 2], "epoch_ticks": [],
         "observable_viz_updates": [], "observable_metric_histories": {},
         "observable_embedding_histories": {}, "observable_attention_slice_histories": {},
         "observable_warnings": {}, "train_loop_seconds": 0.1,
         "visualization_node_ids": []},
    ]


def test_complete_flow(monkeypatch, tmp_path) -> None:
    w = _writer(monkeypatch, tmp_path)
    seen = list(capture_events(iter(_events()), w))
    assert [e["type"] for e in seen] == ["progress", "metrics", "complete"]
    rec = run_store.read_run_record(w.record.run_id)
    assert rec.status == "completed" and rec.started_at and rec.finished_at
    res = run_store.read_results(rec.run_id)
    assert res["loss_history"] == [1.0, 0.5, 0.25]
    assert "checkpoint_b64" not in res and "plot_png_base64" not in res
    rows, _ = run_index.query_runs(RunQuery(ids=[rec.run_id]))
    assert rows[0]["status"] == "completed" and rows[0]["final_loss"] == 0.25
    assert len(run_store.read_metric_rows(rec.run_id)) == 2


def test_disconnect_mid_stream_finalizes_aborted(monkeypatch, tmp_path) -> None:
    w = _writer(monkeypatch, tmp_path)
    gen = capture_events(iter(_events()), w)
    next(gen)
    next(gen)  # consumed progress + metrics, then client goes away
    gen.close()
    rec = run_store.read_run_record(w.record.run_id)
    assert rec.status == "aborted"
    assert run_store.read_results(rec.run_id)["loss_history"] == [1.0, 0.5]


def test_error_event_finalizes_failed(monkeypatch, tmp_path) -> None:
    w = _writer(monkeypatch, tmp_path)
    list(capture_events(iter([{"type": "error", "detail": "boom"}]), w))
    rec = run_store.read_run_record(w.record.run_id)
    assert rec.status == "failed" and rec.error_detail == "boom"


def test_finalize_idempotent(monkeypatch, tmp_path) -> None:
    w = _writer(monkeypatch, tmp_path)
    list(capture_events(iter(_events()), w))
    w.finalize_disconnect()  # no-op after completed
    assert run_store.read_run_record(w.record.run_id).status == "completed"
