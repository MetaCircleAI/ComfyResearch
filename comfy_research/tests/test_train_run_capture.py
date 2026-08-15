# comfy_research/tests/test_train_run_capture.py
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from comfy_research.main import app
from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request


def _events(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_post_train_registers_and_persists_run(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    body = {**minimal_cpu_train_request(), "run_origin": "agent", "run_group_id": "g1"}
    response = TestClient(app).post("/api/train", json=body)
    assert response.status_code == 200
    events = _events(response.text)
    assert events[0]["type"] == "run_registered"
    run_id = events[0]["run_id"]
    assert any(e["type"] == "complete" for e in events)

    rec = run_store.read_run_record(run_id)
    assert rec.status == "completed"
    assert rec.origin == "agent" and rec.group_id == "g1"
    assert rec.graph.nodes  # config snapshot present
    for node in rec.graph.nodes:
        assert "memoryCheckpoint_b64" not in (node.data or {})
    res = run_store.read_results(run_id)
    assert len(res["loss_history"]) == 4 and "checkpoint_b64" not in res
    rows, _ = run_index.query_runs(RunQuery(ids=[run_id]))
    assert rows[0]["status"] == "completed" and rows[0]["hyperparams"]


def test_post_train_default_origin_human(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    response = TestClient(app).post("/api/train", json=minimal_cpu_train_request())
    run_id = _events(response.text)[0]["run_id"]
    assert run_store.read_run_record(run_id).origin == "human"
