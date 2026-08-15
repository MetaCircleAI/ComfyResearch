from __future__ import annotations

import json

from fastapi.testclient import TestClient

from comfy_research.main import app
from comfy_research.engine.runs import run_index
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request


def test_sweep_inner_runs_captured_with_group(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    base = minimal_cpu_train_request()
    body = {
        "sweep_session_id": "sweep-test-1",
        "trainer_node_id": base["trainer_node_id"],
        "nodes": base["nodes"],
        "edges": base["edges"],
        "axes": [{"node_id": base["trainer_node_id"], "path": "trainingSteps",
                  "values": [2, 3]}],
        "metric": {"kind": "final_train_loss"},
    }
    response = TestClient(app).post("/api/train/sweep", json=body)
    assert response.status_code == 200
    events = [json.loads(l) for l in response.text.splitlines() if l.strip()]
    assert any(e["type"] == "sweep_complete" for e in events)

    rows, _ = run_index.query_runs(RunQuery(group_id="sweep-test-1"))
    assert len(rows) == 2
    assert all(r["origin"] == "sweep" and r["status"] == "completed" for r in rows)
    steps = sorted(r["hyperparams"][f"{base['trainer_node_id']}.trainingSteps"] for r in rows)
    assert steps == [2, 3]
