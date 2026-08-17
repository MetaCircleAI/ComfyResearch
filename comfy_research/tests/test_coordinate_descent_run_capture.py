from __future__ import annotations

import json

from fastapi.testclient import TestClient

from comfy_research.main import app
from comfy_research.engine.runs import run_index
from comfy_research.engine.runs.run_index import RunQuery
from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request


def test_coordinate_descent_inner_runs_captured_with_group(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    base = minimal_cpu_train_request()
    body = {
        "trainer_node_id": base["trainer_node_id"],
        "nodes": base["nodes"],
        "edges": base["edges"],
        "axes": [{"node_id": base["trainer_node_id"], "path": "trainingSteps",
                  "values": [2, 3]}],
        "target_step_ticks": [0, 1],
        "target_loss_history": [1.0, 0.5],
        "session_id": "coordinate-descent-test-1",
        "max_rounds": 1,
    }
    response = TestClient(app).post("/api/train/coordinate-descent", json=body)
    assert response.status_code == 200
    events = [json.loads(l) for l in response.text.splitlines() if l.strip()]
    assert any(e["type"] == "tuning_started" for e in events)
    assert any(e["type"] == "baseline_evaluated" for e in events)
    assert any(e["type"] == "candidate_evaluated" for e in events)
    assert any(e["type"] == "tuning_complete" for e in events)
    assert not any(e["type"] == "error" for e in events)

    rows, _ = run_index.query_runs(RunQuery(group_id="coordinate-descent-test-1"))
    # One baseline evaluation (unmodified graph, trainingSteps=3) plus one candidate
    # evaluation per axis value (single axis, values [2, 3], one round).
    assert len(rows) == 3
    assert all(r["origin"] == "sweep" and r["status"] == "completed" for r in rows)
    steps = sorted(
        r["hyperparams"][f"{base['trainer_node_id']}.trainingSteps"] for r in rows
    )
    assert steps == [2, 3, 3]
