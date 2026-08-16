# comfy_research/tests/test_runs_api.py
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from comfy_research.main import app
from comfy_research.engine.runs import run_index, run_store
from comfy_research.engine.runs.run_worker import reset_worker_pool_for_tests
from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import RunRecord, new_run_id, now_ms
from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    reset_worker_pool_for_tests()
    yield
    reset_worker_pool_for_tests()


def _seed_terminal(status: str = "completed", group: str | None = None) -> str:
    rec = RunRecord(
        run_id=new_run_id(), origin="agent", status=status, created_at=now_ms(),
        finished_at=now_ms(), group_id=group, trainer_node_id="t1",
        graph=GraphDocument(version=1, nodes=[], edges=[]),
        hyperparams={"t1.trainingSteps": 4},
        trainer_title="Seeded Trainer",
    )
    run_store.write_run_record(rec)
    run_store.write_results(rec.run_id, {"loss_history": [1.0, 0.5],
                                         "test_loss_history": [], "step_ticks": [0, 1]})
    run_index.upsert_run(rec, {"final_loss": 0.5, "final_test_loss": None,
                               "best_test_loss": None, "steps_completed": 2})
    return rec.run_id


def _wait_terminal(client: TestClient, run_id: str, timeout_s: float = 30.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        status = client.get(f"/api/runs/{run_id}").json()["status"]
        if status not in ("queued", "running"):
            return status
        time.sleep(0.05)
    raise AssertionError("never terminal")


def test_submit_then_poll_lifecycle() -> None:
    client = TestClient(app)
    resp = client.post("/api/runs", json={**minimal_cpu_train_request(), "run_origin": "agent"})
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    assert _wait_terminal(client, run_id) == "completed"
    metrics = client.get(f"/api/runs/{run_id}/metrics").json()
    assert metrics["source"] == "results"
    assert len(metrics["data"]["loss_history"]) == 4


def test_submit_invalid_graph_400() -> None:
    resp = TestClient(app).post("/api/runs", json={
        "trainer_node_id": "trainer",
        "nodes": [{"id": "trainer", "type": "trainer",
                   "data": {"trainingSteps": 1, "computeDevice": "cpu"}}],
        "edges": [],
    })
    assert resp.status_code == 400


def test_list_filters_and_hyperparam() -> None:
    client = TestClient(app)
    a = _seed_terminal("completed", group="g1")
    _seed_terminal("failed", group="g1")
    body = client.get("/api/runs", params={"status": "completed"}).json()
    assert [r["run_id"] for r in body["runs"]] == [a]
    assert body["runs"][0]["trainer_title"] == "Seeded Trainer"
    body = client.get("/api/runs", params={"hyperparam.t1.trainingSteps": "4"}).json()
    assert len(body["runs"]) == 2
    groups = client.get("/api/runs/groups").json()["groups"]
    assert groups[0]["group_id"] == "g1" and groups[0]["counts"]["failed"] == 1


def test_get_missing_run_404_with_code() -> None:
    resp = TestClient(app).get("/api/runs/run-doesnotexist")
    assert resp.status_code == 404
    assert resp.json()["detail"]["code"] == "run_not_found"


def test_malformed_query_params_return_structured_400() -> None:
    client = TestClient(app)
    resp = client.get("/api/runs", params={"limit": "abc"})
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_query_param"

    resp = client.get("/api/runs", params={"since": "xyz"})
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_query_param"

    resp = client.delete("/api/runs", params={"since": "xyz"})
    assert resp.status_code == 400


def test_delete_guards() -> None:
    client = TestClient(app)
    rid = _seed_terminal("completed")
    assert client.delete("/api/runs").status_code == 400
    running = RunRecord(
        run_id=new_run_id(), origin="agent", status="running", created_at=now_ms(),
        trainer_node_id="t1", graph=GraphDocument(version=1, nodes=[], edges=[]),
    )
    run_store.write_run_record(running)
    run_index.upsert_run(running)
    run_index.touch_heartbeat(running.run_id, now_ms())
    assert client.delete(f"/api/runs/{running.run_id}").status_code == 409
    assert client.delete(f"/api/runs/{rid}").status_code == 200
    assert run_store.read_run_record(rid) is None
    resp = client.delete("/api/runs", params={"status": "failed"})
    assert resp.status_code == 200 and resp.json()["deleted"] == 0


def test_bulk_delete_by_group() -> None:
    client = TestClient(app)
    _seed_terminal("completed", group="g2")
    _seed_terminal("aborted", group="g2")
    resp = client.delete("/api/runs", params={"group_id": "g2"})
    assert resp.json()["deleted"] == 2


def test_path_traversal_shaped_run_id_never_500s() -> None:
    client = TestClient(app)
    # Percent-encoded "../x": must never surface an unstructured 500, however the
    # router ends up matching (or failing to match, i.e. 404) the encoded segment.
    for path in ("/api/runs/..%2Fx", "/api/runs/..%2Fx/metrics"):
        resp = client.get(path)
        assert resp.status_code in (400, 404), (path, resp.status_code, resp.text)
        if resp.status_code == 400:
            assert resp.json()["detail"]["code"] == "invalid_run_id"
    resp = client.post("/api/runs/..%2Fx/abort")
    assert resp.status_code in (400, 404, 405), resp.text
    if resp.status_code == 400:
        assert resp.json()["detail"]["code"] == "invalid_run_id"


def test_malformed_run_id_path_param_returns_400_not_500() -> None:
    client = TestClient(app)
    # Backslash survives routing as a single path segment (unlike "/"), so this
    # reliably reaches the handler and exercises _validate_run_id directly.
    resp = client.get("/api/runs/..\\escape")
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_run_id"

    resp = client.get("/api/runs/.hidden")
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_run_id"

    resp = client.post("/api/runs/..\\escape/abort")
    assert resp.status_code in (400, 404), resp.text
    if resp.status_code == 400:
        assert resp.json()["detail"]["code"] == "invalid_run_id"

    resp = client.delete("/api/runs/..\\escape")
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_run_id"

    resp = client.get("/api/runs/..\\escape/metrics")
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_run_id"


def test_malformed_cursor_returns_structured_400_not_500() -> None:
    client = TestClient(app)
    resp = client.get("/api/runs", params={"cursor": "not-a-real-cursor"})
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_cursor"

    resp = client.get("/api/runs", params={"cursor": "v:not-a-number:run-abc"})
    assert resp.status_code == 400
    assert resp.json()["detail"]["code"] == "invalid_cursor"
