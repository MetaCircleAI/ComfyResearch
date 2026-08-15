# comfy_research/tests/test_run_worker.py
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from comfy_research.engine.runs import run_store
from comfy_research.engine.runs.run_worker import get_worker_pool, reset_worker_pool_for_tests
from comfy_research.schemas.train_request import TrainRequest
from comfy_research.tests.train_test_fixtures import minimal_cpu_train_request


def _wait_terminal(run_id: str, timeout_s: float = 30.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rec = run_store.read_run_record(run_id)
        if rec and rec.status not in ("queued", "running"):
            return rec.status
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} never reached terminal state")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    reset_worker_pool_for_tests()
    yield
    reset_worker_pool_for_tests()


def test_submit_runs_to_completion() -> None:
    body = TrainRequest.model_validate({**minimal_cpu_train_request(), "run_origin": "agent"})
    rec = get_worker_pool().submit(body)
    assert rec.status == "queued" and rec.origin == "agent"
    assert _wait_terminal(rec.run_id) == "completed"
    assert len(run_store.read_results(rec.run_id)["loss_history"]) == 4


def test_submit_invalid_graph_raises_400_and_persists_nothing(tmp_path) -> None:
    body = TrainRequest.model_validate({
        "trainer_node_id": "trainer",
        "nodes": [{"id": "trainer", "type": "trainer",
                   "data": {"trainingSteps": 1, "computeDevice": "cpu"}}],
        "edges": [],
    })
    with pytest.raises(HTTPException) as exc:
        get_worker_pool().submit(body)
    assert exc.value.status_code == 400
    assert not list(tmp_path.glob("run-*"))


def test_idempotency_key_returns_same_run() -> None:
    body = TrainRequest.model_validate(minimal_cpu_train_request())
    a = get_worker_pool().submit(body, idempotency_key="k1")
    b = get_worker_pool().submit(body, idempotency_key="k1")
    assert a.run_id == b.run_id
    _wait_terminal(a.run_id)


def test_concurrent_submits_with_same_idempotency_key_single_flight(tmp_path) -> None:
    pool = get_worker_pool()
    body = TrainRequest.model_validate(minimal_cpu_train_request())
    n = 4
    with ThreadPoolExecutor(max_workers=n) as tpe:
        futures = [tpe.submit(pool.submit, body, "concurrent-key") for _ in range(n)]
        records = [f.result(timeout=30.0) for f in futures]
    run_ids = {rec.run_id for rec in records}
    assert len(run_ids) == 1, f"expected a single run_id, got {run_ids}"
    run_id = next(iter(run_ids))
    assert _wait_terminal(run_id) == "completed"
    assert list(tmp_path.glob("run-*")) == [tmp_path / run_id]


def test_same_trainer_runs_serialize() -> None:
    pool = get_worker_pool()
    body = TrainRequest.model_validate(minimal_cpu_train_request())
    a = pool.submit(body)
    b = pool.submit(body)
    assert _wait_terminal(a.run_id) == "completed"
    assert _wait_terminal(b.run_id) == "completed"


def test_abort_waiting_run_is_scoped_to_that_run() -> None:
    pool = get_worker_pool()
    slow = minimal_cpu_train_request()
    for n in slow["nodes"]:
        if n["id"] == slow["trainer_node_id"]:
            n["data"] = {**n["data"], "trainingSteps": 2000}
    a = pool.submit(TrainRequest.model_validate(slow))
    b = pool.submit(TrainRequest.model_validate(slow))  # waits in FIFO behind a (same trainer)
    assert pool.abort(b.run_id) is True
    # b dies immediately, without any train_control signal that could hit a
    assert run_store.read_run_record(b.run_id).status == "aborted"
    assert run_store.read_run_record(a.run_id).status in ("queued", "running")
    # abort the running run; cooperative signal can land before the training loop
    # registers the trainer, so retry until it takes effect
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        pool.abort(a.run_id)
        rec = run_store.read_run_record(a.run_id)
        if rec.status not in ("queued", "running"):
            break
        time.sleep(0.1)
    assert run_store.read_run_record(a.run_id).status == "aborted"
    assert pool.abort("run-nonexistent0") is False


def _renamed_fixture(suffix: str) -> dict:
    """Same minimal graph under fresh ids, so it counts as a different trainer."""
    req = minimal_cpu_train_request()
    for n in req["nodes"]:
        n["id"] = n["id"] + suffix
    for e in req["edges"]:
        e["id"] = e["id"] + suffix
        e["source"] = e["source"] + suffix
        e["target"] = e["target"] + suffix
    req["trainer_node_id"] = req["trainer_node_id"] + suffix
    return req


def test_different_trainer_not_blocked_by_same_trainer_queue() -> None:
    pool = get_worker_pool()
    slow = minimal_cpu_train_request()
    for n in slow["nodes"]:
        if n["id"] == slow["trainer_node_id"]:
            n["data"] = {**n["data"], "trainingSteps": 2000}
    a = pool.submit(TrainRequest.model_validate(slow))
    b = pool.submit(TrainRequest.model_validate(slow))  # waits in FIFO, occupies no slot
    fast = pool.submit(TrainRequest.model_validate(_renamed_fixture("-x")))
    # with head-of-line blocking, `fast` would be stuck behind b in the 2-slot pool
    assert _wait_terminal(fast.run_id) == "completed"
    for rid in (a.run_id, b.run_id):
        pool.abort(rid)
