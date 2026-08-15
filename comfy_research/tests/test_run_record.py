from __future__ import annotations

from comfy_research.schemas.graph import Edge, GraphDocument, Node
from comfy_research.schemas.run_record import (
    RUN_RESULT_DATA_KEYS,
    RunRecord,
    flatten_hyperparams,
    new_run_id,
    now_ms,
    strip_result_data,
)


def _trainer_node() -> Node:
    return Node(
        id="t1",
        type="trainer",
        data={
            "trainingSteps": 4,
            "computeDevice": "cpu",
            "instanceTitle": "Trainer",
            "lossHistory": [1.0, 0.5],
            "memoryCheckpoint_b64": "QUJD",
            "plotPngBase64": "aW1n",
        },
    )


def test_new_run_id_prefix_and_uniqueness() -> None:
    a, b = new_run_id(), new_run_id()
    assert a.startswith("run-") and len(a) == 16
    assert a != b


def test_strip_result_data_removes_blobs_keeps_config() -> None:
    stripped = strip_result_data([_trainer_node()])
    data = stripped[0].data
    assert data["trainingSteps"] == 4
    assert data["instanceTitle"] == "Trainer"
    assert "lossHistory" not in data
    assert "memoryCheckpoint_b64" not in data
    assert "plotPngBase64" not in data
    # original untouched
    assert "lossHistory" in _trainer_node().data


def test_result_keys_cover_known_blobs() -> None:
    for key in ("checkpoint_b64", "memoryCheckpoint_b64", "plotPngBase64",
                "lossHistory", "testLossHistory", "regLossHistory", "stepTicks",
                "observableMetricHistories", "embeddingHistory",
                "attentionMapFrames", "valueHistory", "runSummary", "lastError"):
        assert key in RUN_RESULT_DATA_KEYS


def test_flatten_hyperparams_declared_scalars_only() -> None:
    flat = flatten_hyperparams([_trainer_node()])
    assert flat["t1.trainingSteps"] == 4
    assert flat["t1.computeDevice"] == "cpu"
    assert "t1.lossHistory" not in flat  # not a declared field
    assert "t1.instanceTitle" not in flat  # declared but excluded as label


def test_run_record_roundtrip() -> None:
    rec = RunRecord(
        run_id=new_run_id(),
        origin="agent",
        status="queued",
        created_at=now_ms(),
        trainer_node_id="t1",
        graph=GraphDocument(version=1, nodes=strip_result_data([_trainer_node()]), edges=[]),
        hyperparams=flatten_hyperparams([_trainer_node()]),
    )
    again = RunRecord.model_validate(rec.model_dump(mode="json"))
    assert again.run_id == rec.run_id
    assert again.schema_version == 1
    assert again.group_id is None and again.finished_at is None
