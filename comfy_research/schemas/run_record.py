"""RunRecord: persisted metadata for one training run (``data/runs/{run_id}/run.json``)."""
from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from comfy_research.generated.node_manifest import load_node_manifest
from comfy_research.schemas.graph import GraphDocument, Node

RunStatus = Literal[
    "queued", "running", "completed", "failed", "aborted", "paused", "crashed", "unreadable"
]
TERMINAL_STATUSES: frozenset[str] = frozenset(
    {"completed", "failed", "aborted", "paused", "crashed"}
)

# Result/UI payloads the browser stashes into node data; never persisted in run configs.
# Superset mirror of frontend/src/graph/graphFileExportTier.ts strip lists.
RUN_RESULT_DATA_KEYS: frozenset[str] = frozenset(
    {
        "checkpoint_b64", "memoryCheckpoint_b64",
        "lossHistory", "testLossHistory", "regLossHistory",
        "stepTicks", "epochTicks", "observableMetricHistories",
        "lastTrainLoopSeconds", "plotPngBase64", "valueHistory",
        "embeddingHistory", "attentionMapFrames", "previewGrid",
        "histogramPng", "imageGrid", "runSummary", "lastError",
        "lastSweepSummary", "observableEmbeddingHistories",
        "observableAttentionSliceHistories",
    }
)

_HYPERPARAM_EXCLUDED_FIELDS = frozenset({"instanceTitle"})


class RunRecord(BaseModel):
    run_id: str
    schema_version: int = 1
    group_id: str | None = None
    parent_id: str | None = None
    origin: Literal["human", "agent", "sweep"] = "human"
    status: RunStatus = "queued"
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    trainer_node_id: str
    device: str = ""
    trainer_title: str = ""
    error_detail: str = ""
    graph: GraphDocument
    hyperparams: dict[str, Any] = Field(default_factory=dict)


def now_ms() -> float:
    return time.time() * 1000.0


def new_run_id() -> str:
    return "run-" + uuid.uuid4().hex[:12]


def strip_result_data(nodes: list[Node]) -> list[Node]:
    """Copy nodes with result/UI blobs removed from ``data`` (config-only snapshot)."""
    out: list[Node] = []
    for n in nodes:
        data = {k: v for k, v in (n.data or {}).items() if k not in RUN_RESULT_DATA_KEYS}
        out.append(n.model_copy(update={"data": data}, deep=True))
    return out


_field_keys_by_type: dict[str, list[str]] | None = None


def _declared_field_keys(node_type: str) -> list[str]:
    global _field_keys_by_type
    if _field_keys_by_type is None:
        # Built once, lazily: the manifest is ~233KB, and flatten_hyperparams() calls
        # this per node, so re-parsing it per call would make every RunRecord build
        # O(nodes x manifest-size) instead of O(nodes).
        _field_keys_by_type = {
            entry.get("type"): [f["key"] for f in entry.get("fields", [])]
            for entry in load_node_manifest()
        }
    return _field_keys_by_type.get(node_type, [])


def flatten_hyperparams(nodes: list[Node]) -> dict[str, Any]:
    """``{node_id}.{field}`` -> scalar, for manifest-declared fields present in node data."""
    flat: dict[str, Any] = {}
    for n in nodes:
        data = n.data or {}
        for key in _declared_field_keys(n.type.value):
            if key in _HYPERPARAM_EXCLUDED_FIELDS or key not in data:
                continue
            v = data[key]
            if isinstance(v, (bool, int, float, str)):
                flat[f"{n.id}.{key}"] = v
    return flat
