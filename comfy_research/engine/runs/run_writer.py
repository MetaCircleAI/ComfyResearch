"""RunWriter: persist one training run's lifecycle from its NDJSON event stream."""
from __future__ import annotations

import logging
from typing import Any, Iterator

from comfy_research.engine.runs import run_index, run_store
from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import (
    RunRecord,
    TERMINAL_STATUSES,
    flatten_hyperparams,
    new_run_id,
    now_ms,
    strip_result_data,
)
from comfy_research.schemas.train_request import TrainRequest

logger = logging.getLogger(__name__)

_HEARTBEAT_MIN_INTERVAL_MS = 1000.0
_TERMINAL_EVENT_STATUS = {"complete": "completed", "aborted": "aborted",
                          "paused": "paused", "error": "failed"}


class RunWriter:
    def __init__(self, record: RunRecord) -> None:
        self._record = record
        self._tracker = run_store.MetricsDeltaTracker()
        self._last_heartbeat = 0.0
        run_store.write_run_record(record)
        run_index.upsert_run(record)

    @property
    def record(self) -> RunRecord:
        return self._record

    @property
    def is_terminal(self) -> bool:
        return self._record.status in TERMINAL_STATUSES

    def _update(self, **changes: Any) -> None:
        self._record = self._record.model_copy(update=changes)
        run_store.write_run_record(self._record)

    def mark_running(self) -> None:
        if self._record.status == "queued":
            self._update(status="running", started_at=now_ms())
            run_index.upsert_run(self._record)

    def on_event(self, event: dict) -> None:
        if self.is_terminal:
            return
        etype = str(event.get("type", ""))
        rows = self._tracker.extract(event)
        if rows:
            try:
                run_store.append_metric_rows(self._record.run_id, rows)
            except OSError:
                logger.warning("metric append failed for %s", self._record.run_id, exc_info=True)
        now = now_ms()
        if now - self._last_heartbeat >= _HEARTBEAT_MIN_INTERVAL_MS:
            run_index.touch_heartbeat(self._record.run_id, now)
            self._last_heartbeat = now
        status = _TERMINAL_EVENT_STATUS.get(etype)
        if status is None:
            return
        if etype in ("complete", "paused"):
            run_store.write_results(self._record.run_id, dict(event))
        else:
            run_store.write_results(self._record.run_id, self._tracker.snapshot())
        detail = str(event.get("detail", "")) if etype == "error" else ""
        self.finalize(status, error_detail=detail)

    def finalize(self, status: str, error_detail: str = "") -> None:
        if self.is_terminal:
            return
        self._update(status=status, finished_at=now_ms(), error_detail=error_detail)
        snap = run_store.read_results(self._record.run_id) or self._tracker.snapshot()
        run_index.upsert_run(self._record, run_store.summarize(snap))

    def finalize_disconnect(self) -> None:
        if not self.is_terminal:
            run_store.write_results(self._record.run_id, self._tracker.snapshot())
            self.finalize("aborted")


def build_run_record(
    body: TrainRequest,
    *,
    origin: str | None = None,
    group_id: str | None = None,
    status: str = "queued",
) -> RunRecord:
    nodes = strip_result_data(body.nodes)
    trainer = next((n for n in body.nodes if n.id == body.trainer_node_id), None)
    device = str((trainer.data or {}).get("computeDevice", "")) if trainer else ""
    raw_title = (trainer.data or {}).get("instanceTitle") if trainer else None
    trainer_title = raw_title.strip() if isinstance(raw_title, str) else ""
    return RunRecord(
        run_id=new_run_id(),
        origin=origin or body.run_origin,
        group_id=group_id if group_id is not None else body.run_group_id,
        parent_id=body.run_parent_id,
        status=status,
        created_at=now_ms(),
        trainer_node_id=body.trainer_node_id,
        device=device,
        trainer_title=trainer_title,
        graph=GraphDocument(version=1, nodes=nodes, edges=body.edges),
        hyperparams=flatten_hyperparams(body.nodes),
    )


def capture_events(events: Iterator[dict], writer: RunWriter) -> Iterator[dict]:
    """Tee events into the writer; disconnect (generator close) finalizes as aborted."""
    writer.mark_running()
    try:
        for event in events:
            try:
                writer.on_event(event)
            except Exception:
                logger.warning("run capture failed for %s", writer.record.run_id, exc_info=True)
            yield event
    finally:
        writer.finalize_disconnect()
