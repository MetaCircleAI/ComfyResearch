# comfy_research/engine/runs/run_worker.py
"""Server-owned worker pool: async-submitted runs execute detached from any HTTP stream."""
from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from fastapi import HTTPException

from comfy_research.engine.runs.run_writer import RunWriter, build_run_record, capture_events
from comfy_research.engine.runs.trainer_run import (
    iter_trainer_events_from_context,
    prepare_trainer_run,
)
from comfy_research.engine.runs.train_control import request_abort
from comfy_research.engine.runs.ai4science_alias import remap_ai4science_node_types
from comfy_research.schemas.train_request import TrainRequest

logger = logging.getLogger(__name__)

_DEFAULT_SLOTS = 2


def _prefers_remote_gpu(body: TrainRequest) -> bool:
    node = next((n for n in body.nodes if n.id == body.trainer_node_id), None)
    data = getattr(node, "data", None) or {}
    spec = str(data.get("computeDevice", "")).strip().lower()
    return (spec == "cuda" or spec.startswith("cuda:")) and data.get("remoteGpu") is True


class RunWorkerPool:
    def __init__(self, slots: int = _DEFAULT_SLOTS) -> None:
        self._executor = ThreadPoolExecutor(max_workers=slots, thread_name_prefix="run-worker")
        self._lock = threading.Lock()
        self._active: dict[str, str] = {}  # trainer_node_id -> run_id currently executing
        self._waiting: dict[str, deque[str]] = {}  # trainer_node_id -> queued run_ids (FIFO)
        self._writers: dict[str, RunWriter] = {}
        self._idempotency: dict[str, str] = {}
        self._idempotency_inflight: dict[str, threading.Event] = {}
        self._records: dict[str, TrainRequest] = {}

    def submit(self, body: TrainRequest, idempotency_key: str | None = None):
        if _prefers_remote_gpu(body):
            raise HTTPException(status_code=400, detail={
                "code": "remote_not_supported",
                "detail": "Async submit runs locally only; use streaming POST /api/train for remote GPU runs.",
            })
        reserved = False
        if idempotency_key:
            # Single-flight: only the caller that wins the reservation does the
            # prepare/RunWriter work; concurrent same-key callers wait for it and
            # then return its record, instead of each racing to persist their own run.
            while True:
                with self._lock:
                    if idempotency_key in self._idempotency:
                        run_id = self._idempotency[idempotency_key]
                        return self._writers[run_id].record
                    event = self._idempotency_inflight.get(idempotency_key)
                    if event is None:
                        self._idempotency_inflight[idempotency_key] = threading.Event()
                        reserved = True
                        break
                event.wait()  # outside the lock; re-check self._idempotency once released
        try:
            mapped = remap_ai4science_node_types(body.nodes)
            prepare_trainer_run(
                mapped, body.edges, body.trainer_node_id,
                resume=body.resume,
                hessian_oversized_policy=body.hessian_oversized_policy,
                validate_only=True,
            )
            writer = RunWriter(build_run_record(body))
            run_id = writer.record.run_id
            trainer_id = body.trainer_node_id
            submit_now = False
            with self._lock:
                self._writers[run_id] = writer
                self._records[run_id] = body
                if idempotency_key:
                    self._idempotency[idempotency_key] = run_id
                if trainer_id in self._active:
                    # Same trainer already executing: wait in FIFO (no thread blocked),
                    # because the train_control registry is a single slot per trainer id.
                    self._waiting.setdefault(trainer_id, deque()).append(run_id)
                else:
                    self._active[trainer_id] = run_id
                    submit_now = True
            if submit_now:
                self._executor.submit(self._execute, run_id)
            return writer.record
        finally:
            if reserved:
                # Release the reservation (success or failure) so a waiting caller
                # either sees the persisted record or gets to retry itself — a
                # validation failure must not leave a poisoned reservation.
                with self._lock:
                    event = self._idempotency_inflight.pop(idempotency_key, None)
                if event is not None:
                    event.set()

    def _execute(self, run_id: str) -> None:
        with self._lock:
            writer = self._writers.get(run_id)
            body = self._records.get(run_id)
        if writer is None or body is None:
            return
        try:
            if not writer.is_terminal:
                mapped = remap_ai4science_node_types(body.nodes)
                ctx = prepare_trainer_run(
                    mapped, body.edges, body.trainer_node_id,
                    resume=body.resume,
                    hessian_oversized_policy=body.hessian_oversized_policy,
                )
                for _ in capture_events(iter_trainer_events_from_context(ctx), writer):
                    pass
        except HTTPException as exc:
            writer.finalize("failed", error_detail=str(exc.detail))
        except Exception as exc:
            logger.warning("submitted run %s crashed", run_id, exc_info=True)
            writer.finalize("failed", error_detail=f"{type(exc).__name__}: {exc}")
        finally:
            self._dispatch_next(body.trainer_node_id)
            try:
                from comfy_research.engine.runs.run_gc import run_gc_once
                run_gc_once()
            except Exception:
                logger.warning("post-run GC failed", exc_info=True)

    def _dispatch_next(self, trainer_id: str) -> None:
        with self._lock:
            queue = self._waiting.get(trainer_id)
            next_id = None
            while queue:
                candidate = queue.popleft()
                w = self._writers.get(candidate)
                if w is not None and not w.is_terminal:
                    next_id = candidate
                    break
            if next_id is None:
                self._active.pop(trainer_id, None)
                if queue is not None and not queue:
                    self._waiting.pop(trainer_id, None)
                return
            self._active[trainer_id] = next_id
        self._executor.submit(self._execute, next_id)

    def abort(self, run_id: str) -> bool:
        with self._lock:
            writer = self._writers.get(run_id)
            body = self._records.get(run_id)
            if writer is None or body is None or writer.is_terminal:
                return False
            trainer_id = body.trainer_node_id
            queue = self._waiting.get(trainer_id)
            if queue is not None and run_id in queue:
                queue.remove(run_id)  # waiting run: finalize directly, no train_control signal
                writer.finalize("aborted")
                return True
            is_running_here = self._active.get(trainer_id) == run_id
        if not is_running_here:
            return False
        request_abort(trainer_id)  # only when THIS run holds the trainer; cooperative
        return True

    def shutdown(self, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait, cancel_futures=True)


_pool: RunWorkerPool | None = None
_pool_lock = threading.Lock()


def get_worker_pool() -> RunWorkerPool:
    global _pool
    with _pool_lock:
        if _pool is None:
            from comfy_research.engine.runs.run_gc import load_gc_config
            _pool = RunWorkerPool(slots=load_gc_config()["worker_slots"])
        return _pool


def reset_worker_pool_for_tests() -> None:
    global _pool
    with _pool_lock:
        if _pool is not None:
            _pool.shutdown(wait=True)
        _pool = None
