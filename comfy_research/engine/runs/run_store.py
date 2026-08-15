"""File layer of the run store: ``data/runs/{run_id}/`` is the source of truth."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from comfy_research.schemas.run_record import RunRecord
from comfy_research.schemas.train_request import sanitize_train_ndjson_value

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

SERIES_KEYS = ("loss_history", "test_loss_history", "reg_loss_history",
               "step_ticks", "epoch_ticks")
_RESULT_STRIP_KEYS = frozenset(
    {"checkpoint_b64", "plot_png_base64", "visualization_node_ids",
     "observable_viz_updates", "observable_embedding_histories",
     "observable_attention_slice_histories", "type"}
)


def runs_root() -> Path:
    env = os.environ.get("COMFYRESEARCH_RUNS_DIR", "").strip()
    return Path(env) if env else _REPO_ROOT / "data" / "runs"


def run_dir(run_id: str) -> Path:
    if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
        raise ValueError(f"invalid run_id: {run_id!r}")
    return runs_root() / run_id


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def write_run_record(rec: RunRecord) -> None:
    _atomic_write_json(run_dir(rec.run_id) / "run.json", rec.model_dump(mode="json"))


def read_run_record(run_id: str) -> RunRecord | None:
    path = run_dir(run_id) / "run.json"
    try:
        return RunRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def append_metric_rows(run_id: str, rows: list[dict]) -> None:
    if not rows:
        return
    path = run_dir(run_id) / "metrics.ndjson"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(sanitize_train_ndjson_value(row), separators=(",", ":")) + "\n")


def read_metric_rows(run_id: str) -> list[dict]:
    path = run_dir(run_id) / "metrics.ndjson"
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict] = []
    dropped = 0
    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            dropped = len(lines) - i
            break  # truncated tail from an interrupted append; drop it
    if dropped:
        logger.warning(
            "run %s: dropped %d trailing unparseable line(s) from metrics.ndjson",
            run_id, dropped,
        )
    return rows


def write_results(run_id: str, payload: dict) -> None:
    kept = {k: v for k, v in payload.items() if k not in _RESULT_STRIP_KEYS}
    _atomic_write_json(run_dir(run_id) / "results.json",
                       sanitize_train_ndjson_value(kept))


def read_results(run_id: str) -> dict | None:
    path = run_dir(run_id) / "results.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_series(run_id: str) -> tuple[str, dict]:
    """Authority rule: ``results.json`` if present, else series rebuilt from ``metrics.ndjson``.

    Returns ("results" | "ndjson", series-dict). The single place that decides which
    source wins — the API, index rebuild, and reconciliation must all use it.
    """
    results = read_results(run_id)
    if results is not None:
        return "results", results
    rows = read_metric_rows(run_id)
    return "ndjson", {
        "loss_history": [r.get("loss") for r in rows],
        "test_loss_history": [r["test_loss"] for r in rows if "test_loss" in r],
        "reg_loss_history": [r["reg_loss"] for r in rows if "reg_loss" in r],
        "step_ticks": [r["step"] for r in rows if "step" in r],
        "epoch_ticks": [r["epoch"] for r in rows if "epoch" in r],
    }


class MetricsDeltaTracker:
    """Turn cumulative-history ``metrics`` events into append-only delta rows.

    The trainer re-sends full histories on every emission; appending raw payloads
    would be O(n^2) in storage. Track last-seen length, emit only new indices,
    keep the latest cumulative snapshot for terminal fallback.
    """

    def __init__(self) -> None:
        self._latest: dict[str, Any] = {k: [] for k in SERIES_KEYS}
        self._latest["observable_metric_histories"] = {}
        self._seen = 0

    def extract(self, event: dict) -> list[dict]:
        if event.get("type") != "metrics":
            return []
        for key in SERIES_KEYS:
            v = event.get(key)
            if isinstance(v, list):
                self._latest[key] = list(v)
        obs = event.get("observable_metric_histories")
        if isinstance(obs, dict):
            self._latest["observable_metric_histories"] = {
                str(k): list(v) for k, v in obs.items() if isinstance(v, list)
            }
        loss = self._latest["loss_history"]
        rows: list[dict] = []
        for i in range(self._seen, len(loss)):
            row: dict[str, Any] = {"idx": i, "loss": loss[i]}
            for name, key in (("step", "step_ticks"), ("test_loss", "test_loss_history"),
                              ("reg_loss", "reg_loss_history"), ("epoch", "epoch_ticks")):
                series = self._latest[key]
                if i < len(series):
                    row[name] = series[i]
            obs_row = {
                k: v[i]
                for k, v in self._latest["observable_metric_histories"].items()
                if i < len(v)
            }
            if obs_row:
                row["obs"] = obs_row
            rows.append(row)
        self._seen = len(loss)
        return rows

    def snapshot(self) -> dict:
        return {k: list(v) if isinstance(v, list) else dict(v) for k, v in self._latest.items()}


def summarize(snapshot: dict) -> dict:
    loss = snapshot.get("loss_history") or []
    test = [x for x in (snapshot.get("test_loss_history") or []) if isinstance(x, (int, float))]
    return {
        "final_loss": loss[-1] if loss else None,
        "final_test_loss": test[-1] if test else None,
        "best_test_loss": min(test) if test else None,
        "steps_completed": len(loss),
    }
