from __future__ import annotations

from comfy_research.engine.runs import run_gc, run_index, run_store
from comfy_research.schemas.graph import GraphDocument
from comfy_research.schemas.run_record import RunRecord, new_run_id, now_ms


def _seed(status: str, origin: str, finished_ms_ago: float) -> str:
    rec = RunRecord(
        run_id=new_run_id(), origin=origin, status=status,
        created_at=now_ms() - finished_ms_ago - 1000,
        finished_at=(now_ms() - finished_ms_ago) if status != "running" else None,
        trainer_node_id="t1", graph=GraphDocument(version=1, nodes=[], edges=[]),
    )
    run_store.write_run_record(rec)
    run_index.upsert_run(rec)
    return rec.run_id


def test_gc_prunes_only_old_terminal_agent_runs(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text('{"max_runs_agent": 2}', encoding="utf-8")
    hour = 3_600_000.0
    keep_human = _seed("completed", "human", 10 * hour)
    keep_recent = _seed("completed", "agent", 0.0)      # inside grace period
    keep_running = _seed("running", "agent", 5 * hour)
    newest = _seed("completed", "agent", 1 * hour)
    older = _seed("completed", "agent", 2 * hour)
    oldest = _seed("completed", "agent", 3 * hour)

    pruned = run_gc.run_gc_once()
    # agent rows newest-first by created_at: [keep_recent, newest, older, oldest, keep_running];
    # cap 2 keeps [keep_recent, newest]; over-cap = [older, oldest, keep_running], of which
    # only terminal runs past the 10-minute grace period are prunable.
    assert set(pruned) == {older, oldest}
    for rid in (keep_human, keep_recent, keep_running, newest):
        assert run_store.read_run_record(rid) is not None
    for rid in pruned:
        assert run_store.read_run_record(rid) is None


def test_gc_default_config_noop_under_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    _seed("completed", "agent", 3_600_000.0)
    assert run_gc.run_gc_once() == []


def test_gc_prunes_only_old_terminal_sweep_runs(tmp_path, monkeypatch) -> None:
    """Sweep origin gets the same cap/grace/terminal treatment as agent origin
    (sweeps are the highest-volume producer, one run per evaluated point)."""
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    (tmp_path / "config.json").write_text('{"max_runs_sweep": 2}', encoding="utf-8")
    hour = 3_600_000.0
    keep_human = _seed("completed", "human", 10 * hour)
    keep_agent = _seed("completed", "agent", 10 * hour)  # unaffected by the sweep cap
    keep_recent = _seed("completed", "sweep", 0.0)  # inside grace period
    keep_running = _seed("running", "sweep", 5 * hour)
    newest = _seed("completed", "sweep", 1 * hour)
    older = _seed("completed", "sweep", 2 * hour)
    oldest = _seed("completed", "sweep", 3 * hour)

    pruned = run_gc.run_gc_once()
    assert set(pruned) == {older, oldest}
    for rid in (keep_human, keep_agent, keep_recent, keep_running, newest):
        assert run_store.read_run_record(rid) is not None
    for rid in pruned:
        assert run_store.read_run_record(rid) is None


def test_gc_sweep_default_config_noop_under_cap(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("COMFYRESEARCH_RUNS_DIR", str(tmp_path))
    _seed("completed", "sweep", 3_600_000.0)
    assert run_gc.run_gc_once() == []
