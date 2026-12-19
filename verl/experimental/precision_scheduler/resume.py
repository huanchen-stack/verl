"""Rewind an online Tail-W4 run directory to its last checkpoint so the run can resume after preemption.

The watcher rebuilds its state by replaying the run's own artefacts (request-lifetime traces and the
switch-cohort JSONL), so resuming at checkpoint ``k`` only needs those artefacts cut back to exactly the
first ``k`` rollouts:

* every ``traces/request_lifetimes_*.jsonl``: keep the first ``k * batch`` start rows and the finish
  rows of those requests (the rollout that was interrupted leaves starts without finishes, which would
  misalign the watcher's groups of ``batch`` starts);
* the switch-cohort JSONL: keep cohorts with ``rollout_index <= k`` (the restarted vLLM engine continues
  at ``k + 1`` through ``VLLM_DUAL_PRECISION_ROLLOUT_INDEX_START=k``);
* ``online_ema_state.json`` and ``policy.json`` are removed: the watcher rewrites revision ``k`` on start.
* ``metrics/*.jsonl`` keep rows with ``step <= k`` (the steps after it are trained again);
* ``online_ema_history.jsonl`` keeps rows with ``completed_steps <= k``; the removed rows are saved
  next to it with the suffix ``.rewound`` so nothing is lost.

The originals of every rewritten file are kept with the suffix ``.pre_resume<k>``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .traces import read_jsonl


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    tmp.replace(path)


def _backup(path: Path, step: int) -> None:
    backup = path.with_name(f"{path.name}.pre_resume{step}")
    if not backup.exists():
        shutil.copy2(path, backup)


def truncate_trace(rows: list[dict[str, Any]], keep_starts: int) -> list[dict[str, Any]]:
    kept_ids: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in rows:
        rid = str(row.get("request_id", ""))
        if row.get("event") == "start":
            if len(kept_ids) < keep_starts:
                kept_ids.add(rid)
                out.append(row)
        elif rid in kept_ids:
            out.append(row)
    return out


def rewind_run(run_dir: Path, step: int, batch: int, cohort_name: str = "switch_observations.jsonl") -> dict[str, Any]:
    run_dir = Path(run_dir)
    report: dict[str, Any] = {"step": step, "batch": batch, "traces": {}}
    for trace in sorted((run_dir / "traces").glob("request_lifetimes_*.jsonl")):
        rows = read_jsonl(trace)
        kept = truncate_trace(rows, step * batch)
        starts = sum(1 for r in kept if r.get("event") == "start")
        finishes = sum(1 for r in kept if r.get("event") == "finish")
        if starts < step * batch or finishes < starts:
            raise RuntimeError(f"{trace}: only {starts} starts / {finishes} finishes for {step} rollouts of {batch}")
        _backup(trace, step)
        _write_jsonl(trace, kept)
        report["traces"][trace.name] = {"before": len(rows), "after": len(kept)}
    cohorts = run_dir / cohort_name
    if cohorts.exists():
        rows = read_jsonl(cohorts)
        kept = [r for r in rows if r.get("event") != "switch_cohort" or int(r.get("rollout_index", 0)) <= step]
        _backup(cohorts, step)
        _write_jsonl(cohorts, kept)
        report["cohorts"] = {"before": len(rows), "after": len(kept)}
    history = run_dir / "online_ema_history.jsonl"
    if history.exists():
        rows = read_jsonl(history)
        kept = [r for r in rows if int(r.get("completed_steps", 0)) <= step]
        dropped = [r for r in rows if int(r.get("completed_steps", 0)) > step]
        if dropped:
            with history.with_name(history.name + ".rewound").open("a") as stream:
                for row in dropped:
                    stream.write(json.dumps(row) + "\n")
        _write_jsonl(history, kept)
        report["history"] = {"before": len(rows), "after": len(kept)}
    for metrics in sorted((run_dir / "metrics").glob("*.jsonl")):
        rows = read_jsonl(metrics)
        kept = [r for r in rows if not isinstance(r.get("step"), int) or r["step"] <= step]
        if len(kept) != len(rows):
            _backup(metrics, step)
            _write_jsonl(metrics, kept)
        report.setdefault("metrics", {})[metrics.name] = {"before": len(rows), "after": len(kept)}
    for name in ("online_ema_state.json", "policy.json"):
        path = run_dir / name
        if path.exists():
            _backup(path, step)
            path.unlink()
    return report
