#!/usr/bin/env python
"""prediction_error_sim.py -- offline sensitivity of Tail-W4 to response-length prediction errors.

Rebuttal item 4 (reviewer FnYH W1/Q1).  No GPU: the scheduler's own global search
(``policy_builder.build_decisions``) builds a policy from *predicted* length distributions, and a
Monte-Carlo rollout simulator scores that policy against the *true* distributions.  Comparing a policy
built from perturbed predictions with one built from the truth shows how much speedup a given
prediction error costs.

Error models (each produces one row group in the output):

* ``scale s``  predicted response lengths are ``s`` times the truth (``S_pred(x) = S_true(x / s)``,
  applied to the BF16 line and to every W4 group from its own cut).  ``s < 1`` = predicts too short.
* ``power a``  ``S_pred = S_true ** a`` (the online clock's own parameterization, ``a > 1`` = shorter).
* ``stale``    predictions = a different table set (``--predicted``), e.g. the initial calibration
  while the truth is the end-of-run tables: the "no online update" ablation.

Baselines scored on the same simulated rollouts (common random numbers): BF16, uniform W4 (needs a
cut-0 W4 group), fixed-K switches, and the oracle policy built from the true tables.

Simulation semantics (match ``cost_model``; documented so the rebuttal can state them):

* A rollout starts ``batch`` requests; BF16 final lengths are drawn from the true BF16 survival.
* Decoding advances in ``grid.step``-token bins.  At each bin start with ``live`` requests the policy
  cell ``(frontier, prompt bucket, live)`` gives a committed frontier ``c``; the batch switches to W4
  as soon as ``c > 0`` and the current frontier ``>= c`` (one switch per rollout, never back).
  Fixed K switches at the first bin start ``>= K``.
* At a switch at frontier ``F`` every live request redraws its remaining length from the true W4 group
  that prices ``F`` (largest cut ``<= F``), conditioned on being alive at ``F``.
* Rollout seconds = sum over bins of ``TPOT[precision](prompt + F, live) * tokens / 1000`` with
  ``live`` counted at the bin start; downstream seconds = ``slope * generated tokens``.  This is the
  scheduler's cost model, so absolute seconds are model estimates; validate the BF16 / Tail-W4 means
  against measured step times (``--measured``) before quoting ratios.

Inputs -- a *table set* is either
  (a) ``tables.json`` written by ``dump`` (``{"grid": {...}, "bf16": {...}, "w4_groups": [...]}``),
  (b) traces: ``--bf16-trace`` + (``--continuation-trace`` [+ ``--uniform-w4-trace``] | ``--w4-trace``), or
  (c) a golden-test fixture ``inputs.json`` (``bf16_finals`` / ``w4_finals``; smoke test only).

Examples::

    # smoke test on the committed fixture (no logs needed)
    python prediction_error_sim.py run --fixture tests/experimental/precision_scheduler/fixtures/qwen35_4b_global_search_rev30/inputs.json \\
        --out /tmp/sim_smoke.csv

    # real data: truth from the run's calibration traces, scale errors and fixed K baselines
    python prediction_error_sim.py run --truth tables_end.json --predicted tables_initial.json \\
        --tpot heatmap.json --slope 0.000694 --prompt-tokens 160 --fixed-k 1000,3000,5000,7000,9000,11000 \\
        --scales 0.6,0.8,0.9,1.1,1.25,1.67 --powers 0.8,1.25 --rollouts 4000 --out sens_4b.csv

    # export a table set from traces (or from a run's online updates with --run-dir)
    python prediction_error_sim.py dump --bf16-trace ... --continuation-trace ... --uniform-w4-trace ... \\
        --cap 24576 --out tables_initial.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _numpy_only_import() -> None:
    """precision_scheduler is numpy-only, but ``verl/__init__`` pulls ray/torch.  Register bare parent
    packages so this CPU-only tool runs in any env with numpy (repo root found relative to this file)."""
    import importlib.util
    import types

    if importlib.util.find_spec("ray") is not None or "verl" in sys.modules:
        return
    root = Path(__file__).resolve().parents[3]
    for name, sub in (("verl", "verl"), ("verl.experimental", "verl/experimental")):
        mod = types.ModuleType(name)
        mod.__path__ = [str(root / sub)]
        sys.modules[name] = mod


_numpy_only_import()

from verl.experimental.precision_scheduler.calibration import (
    InitialCalibration,
    W4Group,
    from_finals,
    grouped_traces,
    paired_traces,
    w4_group_for,
)
from verl.experimental.precision_scheduler.cost_model import PolicyGrid, make_tpot_cache
from verl.experimental.precision_scheduler.hazard import HazardTable
from verl.experimental.precision_scheduler.online_ema import replay_clock
from verl.experimental.precision_scheduler.policy_builder import build_decisions
from verl.experimental.precision_scheduler.tpot_grid import TpotGrid


# ----------------------------------------------------------------------------- table sets
@dataclass
class TableSet:
    grid: PolicyGrid
    bf16: HazardTable
    groups: list[W4Group]
    source: str

    def to_json(self) -> dict:
        g = self.grid
        return {
            "grid": {"step": g.step, "cap": g.cap, "batch": g.batch, "prompt_step": g.prompt_step, "prompt_max": g.prompt_max},
            "bf16": self.bf16.to_json(),
            "w4_groups": [{"cut": x.cut, "requests": x.requests, "table": x.table.to_json()} for x in self.groups],
            "source": self.source,
        }

    @classmethod
    def from_json(cls, path: Path) -> TableSet:
        d = json.loads(Path(path).read_text())
        groups = [W4Group(cut=int(x["cut"]), table=HazardTable.from_json(x["table"]), requests=int(x.get("requests", 0)))
                  for x in d["w4_groups"]]
        return cls(PolicyGrid(**d["grid"]), HazardTable.from_json(d["bf16"]), sorted(groups, key=lambda x: x.cut),
                   d.get("source", str(path)))


def _from_calibration(cal: InitialCalibration, grid: PolicyGrid, source: str) -> TableSet:
    return TableSet(grid, cal.bf16, list(cal.w4_groups), source)


def load_table_set(args: argparse.Namespace, prefix: str = "") -> TableSet | None:
    """Load ``--<prefix>tables`` / traces / fixture; ``None`` if nothing was given for this prefix."""
    get = lambda name: getattr(args, f"{prefix}{name}", None)  # noqa: E731
    if get("tables"):
        return TableSet.from_json(Path(get("tables")))
    grid = PolicyGrid(step=args.step, cap=args.cap, batch=args.batch, prompt_step=args.prompt_step, prompt_max=args.prompt_max)
    if get("bf16_trace"):
        if get("continuation_trace"):
            cal = grouped_traces(Path(get("bf16_trace")), Path(get("continuation_trace")), grid,
                                 requests=args.calib_requests,
                                 include_uniform_w4=Path(get("uniform_w4_trace")) if get("uniform_w4_trace") else None)
        elif get("w4_trace"):
            cal = paired_traces(Path(get("bf16_trace")), Path(get("w4_trace")), grid, requests=args.calib_requests)
        else:
            raise SystemExit(f"--{prefix}bf16-trace needs --{prefix}continuation-trace or --{prefix}w4-trace")
        return _from_calibration(cal, grid, f"traces {get('bf16_trace')}")
    return None


# ----------------------------------------------------------------------------- survival helpers
def survival_points(table: HazardTable, start_index: int, n_bins: int) -> np.ndarray:
    """Survival at bin starts ``start_index .. n_bins`` (length ``n_bins - start_index + 1``), S=1 at start."""
    h = table.hazard()[start_index:n_bins]
    return np.concatenate(([1.0], np.cumprod(1.0 - h)))


def table_from_survival(points: np.ndarray, start_index: int, n_bins: int) -> HazardTable:
    """Inverse of :func:`survival_points`: risk = S at bin start, event = drop inside the bin."""
    t = HazardTable.empty(n_bins)
    s = np.clip(points, 0.0, 1.0)
    s = np.minimum.accumulate(s)  # survival must be non-increasing
    t.risk[start_index:n_bins] = s[:-1]
    t.event[start_index:n_bins] = s[:-1] - s[1:]
    t.observed[start_index:n_bins] = True
    return t


def entry_index(grid: PolicyGrid, cut: int) -> int:
    """First bin whose start frontier is >= cut (bins start at grid.frontiers)."""
    return int(np.searchsorted(grid.frontiers, cut))


def perturb(ts: TableSet, *, scale: float = 1.0, power: float = 1.0) -> TableSet:
    """Predicted tables whose lengths are ``scale`` x truth (from each line's entry) and/or ``S ** power``."""
    grid, n = ts.grid, len(ts.grid.frontiers)

    def one(table: HazardTable, cut: int) -> HazardTable:
        i0 = entry_index(grid, cut)
        if i0 >= n:
            return table.copy()
        s = survival_points(table, i0, n)
        x = grid.frontiers[i0:].astype(float)  # bin starts from the entry
        x = np.append(x, float(grid.cap))
        origin = float(x[0])
        if scale != 1.0:
            src = origin + (x - origin) / scale  # S_pred(x) = S_true(origin + (x - origin)/scale)
            s = np.interp(src, x, s, right=s[-1])
        if power != 1.0:
            s = np.power(s, power)
        return table_from_survival(s, i0, n)

    bf = one(ts.bf16, 0)
    groups = [W4Group(cut=g.cut, table=one(g.table, g.cut), requests=g.requests) for g in ts.groups]
    return TableSet(grid, bf, groups, f"{ts.source} scale={scale} power={power}")


# ----------------------------------------------------------------------------- simulator
@dataclass
class Policy:
    name: str
    kind: str  # "bf16" | "uniform" | "fixed" | "table"
    fixed_k: int = 0
    decisions: np.ndarray | None = None


def sample_final(table: HazardTable, start_index: int, u: np.ndarray, grid: PolicyGrid) -> np.ndarray:
    """Inverse-CDF draw of final lengths (token counts, capped) for requests alive at bin ``start_index``."""
    n = len(grid.frontiers)
    s = survival_points(table, start_index, n)  # S at bin starts start_index..n-1, then cap
    # request ends inside the first bin k whose end survival < u  (k relative to start_index)
    ends = np.append(grid.frontiers[start_index:], grid.cap).astype(float)
    starts = ends[:-1]
    out = np.full(u.shape, grid.cap, dtype=np.int64)
    for j, uj in np.ndenumerate(u):
        k = int(np.searchsorted(-s[1:], -uj, side="right"))  # first index with s[k+1] < u
        if k < len(starts):
            lo, hi = starts[k], min(starts[k] + grid.step, grid.cap)
            frac = (s[k] - uj) / max(s[k] - s[k + 1], 1e-12)
            out[j] = int(min(lo + frac * (hi - lo), grid.cap - 1))
    return out


def simulate_one(policy: Policy, truth: TableSet, cache: dict[str, np.ndarray], slope: float, pi: int,
                 bf_final: np.ndarray, u_w4: np.ndarray) -> dict:
    """One rollout: ``bf_final`` = BF16 final lengths drawn from the truth, ``u_w4`` = uniforms for W4 redraws."""
    grid = truth.grid
    edges = np.concatenate(([0], grid.frontiers, [grid.cap]))
    final = bf_final.astype(np.int64).copy()
    switched_at = -1
    switched_mask = np.zeros(len(final), dtype=bool)
    if policy.kind == "uniform":
        g0 = w4_group_for(truth.groups, 0)
        final = sample_final(g0.table, 0, u_w4, grid)
        switched_at = 0
        switched_mask[:] = True
    rollout = 0.0
    w4_tok = 0
    for b in range(len(edges) - 1):
        lo, hi = int(edges[b]), int(edges[b + 1])
        alive = final > lo
        live = int(alive.sum())
        if live == 0:
            break
        fi = b - 1  # policy/frontier index of this bin start (-1 = the span before the first frontier)
        if switched_at < 0 and fi >= 0:
            if policy.kind == "fixed" and lo >= policy.fixed_k:
                switched_at = lo
            elif policy.kind == "table":
                c = int(policy.decisions[fi, pi, live - 1])
                if c > 0 and lo >= c:
                    switched_at = lo
            if switched_at == lo:
                g = w4_group_for(truth.groups, lo)
                redraw = sample_final(g.table, fi, u_w4[alive], grid)
                final[alive] = np.maximum(redraw, lo)
                switched_mask = alive.copy()
                alive = final > lo
                live = int(alive.sum())
                if live == 0:
                    break
        precision = "w4" if switched_at >= 0 else "bf16"
        tokens_in_bin = np.clip(final[alive], lo, hi) - lo
        span = int(tokens_in_bin.max())  # the batch decodes until its longest member leaves the bin
        tpot = cache[precision][max(fi, 0), pi, min(live, grid.batch) - 1]
        rollout += tpot * span / 1000.0
        if precision == "w4":
            w4_tok += int(tokens_in_bin.sum())
    total = int(final.sum())
    return {"rollout_s": rollout, "downstream_s": slope * total, "tokens": total, "w4_tokens": w4_tok,
            "switch_frontier": switched_at, "final": final, "switched_mask": switched_mask}


def prompt_bucket(grid: PolicyGrid, prompt_tokens: int) -> int:
    return min(int(round(prompt_tokens / grid.prompt_step)), len(grid.prompts) - 1)


def simulate(policy: Policy, truth: TableSet, cache: dict[str, np.ndarray], slope: float, prompt_tokens: int,
             u_bf: np.ndarray, u_w4: np.ndarray) -> dict[str, np.ndarray]:
    """Score ``policy`` on ``R`` rollouts; ``u_bf``/``u_w4`` are [R, B] uniforms shared across policies."""
    grid = truth.grid
    pi = prompt_bucket(grid, prompt_tokens)
    bf_from0 = sample_final(truth.bf16, 0, u_bf.ravel(), grid).reshape(u_bf.shape)  # same for every policy
    R = u_bf.shape[0]
    keys = ("rollout_s", "downstream_s", "tokens", "w4_tokens", "switch_frontier")
    out = {k: np.zeros(R) for k in keys}
    for r in range(R):
        one = simulate_one(policy, truth, cache, slope, pi, bf_from0[r], u_w4[r])
        for k in keys:
            out[k][r] = one[k]
    return out


def summarize(name: str, error: str, res: dict[str, np.ndarray], base: dict[str, np.ndarray], overhead: float) -> dict:
    step = res["rollout_s"] + res["downstream_s"] + overhead
    base_step = base["rollout_s"] + base["downstream_s"] + overhead
    ratio = base_step.mean() / step.mean()
    # paired bootstrap-free CI via delta method on the ratio of means (common random numbers -> paired)
    d = base_step - ratio * step
    se = d.std(ddof=1) / math.sqrt(len(d)) / step.mean()
    sw = res["switch_frontier"]
    return {
        "policy": name,
        "error": error,
        "rollout_s": round(res["rollout_s"].mean(), 2),
        "downstream_s": round(res["downstream_s"].mean(), 2),
        "step_s": round(step.mean(), 2),
        "speedup_vs_bf16": round(ratio, 4),
        "speedup_ci95": round(1.96 * se, 4),
        "tokens_vs_bf16": round(res["tokens"].mean() / base["tokens"].mean() - 1.0, 4),
        "w4_token_share": round(res["w4_tokens"].sum() / max(res["tokens"].sum(), 1), 4),
        "median_switch_frontier": int(np.median(sw[sw >= 0])) if np.any(sw >= 0) else -1,
        "switch_rate": round(float(np.mean(sw >= 0)), 3),
    }



# ----------------------------------------------------------------------------- recovery with online updates
ENTRY_LAG = 2  # tokens a request's recorded switch entry trails the applied frontier (2748 vs 2750)


def recover_trajectory(start: TableSet, truth: TableSet, cache, slope: float, pi: int, rollouts: int, rng,
                       floor: int, prior_weight: float, rho: float, routing: str = "fixed") -> list[dict]:
    """Run ``rollouts`` consecutive rollouts from predicted tables ``start``, applying the runtime's online
    clock update (``online_ema.replay_clock``) after every rollout and rebuilding the policy, as the watcher
    does.  Rollouts are drawn from ``truth``.  Returns one record per rollout.

    ``routing="fixed"``: the merged branch (986916e8): cohorts route to the group that priced the switch.
    ``routing="paper"``: f8cf7f21, the code behind the paper's tables: median-entry routing, so a cohort switched
    exactly at a cut trains the next lower group (call with ``floor=0``: that code had no switch floor).
    ``replay_clock`` on this branch falls back to the median entry when a cohort has no trigger, which reproduces
    the old routing without checking out the old commit."""
    grid = truth.grid
    calibration = InitialCalibration(bf16=start.bf16, w4=start.groups[0].table, metadata={"kind": "simulated start"},
                                     w4_groups=[W4Group(g.cut, g.table, g.requests) for g in start.groups])
    decisions = build_decisions(start.bf16, start.groups, cache, grid, slope, min_switch_frontier=floor)
    starts: list[dict] = []
    finishes: dict[str, int] = {}
    cohorts: list[dict] = []
    records = []
    for k in range(1, rollouts + 1):
        bf_final = sample_final(truth.bf16, 0, rng.random(grid.batch), grid)
        one = simulate_one(Policy("Tail-W4", "table", decisions=decisions), truth, cache, slope, pi, bf_final,
                           rng.random(grid.batch))
        ids = [f"r{k}-{j}" for j in range(grid.batch)]
        starts.extend({"request_id": rid} for rid in ids)
        finishes.update({rid: int(v) for rid, v in zip(ids, one["final"])})
        if one["switch_frontier"] >= 0:
            frontier = int(one["switch_frontier"])
            if routing == "paper":
                # f8cf7f21 (the paper's runs): no trigger in the cohort, routed by the median per-request entry,
                # which trails the applied frontier by a few tokens (2748 for a switch at 2750)
                cohort = {"rollout_index": k, "requests": [{"request_id": rid, "entry_output_tokens": frontier - ENTRY_LAG}
                                                           for rid, m in zip(ids, one["switched_mask"]) if m]}
            else:
                cohort = {"rollout_index": k, "trigger": {"applied_response_tokens": frontier},
                          "requests": [{"request_id": rid, "entry_output_tokens": frontier}
                                       for rid, m in zip(ids, one["switched_mask"]) if m]}
            cohorts.append(cohort)
        bf16, groups, info = replay_clock(calibration, starts, finishes, cohorts, grid, prior_weight=prior_weight, rho=rho)
        decisions = build_decisions(bf16, groups, cache, grid, slope, min_switch_frontier=floor)
        records.append({"rollout": k, "step_s": one["rollout_s"] + one["downstream_s"], "tokens": one["tokens"],
                        "switch_frontier": one["switch_frontier"], "a16": info["a16"]})
    return records


def cmd_recover(args: argparse.Namespace) -> int:
    truth, tpot, slope = _truth_tpot_slope(args)
    grid = truth.grid
    cache = make_tpot_cache(grid, tpot)
    pi = prompt_bucket(grid, args.prompt_tokens)
    if args.routing == "paper" and args.min_switch_frontier < 0:
        args.min_switch_frontier = 0  # f8cf7f21 had no switch floor
    floor = _floor(args, truth)
    # reference: static oracle and BF16 on the same number of rollouts
    rng = np.random.default_rng(args.seed)
    u_bf, u_w4 = rng.random((args.reference_rollouts, grid.batch)), rng.random((args.reference_rollouts, grid.batch))
    base = simulate(Policy("BF16", "bf16"), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
    oracle = simulate(Policy("Tail-W4", "table", decisions=build_decisions(truth.bf16, truth.groups, cache, grid, slope,
                                                                            min_switch_frontier=floor)),
                      truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
    bf_step = float(np.mean(base["rollout_s"] + base["downstream_s"]))
    oracle_step = float(np.mean(oracle["rollout_s"] + oracle["downstream_s"]))
    rows = []
    starts = [("start x1 (unbiased)", truth)] + [(f"start x{s:g}", perturb(truth, scale=s))
                                                  for s in [float(x) for x in args.scales.split(",") if x]]
    for label, start in starts:
        steps = np.zeros((args.trajectories, args.steps))
        frontiers = np.zeros((args.trajectories, args.steps))
        for t in range(args.trajectories):
            recs = recover_trajectory(start, truth, cache, slope, pi, args.steps, np.random.default_rng(args.seed + 1000 + t),
                                      floor, args.prior_weight, args.rho, args.routing)
            steps[t] = [r["step_s"] for r in recs]
            frontiers[t] = [r["switch_frontier"] for r in recs]
        for w0 in range(0, args.steps, args.window):
            sl = slice(w0, min(w0 + args.window, args.steps))
            st = steps[:, sl].mean()
            fr = frontiers[:, sl]
            rows.append({"routing": args.routing, "floor": floor, "start": label, "rollouts": f"{w0 + 1}-{sl.stop}", "step_s": round(st, 2),
                         "speedup_vs_bf16": round(bf_step / st, 4), "oracle_speedup": round(bf_step / oracle_step, 4),
                         "gap_to_oracle": round(st / oracle_step - 1.0, 4),
                         "median_switch_frontier": int(np.median(fr[fr >= 0])) if np.any(fr >= 0) else -1})
    fields = list(rows[0])
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(f"[{row['routing']}] {row['start']:<20} rollouts {row['rollouts']:<6} speedup {row['speedup_vs_bf16']:.3f} "
              f"(oracle {row['oracle_speedup']:.3f}, gap {row['gap_to_oracle']:+.1%})  switch@{row['median_switch_frontier']}")
    print(f"-> {args.out}  (routing={args.routing}, floor={floor}, trajectories={args.trajectories}, steps={args.steps}, "
          f"prior_weight={args.prior_weight}, rho={args.rho})")
    return 0


# ----------------------------------------------------------------------------- CLI
def add_table_args(ap: argparse.ArgumentParser, prefix: str, what: str) -> None:
    p = f"--{prefix.replace('_', '-')}" if prefix else "--"
    ap.add_argument(f"{p}tables", help=f"{what}: table-set JSON from `dump`")
    ap.add_argument(f"{p}bf16-trace", help=f"{what}: BF16 baseline request-lifetime trace")
    ap.add_argument(f"{p}continuation-trace", help=f"{what}: tail-W4 continuation trace (grouped calibration)")
    ap.add_argument(f"{p}uniform-w4-trace", help=f"{what}: uniform-W4 trace, added as the cut-0 group")
    ap.add_argument(f"{p}w4-trace", help=f"{what}: uniform-W4 trace (paired calibration, single group)")


def add_grid_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--step", type=int, default=250)
    ap.add_argument("--cap", type=int, default=24576)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt-step", type=int, default=128)
    ap.add_argument("--prompt-max", type=int, default=2048)
    ap.add_argument("--calib-requests", type=int, default=256)


def cmd_dump(args: argparse.Namespace) -> int:
    ts = load_table_set(args)
    if ts is None:
        raise SystemExit("dump needs --tables or traces")
    Path(args.out).write_text(json.dumps(ts.to_json()))
    print(f"wrote {args.out}: cap {ts.grid.cap}, W4 cuts {[g.cut for g in ts.groups]}")
    return 0


def _truth_tpot_slope(args: argparse.Namespace):
    if args.fixture:
        d = json.loads(Path(args.fixture).read_text())
        grid = PolicyGrid(**d["grid"])
        cal = from_finals(d["bf16_finals"], d["w4_finals"], grid, kind="golden fixture finals")
        truth = _from_calibration(cal, grid, f"fixture {args.fixture}")
        return truth, TpotGrid.from_heatmap_json(d["heatmap_json"]), (float(d["downstream_slope"]) if args.slope is None else args.slope)
    truth = load_table_set(args, "truth_")
    if truth is None:
        raise SystemExit("give --fixture, or --truth-tables / --truth-bf16-trace ...")
    if not args.tpot or args.slope is None:
        raise SystemExit("--tpot and --slope are required with real data")
    tpot = TpotGrid.from_heatmap_json(Path(args.tpot)) if args.tpot.endswith(".json") else TpotGrid.from_legacy_csv(Path(args.tpot))
    return truth, tpot, args.slope


def _floor(args: argparse.Namespace, truth: TableSet) -> int:
    if args.min_switch_frontier >= 0:
        return args.min_switch_frontier
    cuts = [g.cut for g in truth.groups if g.cut > 0]  # runtime floors candidates at the first tail cut
    return min(cuts) if cuts else 0


def cmd_run(args: argparse.Namespace) -> int:
    truth, tpot, slope = _truth_tpot_slope(args)
    predicted = load_table_set(args, "predicted_")
    grid = truth.grid
    cache = make_tpot_cache(grid, tpot)
    rng = np.random.default_rng(args.seed)
    u_bf = rng.random((args.rollouts, grid.batch))
    u_w4 = rng.random((args.rollouts, grid.batch))
    floor = _floor(args, truth)

    def table_policy(name: str, ts: TableSet) -> Policy:
        dec = build_decisions(ts.bf16, ts.groups, cache, grid, slope, min_switch_frontier=floor)
        return Policy(name, "table", decisions=dec)

    rows = []
    base = simulate(Policy("BF16", "bf16"), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
    rows.append(summarize("BF16", "-", base, base, args.overhead))
    if any(g.cut == 0 for g in truth.groups):
        res = simulate(Policy("Uniform W4", "uniform"), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
        rows.append(summarize("Uniform W4", "-", res, base, args.overhead))
    else:
        print("note: no cut-0 W4 group, uniform W4 not simulated", file=sys.stderr)
    for k in [int(x) for x in args.fixed_k.split(",") if x]:
        res = simulate(Policy(f"Fixed K={k}", "fixed", fixed_k=k), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
        rows.append(summarize(f"Fixed K={k}", "-", res, base, args.overhead))
    res = simulate(table_policy("Tail-W4", truth), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
    rows.append(summarize("Tail-W4", "none (oracle tables)", res, base, args.overhead))
    for s in [float(x) for x in args.scales.split(",") if x]:
        res = simulate(table_policy("Tail-W4", perturb(truth, scale=s)), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
        rows.append(summarize("Tail-W4", f"lengths x{s:g}", res, base, args.overhead))
    for a in [float(x) for x in args.powers.split(",") if x]:
        res = simulate(table_policy("Tail-W4", perturb(truth, power=a)), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
        rows.append(summarize("Tail-W4", f"S^{a:g}", res, base, args.overhead))
    if predicted is not None:
        if predicted.grid != grid:
            raise SystemExit(f"predicted grid {predicted.grid} != truth grid {grid}")
        res = simulate(table_policy("Tail-W4", predicted), truth, cache, slope, args.prompt_tokens, u_bf, u_w4)
        rows.append(summarize("Tail-W4", f"stale: {predicted.source}", res, base, args.overhead))

    if args.measured:
        m = json.loads(args.measured)  # e.g. '{"BF16": 302, "Tail-W4": 239}'
        for row in rows:
            key = row["policy"] if row["error"] in ("-", "none (oracle tables)") else None
            if key in m:
                row["measured_step_s"] = m[key]
                row["model_error"] = round(row["step_s"] / m[key] - 1.0, 4)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        print(f"{row['policy']:<14} {row['error']:<28} step {row['step_s']:>8.2f}s  speedup {row['speedup_vs_bf16']:.3f}"
              f" ±{row['speedup_ci95']:.3f}  tokens {row['tokens_vs_bf16']:+.1%}  W4 {row['w4_token_share']:.0%}"
              f"  switch@{row['median_switch_frontier']}")
    print(f"-> {args.out}  (R={args.rollouts}, seed={args.seed}, slope={slope:.6g}, prompt={args.prompt_tokens}, floor={floor})")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump", help="export a table set (from traces) to JSON")
    add_table_args(d, "", "source")
    add_grid_args(d)
    d.add_argument("--out", required=True)
    d.set_defaults(func=cmd_dump)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fixture", help="golden-test inputs.json (smoke test)")
        add_table_args(p, "truth_", "true distributions")
        add_grid_args(p)
        p.add_argument("--tpot", help="TPOT heatmap JSON or legacy grid CSV")
        p.add_argument("--slope", type=float, help="downstream seconds per generated token")
        p.add_argument("--prompt-tokens", type=int, default=160, help="prompt length used for the TPOT context")
        p.add_argument("--min-switch-frontier", type=int, default=-1, help="-1 = first nonzero W4 cut (runtime default)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", required=True)

    r = sub.add_parser("run", help="static sensitivity: fixed prediction errors, no online correction (upper bound on harm)")
    common(r)
    add_table_args(r, "predicted_", "stale predictions (optional)")
    r.add_argument("--overhead", type=float, default=0.0, help="constant per-step seconds (c in T_step)")
    r.add_argument("--fixed-k", default="", help="comma list of fixed-K switch frontiers")
    r.add_argument("--scales", default="0.6,0.8,0.9,1.1,1.25,1.67", help="length-scale errors")
    r.add_argument("--powers", default="", help="survival power errors (S^a)")
    r.add_argument("--rollouts", type=int, default=2000)
    r.add_argument("--measured", help='JSON of measured mean step seconds, e.g. \'{"BF16": 302, "Tail-W4": 239}\'')
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("recover", help="start from wrong predictions with the online clock update on; per-window gap to oracle")
    common(c)
    c.add_argument("--scales", default="0.6,1.67", help="initial length-scale errors")
    c.add_argument("--steps", type=int, default=48, help="consecutive rollouts per trajectory")
    c.add_argument("--window", type=int, default=8, help="report window (rollouts)")
    c.add_argument("--trajectories", type=int, default=20, help="independent trajectories per start")
    c.add_argument("--prior-weight", type=float, default=64.0, help="replay_clock prior weight (runtime default 64)")
    c.add_argument("--rho", type=float, default=0.9, help="replay_clock per-rollout discount (runtime default 0.9)")
    c.add_argument("--routing", choices=("paper", "fixed"), default="paper",
                   help="paper = f8cf7f21 median-entry routing, no floor (the code behind the paper's tables); "
                        "fixed = merged branch routing by switch frontier, floor at the first tail cut")
    c.add_argument("--reference-rollouts", type=int, default=1000, help="rollouts for the static BF16/oracle reference")
    c.set_defaults(func=cmd_recover)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
