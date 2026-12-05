#!/usr/bin/env python
"""shift_sim.py -- how fast does Tail-W4's online update follow a mid-run change in response lengths?

Rebuttal (FnYH W1/Q1, huanchen 2026-11-10).  CPU only, reuses prediction_error_sim.py's simulator.

Setup.  The scheduler starts from a *correct* calibration (truth = the given calibration traces).  From
rollout ``--shift-at`` on, the true response lengths of every line (BF16 and all W4 continuation groups)
are scaled by ``s`` (``perturb(truth, scale=s)``): either at once (``abrupt``) or linearly over
``--ramp`` rollouts (``gradual``).  Three policies see the *same* random draws in every rollout:

* ``online``  Tail-W4 with the runtime's online clock update (``replay_clock``) after every rollout and a
              policy rebuild, as the watcher does;
* ``static``  Tail-W4 that keeps the initial (pre-shift) decision table: the "no online update" case;
* ``oracle``  decision table built from the *current* true distribution (knows the shift instantly).

Per rollout we record step seconds (rollout + downstream, scheduler cost model), the switch frontier,
the BF16 clock multiplier a16, and the paired gap to the oracle.  Output: per-rollout CSV (mean over
trajectories) + a summary of "rollouts after the shift until the online gap stays within --tol".

Example::

    python shift_sim.py --truth-bf16-trace BF16.jsonl --truth-continuation-trace CONT.jsonl \\
        --truth-uniform-w4-trace UNI.jsonl --tpot heatmap.json --slope 0.000494 --cap 24576 \\
        --scales 0.7,0.8,1.25,1.5 --modes abrupt,gradual --steps 48 --shift-at 8 --ramp 16 \\
        --trajectories 10 --workers 16 --out shift_4b.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prediction_error_sim as pes  # noqa: E402  (registers the numpy-only verl stubs)

G: dict = {}  # per-worker globals


def _init(args_dict: dict) -> None:
    args = argparse.Namespace(**args_dict)
    truth, tpot, slope = pes._truth_tpot_slope(args)
    grid = truth.grid
    finals = None
    if args.start_fraction < 1.0:  # raw per-line finals, for subsampled starting calibrations
        from verl.experimental.precision_scheduler.calibration import final_lengths
        from verl.experimental.precision_scheduler.traces import continuation_lengths, trace_lengths
        st, fi = trace_lengths(Path(args.truth_bf16_trace), cap=grid.cap, limit=args.calib_requests)
        finals = {"bf16": np.asarray(final_lengths(st, fi), dtype=np.int64), "groups": {}}
        for cut, f in continuation_lengths(Path(args.truth_continuation_trace), cap=grid.cap):
            finals["groups"].setdefault(int(cut), []).append(int(f))
        if args.truth_uniform_w4_trace:
            st, fi = trace_lengths(Path(args.truth_uniform_w4_trace), cap=grid.cap, limit=args.calib_requests)
            finals["groups"][0] = list(final_lengths(st, fi))
    G.update(args=args, base=truth, slope=slope, grid=grid, cache=pes.make_tpot_cache(grid, tpot), finals=finals,
             pi=pes.prompt_bucket(grid, args.prompt_tokens), floor=pes._floor(args, truth),
             truth_cache={}, oracle_cache={})


def _truth_at(scale: float):
    key = round(scale, 4)
    if key not in G["truth_cache"]:
        G["truth_cache"][key] = G["base"] if key == 1.0 else pes.perturb(G["base"], scale=key)
    return G["truth_cache"][key]


def _oracle_at(scale: float) -> np.ndarray:
    key = round(scale, 4)
    if key not in G["oracle_cache"]:
        t = _truth_at(key)
        G["oracle_cache"][key] = pes.build_decisions(t.bf16, t.groups, G["cache"], G["grid"], G["slope"],
                                                     min_switch_frontier=G["floor"])
    return G["oracle_cache"][key]


def subsampled_start(rng):
    """Starting tables built from a random fraction of the calibration responses (without replacement)."""
    from verl.experimental.precision_scheduler.calibration import components
    grid, fr, F = G["grid"], G["args"].start_fraction, G["finals"]
    pick = lambda x: rng.choice(np.asarray(x), size=max(4, int(round(len(x) * fr))), replace=False)  # noqa: E731
    bf = pick(F["bf16"])
    bf16 = components(np.zeros(len(bf), dtype=np.int64), bf, grid)
    groups = []
    for cut, f in sorted(F["groups"].items()):
        f = pick(f)
        groups.append(pes.W4Group(cut=cut, table=components(np.full(len(f), cut, dtype=np.int64), f, grid), requests=len(f)))
    return pes.TableSet(grid, bf16, groups, f"subsample {fr}")


def scale_at(k: int, s: float, mode: str, shift_at: int, ramp: int) -> float:
    if k < shift_at:
        return 1.0
    if mode == "abrupt":
        return s
    frac = min(1.0, (k - shift_at + 1) / ramp)
    return 1.0 + (s - 1.0) * frac


def trajectory(job: tuple) -> list[dict]:
    s, mode, t = job
    a, grid, slope, pi, floor, cache = G["args"], G["grid"], G["slope"], G["pi"], G["floor"], G["cache"]
    rng = np.random.default_rng(a.seed + 7919 * t)
    base = subsampled_start(np.random.default_rng(a.seed + 104729 * (t + 1))) if a.start_fraction < 1.0 else G["base"]
    calibration = pes.InitialCalibration(bf16=base.bf16, w4=base.groups[0].table, metadata={"kind": "shift sim start"},
                                         w4_groups=[pes.W4Group(g.cut, g.table, g.requests) for g in base.groups])
    static_dec = (pes.build_decisions(base.bf16, base.groups, cache, grid, slope, min_switch_frontier=floor)
                  if a.start_fraction < 1.0 else _oracle_at(1.0))
    online_dec = static_dec
    starts, finishes, cohorts, out = [], {}, [], []
    for k in range(1, a.steps + 1):
        sc = scale_at(k, s, mode, a.shift_at, a.ramp)
        truth = _truth_at(sc)
        u_bf, u_w4 = rng.random(grid.batch), rng.random(grid.batch)
        bf_final = pes.sample_final(truth.bf16, 0, u_bf, grid)
        res = {}
        for name, dec in (("online", online_dec), ("static", static_dec), ("oracle", _oracle_at(sc))):
            res[name] = pes.simulate_one(pes.Policy(name, "table", decisions=dec), truth, cache, slope, pi, bf_final, u_w4)
        bf = pes.simulate_one(pes.Policy("BF16", "bf16"), truth, cache, slope, pi, bf_final, u_w4)
        # online update from what the online policy observed
        one = res["online"]
        ids = [f"r{k}-{j}" for j in range(grid.batch)]
        starts.extend({"request_id": rid} for rid in ids)
        finishes.update({rid: int(v) for rid, v in zip(ids, one["final"])})
        if one["switch_frontier"] >= 0:
            fr = int(one["switch_frontier"])
            reqs = [rid for rid, m in zip(ids, one["switched_mask"]) if m]
            if a.routing == "paper":
                cohorts.append({"rollout_index": k, "requests": [{"request_id": r, "entry_output_tokens": fr - pes.ENTRY_LAG} for r in reqs]})
            else:
                cohorts.append({"rollout_index": k, "trigger": {"applied_response_tokens": fr},
                                "requests": [{"request_id": r, "entry_output_tokens": fr} for r in reqs]})
        b16, groups, info = pes.replay_clock(calibration, starts, finishes, cohorts, grid, prior_weight=a.prior_weight, rho=a.rho)
        online_dec = pes.build_decisions(b16, groups, cache, grid, slope, min_switch_frontier=floor)
        step = lambda r: r["rollout_s"] + r["downstream_s"]  # noqa: E731
        out.append({"scale": s, "mode": mode, "traj": t, "rollout": k, "true_scale": round(sc, 4),
                    "bf16_s": step(bf), "online_s": step(res["online"]), "static_s": step(res["static"]),
                    "oracle_s": step(res["oracle"]), "online_switch": res["online"]["switch_frontier"],
                    "static_switch": res["static"]["switch_frontier"], "oracle_switch": res["oracle"]["switch_frontier"],
                    "a16_after": info["a16"]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture")
    pes.add_table_args(ap, "truth_", "true (pre-shift) distributions")
    pes.add_grid_args(ap)
    ap.add_argument("--tpot")
    ap.add_argument("--slope", type=float)
    ap.add_argument("--prompt-tokens", type=int, default=160)
    ap.add_argument("--min-switch-frontier", type=int, default=-1)
    ap.add_argument("--routing", choices=("paper", "fixed"), default="paper")
    ap.add_argument("--scales", default="0.7,0.8,1.25,1.5")
    ap.add_argument("--modes", default="abrupt,gradual")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--shift-at", type=int, default=8)
    ap.add_argument("--ramp", type=int, default=16)
    ap.add_argument("--trajectories", type=int, default=10)
    ap.add_argument("--prior-weight", type=float, default=64.0)
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--window", type=int, default=4, help="rolling window (rollouts) for the recovery criterion")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--start-fraction", type=float, default=1.0,
                    help="<1: scheduler starts from tables built on this random fraction of the calibration responses "
                         "(new subsample per trajectory); truth stays the full calibration. Use with --scales 1.0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.routing == "paper" and args.min_switch_frontier < 0:
        args.min_switch_frontier = 0  # f8cf7f21 (paper runs) had no switch floor
    jobs = [(float(s), m, t) for s in args.scales.split(",") for m in args.modes.split(",") for t in range(args.trajectories)]
    with Pool(args.workers, initializer=_init, initargs=(vars(args),)) as pool:
        rows = [r for traj in pool.imap_unordered(trajectory, jobs) for r in traj]
    rows.sort(key=lambda r: (r["scale"], r["mode"], r["traj"], r["rollout"]))
    raw = Path(args.out).with_suffix(".raw.csv")
    with open(raw, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # aggregate: mean over trajectories per (scale, mode, rollout)
    agg, summ = [], []
    for s in sorted({r["scale"] for r in rows}):
        for m in args.modes.split(","):
            sub = [r for r in rows if r["scale"] == s and r["mode"] == m]
            K = args.steps
            M = {c: np.array([[r[c] for r in sub if r["rollout"] == k] for k in range(1, K + 1)])
                 for c in ("bf16_s", "online_s", "static_s", "oracle_s", "online_switch", "oracle_switch", "static_switch", "a16_after")}
            on, st, orc, bf = (M[c].mean(1) for c in ("online_s", "static_s", "oracle_s", "bf16_s"))
            for k in range(K):
                med = lambda x: int(np.median(x[x >= 0])) if np.any(x >= 0) else -1  # noqa: E731
                agg.append({"scale": s, "mode": m, "rollout": k + 1, "true_scale": round(scale_at(k + 1, s, m, args.shift_at, args.ramp), 4),
                            "online_gap": round(on[k] / orc[k] - 1, 4), "static_gap": round(st[k] / orc[k] - 1, 4),
                            "speedup_online": round(bf[k] / on[k], 4), "speedup_static": round(bf[k] / st[k], 4),
                            "speedup_oracle": round(bf[k] / orc[k], 4),
                            "switch_online": med(M["online_switch"][k]), "switch_oracle": med(M["oracle_switch"][k]),
                            "switch_static": med(M["static_switch"][k]), "a16": round(float(M["a16_after"][k].mean()), 3)})
            # recovery: first rollout r >= shift end such that rolling-mean online gap stays <= tol for all later windows
            end = args.shift_at if m == "abrupt" else args.shift_at + args.ramp - 1
            g = on / orc - 1
            roll = np.array([g[max(0, k - args.window + 1):k + 1].mean() for k in range(K)])
            rec = next((k + 1 for k in range(end - 1, K) if np.all(roll[k:] <= args.tol)), None)
            post = slice(end - 1, K)
            summ.append({"scale": s, "mode": m, "shift_done_at": end,
                         "rollouts_to_within_tol": (rec - end) if rec else "not within run",
                         "mean_gap_online_post": round(float(np.mean(on[post] / orc[post] - 1)), 4),
                         "mean_gap_static_post": round(float(np.mean(st[post] / orc[post] - 1)), 4),
                         "speedup_online_post": round(float(np.mean(bf[post]) / np.mean(on[post])), 4),
                         "speedup_static_post": round(float(np.mean(bf[post]) / np.mean(st[post])), 4),
                         "speedup_oracle_post": round(float(np.mean(bf[post]) / np.mean(orc[post])), 4)})
    for path, data in ((args.out, agg), (str(Path(args.out).with_suffix(".summary.csv")), summ)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    for r in summ:
        print(r)
    print(f"-> {args.out} (+ .summary.csv, .raw.csv); routing={args.routing} floor={args.min_switch_frontier} "
          f"trajectories={args.trajectories} steps={args.steps} shift_at={args.shift_at} ramp={args.ramp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
