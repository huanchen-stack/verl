#!/usr/bin/env python
"""Figure: decode profiles on the RTX PRO 6000 + token inflation, BF16 / W4A16 / NVFP4.

Left  : time-per-output-token grids (batch x context) for the three precisions, shared scale.
Right : per-step token inflation vs BF16 over the paired RL steps, by quantized format.

No scheduler arms: this figure is about the two uniform 4-bit formats against BF16.

  python plt/efficiency_and_inflation.py --heatmap <heatmap.json> --runs <ps_runs/qwen_megatron> \
      --out figs/efficiency_and_inflation.pdf
"""
import argparse, json, pathlib, re, statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# dataviz reference palette: categorical slots 1/2, and the blue sequential ramp 100->700.
C_W4, C_NV = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
       "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#dcdcd8"

ROWS = [("BF16", "bf16_tpot_ms"), ("W4A16", "int4_tpot_ms"), ("NVFP4", "nvfp4_tpot_ms")]


def step_metrics(path):
    out = {}
    for line in pathlib.Path(path).read_text(errors="ignore").splitlines():
        m = re.search(r"step:(\d+) - ", line)
        if not m:
            continue
        g = lambda k: (float(x.group(1)) if (x := re.search(rf"{re.escape(k)}:([0-9.]+)", line)) else None)
        out[int(m.group(1))] = dict(step=g("timing_s/step"), gen=g("timing_s/gen"),
                                    rlen=g("response_length/mean"), score=g("critic/score/mean"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heatmap", type=pathlib.Path, required=True)
    ap.add_argument("--runs", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--step-min", type=int, default=6)
    ap.add_argument("--step-max", type=int, default=16)
    a = ap.parse_args()

    hm = json.loads(a.heatmap.read_text())
    batches, ctxs = hm["batch_sizes"], hm["seq_lens"]
    grids = {lbl: np.array([[np.nan if v is None else v for v in r] for r in hm[key]], float)
             for lbl, key in ROWS}
    vmin = min(np.nanmin(g) for g in grids.values())
    vmax = max(np.nanmax(g) for g in grids.values())

    arms = {n: step_metrics(a.runs / d / "driver.log") for n, d in
            (("BF16", "bf16"), ("W4A16", "w4a16"), ("NVFP4", "nvfp4"))}
    paired = [s for s in range(a.step_min, a.step_max + 1) if all(s in v for v in arms.values())]
    allsteps = [s for s in range(1, a.step_max + 1) if all(s in v for v in arms.values())]
    infl = {f: [arms[f][s]["rlen"] / arms["BF16"][s]["rlen"] for s in allsteps] for f in ("W4A16", "NVFP4")}

    fig = plt.figure(figsize=(13.2, 6.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.95, 1.0], hspace=0.42, wspace=0.16,
                          left=0.052, right=0.975, top=0.895, bottom=0.175)

    # ---- left: three TPOT grids, shared scale -------------------------------
    for i, (lbl, _) in enumerate(ROWS):
        ax = fig.add_subplot(gs[i, 0])
        g = grids[lbl]
        im = ax.imshow(g, cmap=CMAP, vmin=vmin, vmax=vmax, aspect="auto")
        for r in range(g.shape[0]):
            for c in range(g.shape[1]):
                v = g[r, c]
                shade = (v - vmin) / (vmax - vmin)
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.6,
                        color="#ffffff" if shade > 0.55 else INK)
        ax.set_xticks(range(len(ctxs)))
        ax.set_yticks(range(len(batches)))
        ax.set_yticklabels(batches, fontsize=7, color=MUTED)
        if i == 2:
            ax.set_xticklabels([f"{c // 1024}k" for c in ctxs], fontsize=7, color=MUTED)
            ax.set_xlabel("context length (tokens)", fontsize=8, color=MUTED)
        else:
            ax.set_xticklabels([])
        ax.set_ylabel("batch", fontsize=8, color=MUTED)
        med = "" if lbl == "BF16" else \
            f"   median {np.nanmedian(grids['BF16'] / g):.2f}× faster than BF16"
        ax.set_title(f"{lbl}{med}", fontsize=9, color=INK, loc="left", pad=4)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)

    cax = fig.add_axes([0.052, 0.072, 0.335, 0.015])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("decode time per output token (ms)", fontsize=7.5, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb.outline.set_visible(False)

    # ---- right: token inflation --------------------------------------------
    ax = fig.add_subplot(gs[:, 1])
    ax.axhline(1.0, color=MUTED, lw=1.2, zorder=1)
    ax.text(0.47, 1.0, "  BF16 length", fontsize=7.5, color=MUTED, va="bottom", ha="left")
    rng = np.random.default_rng(0)
    stats = []
    for x, (f, col) in enumerate(((("W4A16"), C_W4), ("NVFP4", C_NV)), start=1):
        y = infl[f]
        bp = ax.boxplot([y], positions=[x], widths=0.42, showfliers=False,
                        medianprops=dict(color=col, lw=2), whiskerprops=dict(color=GRID, lw=1.2),
                        capprops=dict(color=GRID, lw=1.2),
                        boxprops=dict(color=GRID, lw=1.2), patch_artist=True)
        bp["boxes"][0].set_facecolor("#ffffff")
        bp["boxes"][0].set_alpha(0.0)
        ax.scatter(x + rng.uniform(-0.13, 0.13, len(y)), y, s=26, color=col,
                   edgecolor="#fcfcfb", linewidth=1.0, zorder=3, label=f)
        stats.append((x, st.mean(y), st.stdev(y)))
    lo = min(min(v) for v in infl.values()); hi = max(max(v) for v in infl.values())
    ax.set_ylim(lo - 0.10, hi + 0.30)
    for x, mu, sd in stats:
        ax.text(x, hi + 0.21, f"mean {mu:.3f}   sd {sd:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xlim(0.45, 2.55)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["W4A16", "NVFP4"], fontsize=9, color=INK)
    ax.set_ylabel("response tokens ÷ BF16 response tokens, same prompts", fontsize=8, color=MUTED)
    ax.set_title(f"Token inflation, per RL step (steps 1-{max(allsteps)})",
                 fontsize=9, color=INK, loc="left", pad=12)
    ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)

    fig.suptitle("Qwen3.5-9B on one RTX PRO 6000: decode profile and what 4-bit does to output length",
                 fontsize=11, color=INK, x=0.052, ha="left", y=0.965)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=200, facecolor="#fcfcfb")
    fig.savefig(a.out.with_suffix(".png"), dpi=200, facecolor="#fcfcfb")
    print("wrote", a.out, "and", a.out.with_suffix(".png"))

    # ---- the accompanying table --------------------------------------------
    print(f"\nTable (paired steps {paired[0]}-{paired[-1]}, identical prompts):")
    print(f"{'arm':>8}{'step s':>10}{'vs BF16':>10}{'resp tok':>11}{'inflation':>11}{'reward':>9}")
    base = st.mean(arms["BF16"][s]["step"] for s in paired)
    btok = st.mean(arms["BF16"][s]["rlen"] for s in paired)
    for n in arms:
        stp = st.mean(arms[n][s]["step"] for s in paired)
        tok = st.mean(arms[n][s]["rlen"] for s in paired)
        sc = st.mean(arms[n][s]["score"] for s in paired)
        print(f"{n:>8}{stp:10.1f}{base / stp:10.3f}{tok:11.0f}{tok / btok:11.3f}{sc:9.3f}")


if __name__ == "__main__":
    main()
