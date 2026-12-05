"""Paired comparison of two token_inflation_rollout.py cells: does the quantized policy emit more tokens?

    python token_inflation_compare.py --dir ~/experiments/qwen35_4b_token_inflation \
        --base bf16 --quant nvfp4_w4a16

Both cells saw the same prompts in the same order with the same seed, so rows pair by index. Reports
pooled and per-prompt statistics, the length distribution, cap hits and accuracy, and a
sign-flip permutation test on the paired log-ratio so the inflation number carries a p-value
rather than being read off two means of a heavy-tailed distribution. Writes comparison.json and
a figure next to the cells.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def load(path: Path) -> dict[int, dict]:
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[int(r["index"])] = r
    return rows


def quantiles(xs: list[float], qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)) -> dict[str, float]:
    s = sorted(xs)
    out = {}
    for q in qs:
        k = (len(s) - 1) * q
        lo, hi = math.floor(k), math.ceil(k)
        out[f"p{int(q*100)}"] = s[lo] + (s[hi] - s[lo]) * (k - lo)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--base", default="bf16")
    ap.add_argument("--quant", default="nvfp4_w4a16")
    ap.add_argument("--permutations", type=int, default=20000)
    args = ap.parse_args()

    b = load(args.dir / f"{args.base}.jsonl")
    q = load(args.dir / f"{args.quant}.jsonl")
    keys = sorted(set(b) & set(q))
    if len(keys) != len(b) or len(keys) != len(q):
        print(f"WARNING: pairing {len(keys)} of {len(b)} / {len(q)} rows")
    bl = [b[k]["generation_tokens"] for k in keys]
    ql = [q[k]["generation_tokens"] for k in keys]
    n = len(keys)

    pooled_ratio = sum(ql) / sum(bl)
    per_prompt_ratio = [ql[i] / bl[i] for i in range(n)]
    log_ratio = [math.log(r) for r in per_prompt_ratio]
    mean_log = sum(log_ratio) / n
    geo_ratio = math.exp(mean_log)

    # Sign-flip permutation test on the paired log-ratio (H0: quantization does not change length).
    rng = random.Random(20260926)
    observed = abs(mean_log)
    hits = 0
    for _ in range(args.permutations):
        s = sum(lr if rng.random() < 0.5 else -lr for lr in log_ratio) / n
        if abs(s) >= observed:
            hits += 1
    p_value = (hits + 1) / (args.permutations + 1)

    # Bootstrap CI on the pooled ratio (resample prompts).
    boots = []
    for _ in range(5000):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(ql[i] for i in idx) / sum(bl[i] for i in idx))
    boots.sort()
    ci = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))])

    b_cap = sum(1 for k in keys if b[k]["finish_reason"] == "length")
    q_cap = sum(1 for k in keys if q[k]["finish_reason"] == "length")
    b_acc = sum(b[k]["score"] for k in keys) / n
    q_acc = sum(q[k]["score"] for k in keys) / n
    longer = sum(1 for i in range(n) if ql[i] > bl[i])
    shorter = sum(1 for i in range(n) if ql[i] < bl[i])

    summary = {
        "base": args.base,
        "quant": args.quant,
        "n_pairs": n,
        "base_total_tokens": sum(bl),
        "quant_total_tokens": sum(ql),
        "base_mean_tokens": sum(bl) / n,
        "quant_mean_tokens": sum(ql) / n,
        "pooled_ratio_quant_over_base": pooled_ratio,
        "pooled_ratio_bootstrap_95ci": ci,
        "geometric_mean_per_prompt_ratio": geo_ratio,
        "median_per_prompt_ratio": quantiles(per_prompt_ratio)["p50"],
        "paired_signflip_p_value": p_value,
        "prompts_where_quant_longer": longer,
        "prompts_where_quant_shorter": shorter,
        "base_quantiles": quantiles([float(x) for x in bl]),
        "quant_quantiles": quantiles([float(x) for x in ql]),
        "base_cap_hits": b_cap,
        "quant_cap_hits": q_cap,
        "base_accuracy": b_acc,
        "quant_accuracy": q_acc,
    }
    (args.dir / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"pairs: {n}")
    print(f"mean generation tokens   {args.base}: {summary['base_mean_tokens']:.1f}   {args.quant}: {summary['quant_mean_tokens']:.1f}")
    print(f"pooled ratio quant/base  {pooled_ratio:.3f}   95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"per-prompt ratio         geo-mean {geo_ratio:.3f}   median {summary['median_per_prompt_ratio']:.3f}   sign-flip p={p_value:.4f}")
    print(f"quant longer on {longer}/{n} prompts, shorter on {shorter}/{n}")
    print(f"cap hits ({args.base}/{args.quant}): {b_cap}/{q_cap}    accuracy: {b_acc:.3f}/{q_acc:.3f}")
    bq, qq = summary["base_quantiles"], summary["quant_quantiles"]
    print("quantile  " + "  ".join(f"{k:>7}" for k in bq))
    print(f"{args.base:9} " + "  ".join(f"{bq[k]:7.0f}" for k in bq))
    print(f"{args.quant:9} " + "  ".join(f"{qq[k]:7.0f}" for k in qq))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        for xs, label in ((bl, args.base), (ql, args.quant)):
            s = sorted(xs)
            ax.step(s, [i / len(s) for i in range(1, len(s) + 1)], where="post", label=label)
        ax.set_xscale("log")
        ax.set_xlabel("generation tokens (log)")
        ax.set_ylabel("fraction of prompts <= x")
        ax.set_title("response length ECDF, 256 GSM8K prompts, cap 24576")
        ax.legend()
        ax = axes[1]
        ax.scatter(bl, ql, s=10, alpha=0.6)
        lim = [min(min(bl), min(ql)) * 0.8, max(max(bl), max(ql)) * 1.2]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(f"{args.base} tokens")
        ax.set_ylabel(f"{args.quant} tokens")
        ax.set_title(f"paired per prompt, pooled ratio {pooled_ratio:.3f}")
        fig.tight_layout()
        fig.savefig(args.dir / "token_inflation.png", dpi=130)
        print(f"figure: {args.dir / 'token_inflation.png'}")
    except Exception as e:  # pragma: no cover
        print(f"(no figure: {type(e).__name__}: {e})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
