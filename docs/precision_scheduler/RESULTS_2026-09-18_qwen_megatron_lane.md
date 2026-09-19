# Qwen3.5-9B RL-step lane on Megatron TP1 (pro6000, sm_120)

Run root `~/ps_runs/qwen_megatron`, launched with
`scripts/precision_scheduler/run_qwen_megatron_lane.sh`. One RTX PRO 6000 Blackwell, Megatron TP1,
batch 32 (8 prompts x 4 samples), prompt cap 2048, response cap 24576, GSM8K, seed 42, shuffle off,
so all three arms see identical prompts in identical order.

Two environment blockers had to be cleared first; see
`RUN_2026-09-17_megatron_on_pro6000.md` for the per-GPU token budget and the sm_120 cuDNN
attention limit that forces `ATTENTION_BACKEND=flash`.

## Headline

Steps 6-16, the five Megatron/TE warm-up steps excluded, means per step:

| quantity | bf16 | w4a16 | nvfp4 | EMA over w4 | EMA over nvfp4 |
|---|---|---|---|---|---|
| step s | 399.2 | 373.2 | **289.7** | 354.0 | 310.6 |
| generation s | 306.3 | 240.3 | 191.2 | 252.0 | 206.1 |
| mean response tokens | 5104 | 7278 | 5432 | 5614 | 5177 |
| score | 0.827 | 0.778 | 0.801 | 0.795 | 0.804 |

| arm | step speedup vs bf16 | generation speedup | token inflation |
|---|---|---|---|
| w4a16 | 1.070 | 1.275 | 1.426 |
| nvfp4 | **1.378** | 1.603 | 1.064 |
| EMA over w4 | 1.128 | 1.215 | 1.100 |
| EMA over nvfp4 | 1.285 | 1.486 | 1.014 |

**The scheduler helps over W4A16 and hurts over NVFP4.** Against uniform it is 1.128 vs 1.070 on
W4A16 (+5.4%) and 1.285 vs 1.378 on NVFP4 (-6.7%, i.e. 0.933x). The scheduler exists to trade
decode speedup for lower inflation; NVFP4 inflates only 1.064x, so there is nothing to buy and
every request held in bf16 merely decodes slower. It does push inflation to 1.014, the lowest of
any arm, which gains almost nothing.

**Practical conclusion for Qwen3.5-9B on this hardware: run NVFP4 uniformly and skip the
scheduler.** Tail scheduling pays when the shadow degrades generation behaviour. Choose a shadow
that does not and the problem it solves largely goes away.

## Why uniform W4A16 disappoints and NVFP4 does not

W4 decodes 1.82x faster per generated token (1.03 vs 1.88 ms/token) but emits 1.43x more tokens
for the same prompts. Those tokens are not free: log-prob and update time both grow by exactly
1.44x, the same factor. The two effects very nearly cancel, leaving a 1.07x whole-step speedup
from a 1.82x kernel win.

The calibration traces (128 distinct requests, no groups, per precision) locate the inflation in
the tail:

| precision | median | p90 | mean |
|---|---|---|---|
| bf16 | 2153 | 12996 | 4828 |
| nvfp4 | 2216 | 12880 | 4751 |
| w4a16 | 4254 | 24576 | 7210 |

Under uniform W4A16 at least a tenth of requests run to the cap without terminating. NVFP4's
distribution is indistinguishable from bf16 at every quantile. This is a rollout-only measurement
with no trainer involved, so it is unaffected by the FSDP2 deprecation and stands on its own.

NVFP4 and W4A16 decode at nearly the same speed -- 1.100 vs 1.032 ms/token here, matching the
heatmap medians of 1.450 and 1.460 -- so inflation is the only thing separating them. The likely
cause is group size: this NVFP4 checkpoint quantizes weights in groups of 16 against AutoRound's
128, and tracks the bf16 output distribution far more closely despite also quantizing activations.

This is consistent with, not a reversal of, the deprecated 2026-09-16 FSDP2 matrix, which already
put Qwen NVFP4 inflation at 1.10x against W4A16's 1.29x (at the 16384 cap). The 1.46x NVFP4
inflation figure in that deck was **Phi-4-mini**, a different model with a locally built
checkpoint. Format and checkpoint remain entangled: part of W4A16's 1.426x here may belong to the
AutoRound checkpoint rather than to W4A16 as a format.

## What the EMA policy does

Over W4A16 it switches at a stable frontier of ~7000 generated tokens, taking 7-10 of 32 requests per step.
Those requests go on to a mean of 13000-17000 tokens, so it catches genuinely long generations
rather than switching speculatively; the other two thirds finish in bf16 and never inflate. That
buys 1.215x of the available 1.275x generation speedup while holding inflation to 1.100x instead
of 1.426x, which is where the whole-step win comes from.

Over NVFP4 the same machinery, given the same cost model, settles somewhere entirely different: a
~1500-token frontier taking 12-29 of 32 requests. It opens by switching all 32 at ~250 tokens,
which is effectively uniform NVFP4, then pulls back. That is the correct response to a shadow with
no inflation penalty, and it still loses to simply running uniform NVFP4.

## The downstream slope is not optional

The first EMA attempt ran with `--downstream-slope 0`, the recipe default, which the lane never
set. With inflation priced at zero the policy switched 14 of 32 requests at a mean of 1499 tokens.
With the fitted slope it switches 2-10 requests at ~7000 tokens. Decision 10(c) already requires
refitting on Megatron rows before any EMA run; that run was discarded (kept as
`ema_w4a16_slope0_aborted`) and the stage rerun.

Fit via `cli.py fit-downstream --kind metrics --step-min 6 --step-max 16`:

| rows | s/token | intercept s | R2 | n |
|---|---|---|---|---|
| bf16 + w4a16 pooled | **5.77e-4** | -2.7 | 0.746 | 22 |
| bf16 only | 7.10e-4 | -24.6 | 0.763 | 11 |
| w4a16 only | 5.08e-4 | +13.4 | 0.595 | 11 |

The pooled fit is used: most data, the only near-zero intercept, and it agrees with the direct
measurement of (log-prob + update) / sampled tokens, 4.6e-4 under bf16 and 4.7e-4 under w4a16.
The archived pre-cap-change Megatron 9B fit was 8.67e-4.

## Caveats

- Reward is 0.827 / 0.778 / 0.795. With 8 prompts per step over 11 steps these gaps are not
  separable from noise; this lane was built to measure time, not quality.
- 16 steps is short. The EMA arm ran 21 (16 + 5 adaptation) but only steps 6-16 are paired
  against the baselines.
- Single GPU, TP1, DP1, LoRA rank 16.
- Score across all five arms spans 0.778-0.827, not separable from noise at this sample size.
- The NVFP4 EMA arm reuses the bf16 baseline and bf16 calibration, and the downstream slope fitted
  on bf16 + w4a16 rows. The slope is a trainer property, not a rollout-precision one (4.6e-4 vs
  4.7e-4 measured directly under the two precisions), so it transfers.
- `TpotGrid.from_heatmap_json` reads the quantized row from the fixed key `int4_tpot_ms`, so the
  NVFP4 cost model uses a derived `heatmap_nvfp4.json` with the NVFP4 row in that slot.
