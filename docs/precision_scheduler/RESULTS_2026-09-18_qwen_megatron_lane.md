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

| quantity | bf16 | w4a16 | EMA |
|---|---|---|---|
| step s | 399.2 | 373.2 | **354.0** |
| generation s | 306.3 | 240.3 | 252.0 |
| log-prob s | 18.5 | 26.8 | 20.2 |
| update s | 57.3 | 82.8 | 63.1 |
| mean response tokens | 5104 | 7278 | 5614 |
| score | 0.827 | 0.778 | 0.795 |

| arm | step speedup vs bf16 | generation speedup | token inflation |
|---|---|---|---|
| w4a16 | 1.070 | 1.275 | 1.426 |
| EMA | **1.128** | 1.215 | **1.100** |

EMA over uniform w4a16: **1.054x**. Wall clock over the 11 paired steps: bf16 4392 s,
w4a16 4105 s, EMA 3894 s.

## Why uniform W4 disappoints

W4 decodes 1.82x faster per generated token (1.03 vs 1.88 ms/token) but emits 1.43x more tokens
for the same prompts. Those tokens are not free: log-prob and update time both grow by exactly
1.44x, the same factor. The two effects very nearly cancel, leaving a 1.07x whole-step speedup
from a 1.82x kernel win.

The calibration traces (128 distinct requests, no groups, per precision) locate the inflation in
the tail:

| precision | median | p90 | mean |
|---|---|---|---|
| bf16 | 2153 | 12996 | 4828 |
| w4a16 | 4254 | 24576 | 7210 |

Under uniform W4 at least a tenth of requests run to the cap without terminating.

## What the EMA policy does

It switches at a stable frontier of ~7000 generated tokens, taking 7-10 of 32 requests per step.
Those requests go on to a mean of 13000-17000 tokens, so it catches genuinely long generations
rather than switching speculatively; the other two thirds finish in bf16 and never inflate. That
buys 1.215x of the available 1.275x generation speedup while holding inflation to 1.100x instead
of 1.426x, which is where the whole-step win comes from.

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
- Single GPU, TP1, DP1, LoRA rank 16. No NVFP4 arm in this lane.
