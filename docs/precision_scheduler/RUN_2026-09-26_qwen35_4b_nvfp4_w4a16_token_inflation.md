# RUN 2026-09-26: token inflation of NVFP4 weights (BF16 activations) on Qwen3.5-4B

Question: does replacing Qwen3.5-4B's weights with NVFP4, keeping activations in BF16 (the FP4 Marlin
weight-only path), change how many tokens the policy emits on GSM8K?

Answer: yes, by a lot. Pooled, the quantized model emits **1.46x** the tokens of BF16 on the same 256
prompts (95% bootstrap CI 1.30 to 1.65), it is longer on 174 of 256 prompts, and its cap-hit rate
rises from 5 to 29 of 256. The paired sign-flip test rejects "no change" at p < 1e-4. Because 29
responses were censored at the 24576 cap, 1.46x is a lower bound on the uncensored inflation.

## Setup

Standalone vLLM (`vllm-ps` @ 0cec0a62ee, precompiled cu130), no trainer, no LoRA, one engine per GPU
on the two RTX PRO 6000s, run in parallel. Driver: `scripts/precision_scheduler/token_inflation_rollout.py`;
comparison: `scripts/precision_scheduler/token_inflation_compare.py`. Data and raw rows:
`~/experiments/qwen35_4b_token_inflation/` (`bf16.jsonl`, `nvfp4_w4a16.jsonl`, `comparison.json`,
`token_inflation.png`).

| | BF16 cell (GPU 0) | NVFP4 cell (GPU 1) |
|---|---|---|
| checkpoint | `Qwen/Qwen3.5-4B` @ 851bf6e8 | `~/models/Qwen3.5-4B-NVFP4A16`, built here (below) |
| vLLM quantization | none | `compressed-tensors`, scheme `CompressedTensorsW4A16Fp4` (FP4 Marlin) |
| weights on GPU | 8.61 GiB | 3.91 GiB |

Both cells: the first 256 rows of `ps_data/gsm8k_messages_2048/train.parquet`, one sample each, no
groups, chat template with thinking on, prompts built by one tokenizer (digest `e0f58070d07b49cd` in
both summaries), temperature 1.0, top-p 1.0, top-k off, seed 42, response cap 24576, prompt cap 2048,
gmem 0.65, chunked prefill at 8192 tokens.

### The NVFP4 checkpoint

No usable weight-only NVFP4 Qwen3.5-4B exists on the hub. The one upload with the right scheme
(`p4b/qwen3.5-4b-chunky-NVFP4A16`) is a bitext chunk-alignment fine-tune: its embeddings match the
base but every layernorm differs, and it answers every GSM8K prompt with a 9-token `<answer>N</answer>`.
Its outputs are kept under `rejected_p4b_finetune/` as evidence only. Every other NVFP4 upload quantizes
activations too (W4A4), which is a different kernel and different numerics.

So the checkpoint was built with `scripts/precision_scheduler/quantize_nvfp4a16.py` in a separate
`~/quant-venv` (llm-compressor 0.14.0; installing it into the shared venv would have moved
transformers 5.9 to 5.17 and compressed-tensors 0.15 to 0.19 under the pinned vLLM): GPTQ, scheme
`NVFP4A16`, targets every `Linear`, ignore `lm_head` and the vision tower, block 128, dampening 0.01,
256 calibration rows of GSM8K question plus worked solution rendered with the chat template and
chosen disjoint from the 256 evaluation questions (`~/ps_data/gsm8k_calib_nvfp4/`). About 3 minutes
on one GPU.

Coverage was verified from the safetensors header, not the config: 248 `weight_packed` modules, which
is all twelve projection kinds (`linear_attn.in_proj_{qkv,z,b,a}`, `linear_attn.out_proj`,
`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`) in all 32 layers. Left in BF16: layernorms,
`q_norm`/`k_norm`, `linear_attn.conv1d`, embeddings, and the unused `mtp.*` head. Not MLP-only.

## Results

| | BF16 | NVFP4 W4A16 | ratio |
|---|---:|---:|---:|
| mean generation tokens | 4876 | 7136 | 1.464 |
| median | 2268 | 4450 | 1.96 |
| p90 | 10721 | 24576 (cap) | |
| cap hits (24576) | 5 | 29 | 5.8x |
| GSM8K accuracy | 0.875 | 0.797 | -0.078 |
| output tokens / s (one engine, 256 concurrent) | 2549 | 2821 | 1.11 |

Paired per prompt: geometric-mean ratio 1.56, median ratio 1.42, longer on 174, shorter on 77,
equal on 5. Sign-flip permutation on the paired log-ratio: p < 1e-4 (20000 permutations).

The inflation is not a tail-only effect. Every quantile from p10 up moves right (p10 723 to 938, p25
1030 to 1646, p50 2268 to 4450), and the p90 and above are pinned at the cap.

The outputs are coherent thinking traces in both cells; this is longer reasoning, not degeneration.
Accuracy drops 7.8 points alongside, so the extra tokens are not buying correctness.

## Caveats

- One seed, one sample per prompt, 256 prompts. The CI and the sign-flip test account for prompt
  sampling, not for a second seed.
- 29 of 256 NVFP4 responses were cut at the cap, so every NVFP4 length statistic is censored from
  above and the true inflation is larger than reported.
- The GSM8K scorer takes the last number in the final 2000 characters; a response that ends with a
  verification line such as "250 + 750 + 600 = 1600" is scored wrong even when it stated 250. Both
  cells are scored the same way, so the accuracy gap is fair, but the absolute accuracies are
  slightly deflated.
- The throughput column is one engine at 256 concurrent requests with a decode-heavy mix; it is not a
  TPOT measurement and should not be compared with the heatmaps.
- GPTQ with GSM8K calibration is one reasonable quantization; a different calibration set or
  quantizer (AWQ, more samples, longer sequences) would give a different checkpoint and could move the
  number in either direction.
