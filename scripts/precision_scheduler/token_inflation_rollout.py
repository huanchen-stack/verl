"""Token-inflation probe: one precision, one GPU, N GSM8K prompts at a fixed response cap.

    python token_inflation_rollout.py --model Qwen/Qwen3.5-4B --label bf16 --out-dir DIR
    python token_inflation_rollout.py --model p4b/qwen3.5-4b-chunky-NVFP4A16 --label nvfp4_w4a16 --out-dir DIR

Standalone vLLM, no trainer and no LoRA: the question is whether quantizing the weights changes
how many tokens the policy emits, which is a property of generation alone. This deliberately does
NOT go through verl, because there the rollout weights are streamed in from the BF16 trainer and a
natively quantized checkpoint would be overwritten (that is what the dual-precision shadow exists
for). Loading the quantized checkpoint directly is also the only way to exercise the real
weight-only kernel: NVFP4 weights with BF16 activations through FP4 Marlin
(``CompressedTensorsW4A16Fp4``, selected when the checkpoint declares no input-activation quant).

Both cells read the same prompts in the same order with the same seed and sampling parameters, so
the comparison is paired per prompt. Writes one JSONL row per request plus a summary JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint path or HF id")
    ap.add_argument("--label", required=True, help="cell name, e.g. bf16 / nvfp4_w4a16")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path.home() / "ps_data/gsm8k_messages_2048/train.parquet")
    ap.add_argument("--requests", type=int, default=256, help="distinct prompts, one sample each")
    ap.add_argument("--response-cap", type=int, default=24576)
    ap.add_argument("--prompt-cap", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.60)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument(
        "--max-num-batched-tokens", type=int, default=8192,
        help="chunked-prefill budget; bounds the GatedDeltaNet chunk-kernel workspace, which is "
             "allocated outside vLLM's KV budget and OOMed BF16 at gmem 0.85 with an unbounded batch",
    )
    ap.add_argument("--enable-thinking", type=int, default=1)
    ap.add_argument(
        "--tokenizer",
        help=(
            "tokenizer directory; defaults to --model. Point both cells at ONE directory so the "
            "prompt strings are byte-identical and the token comparison is paired."
        ),
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.out_dir / f"{args.label}.jsonl"
    summary_path = args.out_dir / f"{args.label}.summary.json"

    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, str(Path.home() / "verl-ps/examples/precision_scheduler"))
    from rewards import compute_score  # noqa: E402

    frame = pd.read_parquet(args.data)
    if len(frame) < args.requests:
        raise SystemExit(f"{args.data} has {len(frame)} rows, need {args.requests}")
    frame = frame.iloc[: args.requests]

    # AutoTokenizer, not AutoProcessor: Qwen3.5 is registered as a conditional-generation
    # (multimodal) architecture, and asking for the processor makes transformers look for an image
    # processor the text-only quantized upload does not ship.
    tok_dir = args.tokenizer or args.model
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    kwargs = {"enable_thinking": bool(args.enable_thinking)}
    # Qwen3.5 ships the chat template as a sidecar chat_template.jinja rather than a
    # tokenizer_config.json key, and transformers does not always pick it up.
    if not getattr(tok, "chat_template", None):
        sidecar = Path(tok_dir) / "chat_template.jinja"
        if not sidecar.is_file():
            raise SystemExit(f"{tok_dir} has no chat_template and no chat_template.jinja")
        kwargs["chat_template"] = sidecar.read_text()
        print(f"[{args.label}] chat template loaded from {sidecar}", flush=True)
    prompts, truths, sources = [], [], []
    for _, row in frame.iterrows():
        messages = [dict(m) for m in row["prompt"]]
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **kwargs
        )
        prompts.append(text)
        truths.append(row["reward_model"]["ground_truth"])
        sources.append(row["data_source"])

    import hashlib

    prompt_digest = hashlib.sha256("\x00".join(prompts).encode()).hexdigest()[:16]
    print(f"[{args.label}] {len(prompts)} prompts, sha256[:16]={prompt_digest}", flush=True)
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    if max(lengths) > args.prompt_cap:
        raise SystemExit(f"prompt of {max(lengths)} tokens exceeds --prompt-cap {args.prompt_cap}")

    # vLLM also builds the HF *processor* (image/video preprocessing) for this conditional-generation
    # architecture, and reads it from the tokenizer path. The quantized upload ships no
    # preprocessor_config.json, so point vLLM's tokenizer at the base snapshot, which has one.
    # Same vocab either way (verified byte-identical), so generation is unaffected.
    llm = LLM(
        model=args.model,
        tokenizer=str(tok_dir),
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=args.response_cap + args.prompt_cap,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_chunked_prefill=True,
        seed=args.seed,
        enforce_eager=False,
    )
    quant = llm.llm_engine.vllm_config.model_config.quantization
    print(f"[{args.label}] vllm quantization = {quant!r}", flush=True)

    params = SamplingParams(
        n=1,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.response_cap,
        seed=args.seed,
    )

    started = time.perf_counter()
    outputs = llm.generate(prompts, params)
    wall = time.perf_counter() - started

    total_out = 0
    capped = 0
    scored = 0.0
    with rows_path.open("w") as handle:
        for i, out in enumerate(outputs):
            comp = out.outputs[0]
            n_out = len(comp.token_ids)
            total_out += n_out
            finish = comp.finish_reason
            if finish == "length":
                capped += 1
            reward = compute_score(sources[i], comp.text, truths[i])
            scored += float(reward["score"])
            handle.write(
                json.dumps(
                    {
                        "index": int(frame.iloc[i]["extra_info"]["index"])
                        if "index" in dict(frame.iloc[i]["extra_info"])
                        else i,
                        "prompt_tokens": len(out.prompt_token_ids),
                        "generation_tokens": n_out,
                        "finish_reason": finish,
                        "score": float(reward["score"]),
                        "ground_truth": str(truths[i]),
                        "text": comp.text,
                    }
                )
                + "\n"
            )

    n = len(outputs)
    summary = {
        "label": args.label,
        "model": args.model,
        "vllm_quantization": quant,
        "requests": n,
        "response_cap": args.response_cap,
        "total_generation_tokens": total_out,
        "mean_generation_tokens": total_out / n,
        "cap_hits": capped,
        "mean_score": scored / n,
        "wall_seconds": wall,
        "output_tokens_per_second": total_out / wall,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed": args.seed,
            "n": 1,
        },
        "enable_thinking": bool(args.enable_thinking),
        "tokenizer": str(tok_dir),
        "prompt_tokens_total": int(sum(lengths)),
        "prompt_sha256": prompt_digest,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[{args.label}] " + json.dumps({k: v for k, v in summary.items() if k != "sampling"}), flush=True)
    print(f"[{args.label}] DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
