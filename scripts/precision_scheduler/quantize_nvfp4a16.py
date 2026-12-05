"""Build a weight-only NVFP4 (W4A16) checkpoint with llm-compressor, every Linear quantized.

    python quantize_nvfp4a16.py --model Qwen/Qwen3.5-4B \
        --calib-jsonl ~/ps_data/gsm8k_calib_nvfp4/calib.jsonl \
        --output-dir ~/models/Qwen3.5-4B-NVFP4A16

Why this and not quantize_nvfp4.py: that script uses ModelOpt's NVFP4_DEFAULT_CFG, which is W4A4
(activations quantized too). The question here is NVFP4 *weights* with BF16 *activations*, which is
the compressed-tensors ``NVFP4A16`` scheme: E2M1 weights in groups of 16 with FP8 group scales and an
FP32 global scale, no input quantization. vLLM maps that to ``CompressedTensorsW4A16Fp4`` and runs
it through the FP4 Marlin kernel. ModelOpt's only weight-only NVFP4 preset is MLP-only, which is
exactly the partial coverage we must avoid.

Targets every ``Linear`` in the language model: the GatedDeltaNet ``in_proj_*``/``out_proj``, the
full-attention ``q/k/v/o_proj`` and the MLP ``gate/up/down_proj``. Ignored: ``lm_head`` (tied to
the embedding) and the unused vision tower. GPTQ with calibration rather than round-to-nearest, so
the checkpoint reflects a realistic deployment rather than a worst case. Calibration rows are
GSM8K question + worked solution, rendered with the model's chat template, disjoint from the
evaluation prompts (see the manifest next to the JSONL).

Afterwards, verify coverage from the safetensors header (count ``*.weight_packed``), not from the
config's ignore list, and verify vLLM picks ``CompressedTensorsW4A16Fp4``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="BF16 checkpoint path or HF id")
    ap.add_argument("--calib-jsonl", type=Path, required=True, help='rows of {"messages": [...]}')
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--num-calibration-samples", type=int, default=256)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--dampening-frac", type=float, default=0.01)
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    chat_kwargs = {}
    if not getattr(tok, "chat_template", None):
        sidecar = Path(args.model) / "chat_template.jinja"
        chat_kwargs["chat_template"] = sidecar.read_text()

    rows = [json.loads(line) for line in args.calib_jsonl.read_text().splitlines() if line.strip()]
    rows = rows[: args.num_calibration_samples]
    texts = [
        tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False, **chat_kwargs)
        for r in rows
    ]
    ds = Dataset.from_dict({"text": texts})

    def tokenize(sample):
        return tok(
            sample["text"],
            padding=False,
            max_length=args.max_seq_length,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(tokenize, remove_columns=ds.column_names)
    lengths = [len(x) for x in ds["input_ids"]]
    print(f"[quant] {len(ds)} calibration samples, tokens min/mean/max "
          f"{min(lengths)}/{sum(lengths)/len(lengths):.0f}/{max(lengths)}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True
    )

    recipe = GPTQModifier(
        targets=["Linear"],
        ignore=["lm_head", "re:.*visual.*"],
        scheme="NVFP4A16",
        block_size=args.block_size,
        dampening_frac=args.dampening_frac,
    )

    # Pass the tokenizer as the processor: with a dataset given, oneshot otherwise calls
    # AutoProcessor on the model path, and for this multimodal architecture that pulls in the
    # video processor, which needs torchvision. The calibration set is already tokenized text.
    oneshot(
        model=model,
        processor=tok,
        dataset=ds,
        recipe=recipe,
        max_seq_length=args.max_seq_length,
        num_calibration_samples=len(ds),
        output_dir=str(args.output_dir),
        save_compressed=True,
    )

    # vLLM builds the HF processor from the model directory for this architecture; the base
    # snapshot's preprocessor configs make the saved directory self-contained.
    src = Path(args.model)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja"):
        if (src / name).is_file() and not (args.output_dir / name).is_file():
            shutil.copy(src / name, args.output_dir / name)
    tok.save_pretrained(args.output_dir)

    (args.output_dir / "QUANTIZATION_MANIFEST.json").write_text(
        json.dumps(
            {
                "base_model": str(args.model),
                "scheme": "NVFP4A16 (compressed-tensors nvfp4-pack-quantized, weights only)",
                "modifier": "GPTQModifier",
                "targets": ["Linear"],
                "ignore": ["lm_head", "re:.*visual.*"],
                "block_size": args.block_size,
                "dampening_frac": args.dampening_frac,
                "calibration": {
                    "jsonl": str(args.calib_jsonl),
                    "samples": len(ds),
                    "max_seq_length": args.max_seq_length,
                    "token_stats": {"min": min(lengths), "mean": sum(lengths) / len(lengths), "max": max(lengths)},
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(f"[quant] written to {args.output_dir}", flush=True)
    print("[quant] DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
