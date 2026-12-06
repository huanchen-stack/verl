#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Train / held-out math parquets from public HF datasets (CPU only, needs HF hub access).

One parquet per call, rows in the verl message format the recipes read (``prompt`` = chat messages,
``data_source`` = the ``rewards.py`` dispatch key, ``reward_model.ground_truth``, ``extra_info.index``):

    prepare_math_sets.py gsm8k-test --out test.parquet [--limit N]
    prepare_math_sets.py math500    --out test.parquet [--limit 256 --seed 0]
    prepare_math_sets.py eurus      --out train.parquet --start 0 --limit 4096

* ``gsm8k-test``: openai/gsm8k ``main`` test split (1,319 rows), first ``--limit``; scored like the GSM8K train
  rows (``openai/gsm8k``: last number). Disjoint from every train slice ``prepare_gsm8k.py`` builds (train split).
* ``math500``: HuggingFaceH4/MATH-500, a fixed random ``--limit`` of 500 (``--seed``), standard Qwen boxed
  instruction, scored with math_verify (``math_verify``). Same construction as the ICLR rebuttal E6 set.
* ``eurus``: PRIME-RL/Eurus-2-RL-Data train, rows ``[start, start+limit)`` in file order, prompts verbatim (the
  dataset's own system prompt + user turn), scored with math_verify. Use disjoint ranges for train and held-out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

MATH_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def _row(messages: list[dict], answer: str, source: str, idx: int, **extra) -> dict:
    return {
        "data_source": source,
        "prompt": messages,
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(answer)},
        "extra_info": {"index": int(idx), **extra},
    }


def gsm8k_test(limit: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    n = len(ds) if limit <= 0 else min(limit, len(ds))
    out = []
    for i in range(n):
        answer = ds[i]["answer"].split("####")[-1].strip().replace(",", "")
        out.append(_row([{"role": "user", "content": ds[i]["question"]}], answer, "openai/gsm8k", i, split="test"))
    return out


def math500(limit: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    n = len(ds) if limit <= 0 else min(limit, len(ds))
    idx = sorted(random.Random(seed).sample(range(len(ds)), n))
    return [
        _row([{"role": "user", "content": ds[i]["problem"].strip() + MATH_SUFFIX}], ds[i]["answer"], "math_verify", i,
             split="test", level=ds[i].get("level"))
        for i in idx
    ]


def eurus(start: int, limit: int) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    table = pq.read_table(HfFileSystem().open("datasets/PRIME-RL/Eurus-2-RL-Data/train.parquet"))
    stop = min(start + limit, table.num_rows) if limit > 0 else table.num_rows
    frame = table.slice(start, stop - start).to_pandas()
    out = []
    for offset, r in enumerate(frame.itertuples(index=False)):
        out.append(
            _row([dict(m) for m in r.prompt], r.reward_model["ground_truth"], "math_verify", start + offset,
                 eurus_source=r.data_source)
        )
    return out


def write(rows: list[dict], out: Path) -> dict:
    import pandas as pd

    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    summary = {"rows": len(rows), "sha256": digest, "path": str(out)}
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("gsm8k-test")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="0 = all 1,319 rows")
    p = sub.add_parser("math500")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("eurus")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, required=True)
    args = ap.parse_args(argv)

    if args.kind == "gsm8k-test":
        rows = gsm8k_test(args.limit)
    elif args.kind == "math500":
        rows = math500(args.limit, args.seed)
    else:
        rows = eurus(args.start, args.limit)
    print(json.dumps(write(rows, args.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
