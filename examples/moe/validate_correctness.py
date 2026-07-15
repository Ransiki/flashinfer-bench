"""Validate public FlashInfer FP8 MoE against full and EP-sliced Torch references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.moe.common import write_json
from examples.moe.correctness import validate_public_moe_correctness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=512)
    parser.add_argument("--shard-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=2e-1)
    parser.add_argument("--atol", type=float, default=1e-1)
    parser.add_argument("--required-matched-ratio", type=float, default=0.85)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    result = validate_public_moe_correctness(
        device=args.device,
        seq_len=args.seq_len,
        num_experts=args.num_experts,
        top_k=args.top_k,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        shard_size=args.shard_size,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        required_matched_ratio=args.required_matched_ratio,
    )
    if args.output:
        write_json(result, args.output)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
