"""Generate a portable public FlashInfer FP8 MoE trace-set."""

from __future__ import annotations

import argparse
from pathlib import Path

from examples.moe.common import create_trace_set, create_trace_set_from_shapes, parse_seq_lens
from examples.moe.models import FP8_QUANTIZATION, W4A8_QUANTIZATION, MoeShape
from examples.moe.presets import PRESET_SHAPES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tmp/moe-trace"))
    parser.add_argument(
        "--preset",
        action="append",
        choices=sorted(PRESET_SHAPES.keys()),
        help="Named workload preset. Can be repeated. If omitted, manual shape args are used.",
    )
    parser.add_argument("--list-presets", action="store_true")
    parser.add_argument("--seq-len", action="append")
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--num-local-experts", type=int, default=8)
    parser.add_argument("--local-expert-offset", type=int, default=0)
    parser.add_argument("--routing-skew", type=float, default=0.0)
    parser.add_argument("--routing-bias-amplitude", type=float, default=0.0)
    parser.add_argument("--routing-method", choices=("default", "deepseek_v3"), default="default")
    parser.add_argument("--n-group", type=int)
    parser.add_argument("--topk-group", type=int)
    parser.add_argument("--routed-scaling-factor", type=float, default=1.0)
    parser.add_argument(
        "--quantization", choices=(FP8_QUANTIZATION, W4A8_QUANTIZATION), default=FP8_QUANTIZATION
    )
    parser.add_argument(
        "--quantization-device",
        default="cuda:0",
        help="CUDA device used only to create MXFP4/MXFP8 workload tensors.",
    )
    parser.add_argument("--hidden-size", type=int, default=1024)
    parser.add_argument("--intermediate-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.list_presets:
        for name in sorted(PRESET_SHAPES):
            print(name)
        return

    if args.preset:
        shapes = [shape for name in args.preset for shape in PRESET_SHAPES[name]]
        out = create_trace_set_from_shapes(
            args.out,
            shapes,
            seed=args.seed,
            overwrite=args.overwrite,
            quantization_device=args.quantization_device,
        )
        print(out)
        return

    shape = MoeShape(
        seq_lens=parse_seq_lens(args.seq_len or ["16"]),
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_local_experts=args.num_local_experts,
        local_expert_offset=args.local_expert_offset,
        routing_skew=args.routing_skew,
        routing_bias_amplitude=args.routing_bias_amplitude,
        routing_method=args.routing_method,
        n_group=args.n_group,
        topk_group=args.topk_group,
        routed_scaling_factor=args.routed_scaling_factor,
        quantization=args.quantization,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
    )
    out = create_trace_set(
        args.out,
        shape,
        seed=args.seed,
        overwrite=args.overwrite,
        quantization_device=args.quantization_device,
    )
    print(out)


if __name__ == "__main__":
    main()
