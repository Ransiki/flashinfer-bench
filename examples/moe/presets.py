"""Model-sourced and synthetic MoE benchmark coverage presets."""

from __future__ import annotations

from typing import Dict, List

from examples.moe.models import (
    DEEPSEEK_MODEL_SOURCE,
    QWEN_MODEL_SOURCE,
    W4A8_QUANTIZATION,
    MoeShape,
)


def _synthetic_coverage_shapes() -> tuple[MoeShape, ...]:
    shapes: List[MoeShape] = []

    # Sweep token count and top-k using full local expert residency.
    for top_k in (1, 2, 4, 8):
        shapes.append(
            MoeShape(
                seq_lens=(1, 16, 64),
                num_experts=16,
                top_k=top_k,
                num_local_experts=16,
                hidden_size=1024,
                intermediate_size=512,
                model_tag="synthetic-coverage",
                model_source="synthetic top-k and token-count coverage profile",
            )
        )

    # Routing balance changes workload data, not the mathematical definition.
    for routing_skew in (2.0, 8.0):
        shapes.append(
            MoeShape(
                seq_lens=(16,),
                num_experts=8,
                top_k=2,
                num_local_experts=8,
                hidden_size=1024,
                intermediate_size=512,
                routing_skew=routing_skew,
                model_tag="synthetic-routing",
                model_source="synthetic balanced-to-heavy routing coverage profile",
            )
        )

    # Sweep local expert subset sizes and offsets, including remote routes.
    for num_local_experts, offsets in ((1, (0, 7)), (2, (0, 3, 6)), (4, (0, 4))):
        for offset in offsets:
            shapes.append(
                MoeShape(
                    seq_lens=(16,),
                    num_experts=8,
                    top_k=2,
                    num_local_experts=num_local_experts,
                    local_expert_offset=offset,
                    hidden_size=1024,
                    intermediate_size=512,
                    model_tag="synthetic-ep-slice",
                    model_source="synthetic local expert subset and offset coverage profile",
                )
            )
    return tuple(shapes)


SYNTHETIC_COVERAGE_SHAPES = _synthetic_coverage_shapes()


PRESET_SHAPES: Dict[str, tuple[MoeShape, ...]] = {
    "smoke": (MoeShape(),),
    "correctness": (
        MoeShape(seq_lens=(1, 16)),
        MoeShape(
            seq_lens=(16,),
            num_experts=8,
            top_k=2,
            num_local_experts=4,
            local_expert_offset=0,
            model_tag="synthetic-ep-slice",
            model_source="synthetic EP correctness profile",
        ),
        MoeShape(
            seq_lens=(16,),
            num_experts=8,
            top_k=2,
            num_local_experts=4,
            local_expert_offset=4,
            model_tag="synthetic-ep-slice",
            model_source="synthetic EP correctness profile",
        ),
    ),
    "coverage": SYNTHETIC_COVERAGE_SHAPES
    + (
        MoeShape(
            seq_lens=(16,),
            num_experts=256,
            top_k=8,
            num_local_experts=8,
            hidden_size=7168,
            intermediate_size=2048,
            local_expert_offset=32,
            routing_skew=8.0,
            routing_bias_amplitude=0.1,
            routed_scaling_factor=2.5,
            routing_method="deepseek_v3",
            n_group=8,
            topk_group=4,
            model_tag="deepseek-v3-r1-routing-local-slice",
            model_source=DEEPSEEK_MODEL_SOURCE,
        ),
        MoeShape(
            seq_lens=(16,),
            num_experts=256,
            top_k=8,
            num_local_experts=8,
            hidden_size=7168,
            intermediate_size=2048,
            local_expert_offset=32,
            routing_skew=8.0,
            model_tag="deepseek-v3-r1-local-slice",
            model_source=DEEPSEEK_MODEL_SOURCE,
        ),
        MoeShape(
            seq_lens=(16,),
            num_experts=128,
            top_k=8,
            num_local_experts=8,
            hidden_size=4096,
            intermediate_size=1536,
            local_expert_offset=16,
            routing_skew=8.0,
            model_tag="qwen3-235b-a22b-local-slice",
            model_source=QWEN_MODEL_SOURCE,
        ),
    ),
    "nightly": SYNTHETIC_COVERAGE_SHAPES
    + (
        MoeShape(
            seq_lens=(1, 16, 64, 256),
            num_experts=256,
            top_k=8,
            num_local_experts=8,
            hidden_size=7168,
            intermediate_size=2048,
            local_expert_offset=32,
            routing_skew=8.0,
            routing_bias_amplitude=0.1,
            routed_scaling_factor=2.5,
            routing_method="deepseek_v3",
            n_group=8,
            topk_group=4,
            model_tag="deepseek-v3-r1-routing-local-slice",
            model_source=DEEPSEEK_MODEL_SOURCE,
        ),
        MoeShape(
            seq_lens=(1, 16, 64, 256),
            num_experts=256,
            top_k=8,
            num_local_experts=8,
            hidden_size=7168,
            intermediate_size=2048,
            local_expert_offset=32,
            routing_skew=8.0,
            model_tag="deepseek-v3-r1-local-slice",
            model_source=DEEPSEEK_MODEL_SOURCE,
        ),
        MoeShape(
            seq_lens=(1, 16, 64, 256),
            num_experts=128,
            top_k=8,
            num_local_experts=8,
            hidden_size=4096,
            intermediate_size=1536,
            local_expert_offset=16,
            routing_skew=8.0,
            model_tag="qwen3-235b-a22b-local-slice",
            model_source=QWEN_MODEL_SOURCE,
        ),
    ),
    "w4a8-smoke": (
        MoeShape(
            quantization=W4A8_QUANTIZATION,
            model_tag="synthetic-w4a8-smoke",
            model_source="synthetic MXFP4 x MXFP8 smoke profile",
        ),
    ),
    "w4a8": (
        MoeShape(
            seq_lens=(1, 16, 64),
            quantization=W4A8_QUANTIZATION,
            model_tag="synthetic-w4a8-coverage",
            model_source="synthetic MXFP4 x MXFP8 token-count coverage profile",
        ),
        MoeShape(
            seq_lens=(16,),
            num_experts=256,
            top_k=8,
            num_local_experts=8,
            hidden_size=7168,
            intermediate_size=2048,
            local_expert_offset=32,
            routing_skew=8.0,
            routing_bias_amplitude=0.1,
            routed_scaling_factor=2.5,
            routing_method="deepseek_v3",
            n_group=8,
            topk_group=4,
            quantization=W4A8_QUANTIZATION,
            model_tag="deepseek-v3-r1-w4a8-routing-local-slice",
            model_source=DEEPSEEK_MODEL_SOURCE,
        ),
    ),
}
