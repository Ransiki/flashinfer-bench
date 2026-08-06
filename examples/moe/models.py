"""Typed configuration and naming for MoE trace generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


BLOCK_SIZE = 128
FP8_QUANTIZATION = "fp8_block_scale"
W4A8_QUANTIZATION = "w4a8_mxfp4_mxfp8"

DEEPSEEK_MODEL_SOURCE = (
    "deepseek-ai/DeepSeek-V3 config.json: hidden_size=7168, "
    "moe_intermediate_size=2048, n_routed_experts=256, "
    "num_experts_per_tok=8, routed_scaling_factor=2.5"
)
QWEN_MODEL_SOURCE = (
    "Qwen/Qwen3-235B-A22B config.json: hidden_size=4096, "
    "moe_intermediate_size=1536, num_experts=128, num_experts_per_tok=8"
)


@dataclass(frozen=True)
class MoeShape:
    seq_lens: tuple[int, ...] = (16,)
    num_experts: int = 8
    top_k: int = 2
    num_local_experts: int = 8
    hidden_size: int = 1024
    intermediate_size: int = 512
    local_expert_offset: int = 0
    routing_skew: float = 0.0
    routing_bias_amplitude: float = 0.0
    routed_scaling_factor: float = 1.0
    routing_method: str = "default"
    n_group: Optional[int] = None
    topk_group: Optional[int] = None
    quantization: str = FP8_QUANTIZATION
    model_tag: str = "synthetic"
    model_source: str = "synthetic smoke profile"

    @property
    def gemm1_out_size(self) -> int:
        return 2 * self.intermediate_size

    @property
    def num_hidden_blocks(self) -> int:
        return self.hidden_size // BLOCK_SIZE

    @property
    def num_intermediate_blocks(self) -> int:
        return self.intermediate_size // BLOCK_SIZE

    @property
    def num_gemm1_out_blocks(self) -> int:
        return self.gemm1_out_size // BLOCK_SIZE

    def validate(self) -> None:
        if not self.seq_lens or any(seq_len <= 0 for seq_len in self.seq_lens):
            raise ValueError("seq_lens must contain only positive values")
        if self.num_experts <= 0 or self.num_local_experts <= 0:
            raise ValueError("expert counts must be positive")
        if self.top_k <= 0 or self.top_k >= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts)")
        if self.num_local_experts > self.num_experts:
            raise ValueError("num_local_experts must not exceed num_experts")
        if self.local_expert_offset < 0:
            raise ValueError("local_expert_offset must be non-negative")
        if self.local_expert_offset + self.num_local_experts > self.num_experts:
            raise ValueError("local_expert_offset + num_local_experts must not exceed num_experts")
        if self.hidden_size % BLOCK_SIZE or self.intermediate_size % BLOCK_SIZE:
            raise ValueError(f"hidden_size and intermediate_size must be divisible by {BLOCK_SIZE}")
        if self.routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be positive")
        if self.routing_bias_amplitude < 0:
            raise ValueError("routing_bias_amplitude must be non-negative")
        if self.routing_method not in {"default", "deepseek_v3"}:
            raise ValueError("routing_method must be 'default' or 'deepseek_v3'")
        if self.quantization not in {FP8_QUANTIZATION, W4A8_QUANTIZATION}:
            raise ValueError("unsupported MoE quantization")
        if self.routing_method == "default":
            if self.n_group is not None or self.topk_group is not None:
                raise ValueError("default routing does not accept grouped-routing parameters")
            return
        if self.n_group is None or self.topk_group is None:
            raise ValueError("deepseek_v3 routing requires n_group and topk_group")
        if self.n_group <= 0 or self.num_experts % self.n_group:
            raise ValueError("n_group must divide num_experts")
        if self.num_experts // self.n_group < 2:
            raise ValueError("each DeepSeek expert group must contain at least two experts")
        if self.topk_group <= 0 or self.topk_group > self.n_group:
            raise ValueError("topk_group must be in [1, n_group]")
        if self.top_k > self.topk_group * (self.num_experts // self.n_group):
            raise ValueError("selected DeepSeek groups must contain at least top_k experts")


def definition_name(shape: MoeShape) -> str:
    if shape.routing_method == "deepseek_v3":
        routing = f"ds_routing_topk{shape.top_k}_ng{shape.n_group}_kg{shape.topk_group}"
    else:
        routing = f"default_routing_topk{shape.top_k}"
    quantization = (
        "w4a8_mxfp4_mxfp8" if shape.quantization == W4A8_QUANTIZATION else "fp8_block_scale"
    )
    return (
        f"moe_{quantization}_{routing}"
        f"_ne{shape.num_experts}"
        f"_e{shape.num_local_experts}"
        f"_h{shape.hidden_size}"
        f"_i{shape.intermediate_size}"
    )
