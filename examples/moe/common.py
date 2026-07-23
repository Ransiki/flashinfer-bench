"""Helpers for public FlashInfer low-precision MoE benchmarks.

This module deliberately avoids importing ``flashinfer`` or ``flashinfer_bench``.  The generated
trace-set is plain FlashInfer-Trace JSON plus safetensors payloads, so it is portable and does not
bind to this machine's private FlashInfer fork.
"""

from __future__ import annotations

import json
import os
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import safetensors.torch
import torch

from examples.moe.w4a8 import (
    W4A8_CUTLASS_SOLUTION_NAME,
    W4A8_QUANTIZATION,
    W4A8_SOLUTION_NAME,
    build_w4a8_cutlass_solution,
    build_w4a8_definition,
    build_w4a8_solution,
    build_w4a8_workload_tensors,
)


BLOCK_SIZE = 128
FP8_QUANTIZATION = "fp8_block_scale"
WORKLOAD_ACTIVATION_AMPLITUDE = 2.0
WORKLOAD_WEIGHT_AMPLITUDE = 1.0
SOLUTION_NAME = "flashinfer_fp8_block_scale_moe"
SOLUTION_AUTHOR = "baseline"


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
        if not self.seq_lens:
            raise ValueError("seq_lens must not be empty")
        if any(seq_len <= 0 for seq_len in self.seq_lens):
            raise ValueError("all seq_lens must be positive")
        if self.num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if self.num_local_experts <= 0:
            raise ValueError("num_local_experts must be positive")
        if self.top_k <= 0 or self.top_k >= self.num_experts:
            raise ValueError("top_k must be in [1, num_experts)")
        if self.num_local_experts > self.num_experts:
            raise ValueError("num_local_experts must not exceed num_experts")
        if self.local_expert_offset < 0:
            raise ValueError("local_expert_offset must be non-negative")
        if self.local_expert_offset + self.num_local_experts > self.num_experts:
            raise ValueError("local_expert_offset + num_local_experts must not exceed num_experts")
        if self.hidden_size % BLOCK_SIZE != 0:
            raise ValueError(f"hidden_size must be divisible by {BLOCK_SIZE}")
        if self.intermediate_size % BLOCK_SIZE != 0:
            raise ValueError(f"intermediate_size must be divisible by {BLOCK_SIZE}")
        if self.routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be positive")
        if self.routing_bias_amplitude < 0:
            raise ValueError("routing_bias_amplitude must be non-negative")
        if self.routing_method not in {"default", "deepseek_v3"}:
            raise ValueError("routing_method must be 'default' or 'deepseek_v3'")
        if self.quantization not in {FP8_QUANTIZATION, W4A8_QUANTIZATION}:
            raise ValueError(f"quantization must be {FP8_QUANTIZATION!r} or {W4A8_QUANTIZATION!r}")
        if self.routing_method == "default":
            if self.n_group is not None or self.topk_group is not None:
                raise ValueError("default routing does not accept grouped-routing parameters")
        else:
            if self.n_group is None or self.topk_group is None:
                raise ValueError("deepseek_v3 routing requires n_group and topk_group")
            if self.n_group <= 0 or self.num_experts % self.n_group != 0:
                raise ValueError("n_group must divide num_experts")
            if self.num_experts // self.n_group < 2:
                raise ValueError("each DeepSeek expert group must contain at least two experts")
            if self.topk_group <= 0 or self.topk_group > self.n_group:
                raise ValueError("topk_group must be in [1, n_group]")
            if self.top_k > self.topk_group * (self.num_experts // self.n_group):
                raise ValueError("selected DeepSeek groups must contain at least top_k experts")


DEEPSEEK_MODEL_SOURCE = (
    "deepseek-ai/DeepSeek-V3 config.json: hidden_size=7168, "
    "moe_intermediate_size=2048, n_routed_experts=256, "
    "num_experts_per_tok=8, routed_scaling_factor=2.5"
)
QWEN_MODEL_SOURCE = (
    "Qwen/Qwen3-235B-A22B config.json: hidden_size=4096, "
    "moe_intermediate_size=1536, num_experts=128, num_experts_per_tok=8"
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

    # Sweep routing balance without changing the mathematical definition.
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


REFERENCE_SOURCE = r"""
from __future__ import annotations

import torch


def _expand_3d_scales(scales: torch.Tensor, dim1: int, dim2: int) -> torch.Tensor:
    return (
        torch.repeat_interleave(torch.repeat_interleave(scales, 128, dim=1), 128, dim=2)
        .contiguous()[:, :dim1, :dim2]
    )


@torch.no_grad()
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
):
    seq_len, hidden_size = hidden_states.shape
    num_local_experts, gemm1_out_size, _ = gemm1_weights.shape
    intermediate_size = gemm1_out_size // 2
    if gemm1_out_size != 2 * intermediate_size:
        raise ValueError("SwiGLU reference requires gemm1_out_size == 2 * intermediate_size")

    hidden_scale = hidden_states_scale.to(torch.float32).transpose(0, 1).contiguous()
    hidden_scale = torch.repeat_interleave(hidden_scale, 128, dim=1)[:, :hidden_size]
    hidden = hidden_states.to(torch.float32) * hidden_scale

    gemm1_scale = _expand_3d_scales(gemm1_weights_scale.to(torch.float32), gemm1_out_size, hidden_size)
    gemm1 = gemm1_weights.to(torch.float32) * gemm1_scale

    gemm2_scale = _expand_3d_scales(gemm2_weights_scale.to(torch.float32), hidden_size, intermediate_size)
    gemm2 = gemm2_weights.to(torch.float32) * gemm2_scale

    logits = routing_logits.to(torch.float32) + routing_bias.to(torch.float32).reshape(1, -1)
    probs = torch.softmax(logits, dim=-1)
    weights, expert_idx = torch.topk(probs, k=int(top_k), dim=1, largest=True, sorted=False)
    weights = weights * float(routed_scaling_factor)

    output = torch.zeros((seq_len, hidden_size), dtype=torch.float32, device=hidden_states.device)
    local_start = int(local_expert_offset)
    for local_expert in range(num_local_experts):
        global_expert = local_start + local_expert
        selected = expert_idx == global_expert
        token_mask = selected.any(dim=1)
        if not token_mask.any():
            continue
        token_idx = torch.nonzero(token_mask, as_tuple=False).flatten()
        hidden_e = hidden.index_select(0, token_idx)
        fc1 = hidden_e.matmul(gemm1[local_expert].transpose(0, 1))
        x1, x2 = fc1[:, :intermediate_size], fc1[:, intermediate_size:]
        activated = torch.nn.functional.silu(x2) * x1
        expert_out = activated.matmul(gemm2[local_expert].transpose(0, 1))
        slot_weights = weights.index_select(0, token_idx)
        slot_mask = selected.index_select(0, token_idx).to(slot_weights.dtype)
        expert_weight = (slot_weights * slot_mask).sum(dim=1)
        output.index_add_(0, token_idx, expert_out * expert_weight.unsqueeze(1))

    return output.to(torch.bfloat16)
"""


DEEPSEEK_REFERENCE_SOURCE = r"""
from __future__ import annotations

import torch


def _expand_3d_scales(scales: torch.Tensor, dim1: int, dim2: int) -> torch.Tensor:
    return (
        torch.repeat_interleave(torch.repeat_interleave(scales, 128, dim=1), 128, dim=2)
        .contiguous()[:, :dim1, :dim2]
    )


@torch.no_grad()
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
):
    seq_len, hidden_size = hidden_states.shape
    num_local_experts, gemm1_out_size, _ = gemm1_weights.shape
    intermediate_size = gemm1_out_size // 2
    if gemm1_out_size != 2 * intermediate_size:
        raise ValueError("SwiGLU reference requires gemm1_out_size == 2 * intermediate_size")

    hidden_scale = hidden_states_scale.to(torch.float32).transpose(0, 1).contiguous()
    hidden_scale = torch.repeat_interleave(hidden_scale, 128, dim=1)[:, :hidden_size]
    hidden = hidden_states.to(torch.float32) * hidden_scale

    gemm1_scale = _expand_3d_scales(gemm1_weights_scale.to(torch.float32), gemm1_out_size, hidden_size)
    gemm1 = gemm1_weights.to(torch.float32) * gemm1_scale
    gemm2_scale = _expand_3d_scales(gemm2_weights_scale.to(torch.float32), hidden_size, intermediate_size)
    gemm2 = gemm2_weights.to(torch.float32) * gemm2_scale

    num_experts = routing_logits.shape[1]
    scores = torch.sigmoid(routing_logits.to(torch.float32))
    scores_with_bias = scores + routing_bias.to(torch.float32).reshape(1, -1)
    group_size = num_experts // int(n_group)
    grouped = scores_with_bias.view(seq_len, int(n_group), group_size)
    group_scores = torch.topk(grouped, k=2, dim=2, largest=True, sorted=False).values.sum(dim=2)
    selected_groups = torch.topk(
        group_scores, k=int(topk_group), dim=1, largest=True, sorted=False
    ).indices
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, selected_groups, 1.0)
    expert_mask = group_mask.unsqueeze(2).expand_as(grouped).reshape(seq_len, num_experts)
    pruned = scores_with_bias.masked_fill(expert_mask == 0, torch.finfo(torch.float32).min)
    expert_idx = torch.topk(
        pruned, k=int(top_k), dim=1, largest=True, sorted=False
    ).indices

    selected_mask = torch.zeros_like(scores)
    selected_mask.scatter_(1, expert_idx, 1.0)
    raw_weights = scores * selected_mask
    normalized_weights = raw_weights / (raw_weights.sum(dim=1, keepdim=True) + 1e-20)
    weights = normalized_weights.gather(1, expert_idx) * float(routed_scaling_factor)

    output = torch.zeros((seq_len, hidden_size), dtype=torch.float32, device=hidden_states.device)
    local_start = int(local_expert_offset)
    for local_expert in range(num_local_experts):
        global_expert = local_start + local_expert
        selected = expert_idx == global_expert
        token_mask = selected.any(dim=1)
        if not token_mask.any():
            continue
        token_idx = torch.nonzero(token_mask, as_tuple=False).flatten()
        hidden_e = hidden.index_select(0, token_idx)
        fc1 = hidden_e.matmul(gemm1[local_expert].transpose(0, 1))
        x1, x2 = fc1[:, :intermediate_size], fc1[:, intermediate_size:]
        activated = torch.nn.functional.silu(x2) * x1
        expert_out = activated.matmul(gemm2[local_expert].transpose(0, 1))
        slot_weights = weights.index_select(0, token_idx)
        slot_mask = selected.index_select(0, token_idx).to(slot_weights.dtype)
        expert_weight = (slot_weights * slot_mask).sum(dim=1)
        output.index_add_(0, token_idx, expert_out * expert_weight.unsqueeze(1))

    return output.to(torch.bfloat16)
"""


FLASHINFER_FP8_MOE_SOLUTION_PREAMBLE = r"""
from __future__ import annotations

import os
import re
import inspect
from importlib import metadata


_RUNTIME_VALIDATED = False


def _require_public_runtime(fn) -> None:
    global _RUNTIME_VALIDATED
    if _RUNTIME_VALIDATED:
        return
    blocked = [
        "FLASHINFER_PRIVATE_CUBIN_DIR",
        "FLASHINFER_PRIVATE_CUBINS_REPOSITORY",
    ]
    configured = [name for name in blocked if os.environ.get(name)]
    if configured:
        raise RuntimeError(
            "public FlashInfer benchmark forbids private cubin environment variables: "
            + ", ".join(configured)
        )
    if os.environ.get("FLASHINFER_NO_DOWNLOAD"):
        raise RuntimeError(
            "public FlashInfer benchmark expects online cubin resolution; "
            "unset FLASHINFER_NO_DOWNLOAD for this run"
        )
    version = metadata.version("flashinfer-python")
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    if match is None:
        raise RuntimeError(f"cannot parse flashinfer-python version: {version}")
    parsed = tuple(int(part) for part in match.groups())
    if parsed < (0, 6, 14):
        raise RuntimeError(
            "public FlashInfer MoE benchmark targets the latest release API; "
            f"flashinfer-python>=0.6.14 is required, found {version}"
        )
    _require_moe_signature(fn)
    _RUNTIME_VALIDATED = True


def _swiglu_activation_value() -> int:
    try:
        from flashinfer.tllm_enums import ActivationType

        return int(ActivationType.Swiglu)
    except Exception:
        return 3


def _require_moe_signature(fn) -> None:
    required = {
        "local_expert_offset",
        "local_num_experts",
        "routed_scaling_factor",
        "routing_method_type",
        "activation_type",
        "norm_topk_prob",
    }
    available = set(inspect.signature(fn).parameters)
    missing = sorted(required - available)
    if missing:
        raise RuntimeError(
            "incompatible flashinfer.fused_moe.trtllm_fp8_block_scale_moe signature; "
            "missing parameters: " + ", ".join(missing)
        )
"""


FLASHINFER_FP8_MOE_DEFAULT_RUN_SOURCE = r"""


def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
):
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe

    _require_public_runtime(trtllm_fp8_block_scale_moe)

    output = trtllm_fp8_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts=int(routing_logits.shape[1]),
        top_k=int(top_k),
        n_group=None,
        topk_group=None,
        intermediate_size=int(gemm2_weights.shape[2]),
        local_expert_offset=int(local_expert_offset),
        local_num_experts=int(gemm1_weights.shape[0]),
        routed_scaling_factor=float(routed_scaling_factor),
        routing_method_type=0,
        use_shuffled_weight=False,
        weight_layout=0,
        do_finalize=True,
        enable_pdl=None,
        tune_max_num_tokens=8192,
        activation_type=_swiglu_activation_value(),
        norm_topk_prob=False,
    )
    if isinstance(output, (list, tuple)):
        return output[0]
    return output
"""


FLASHINFER_FP8_MOE_DEEPSEEK_RUN_SOURCE = r"""
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale,
    gemm2_weights,
    gemm2_weights_scale,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
):
    from flashinfer.fused_moe import trtllm_fp8_block_scale_moe

    _require_public_runtime(trtllm_fp8_block_scale_moe)

    output = trtllm_fp8_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        gemm2_weights,
        gemm2_weights_scale,
        num_experts=int(routing_logits.shape[1]),
        top_k=int(top_k),
        n_group=int(n_group),
        topk_group=int(topk_group),
        intermediate_size=int(gemm2_weights.shape[2]),
        local_expert_offset=int(local_expert_offset),
        local_num_experts=int(gemm1_weights.shape[0]),
        routed_scaling_factor=float(routed_scaling_factor),
        routing_method_type=2,
        use_shuffled_weight=False,
        weight_layout=0,
        do_finalize=True,
        enable_pdl=None,
        tune_max_num_tokens=8192,
        activation_type=_swiglu_activation_value(),
        norm_topk_prob=True,
    )
    if isinstance(output, (list, tuple)):
        return output[0]
    return output
"""


FLASHINFER_FP8_MOE_SOLUTION_SOURCE = (
    FLASHINFER_FP8_MOE_SOLUTION_PREAMBLE + FLASHINFER_FP8_MOE_DEFAULT_RUN_SOURCE
)
FLASHINFER_FP8_MOE_DEEPSEEK_SOLUTION_SOURCE = (
    FLASHINFER_FP8_MOE_SOLUTION_PREAMBLE + FLASHINFER_FP8_MOE_DEEPSEEK_RUN_SOURCE
)


def _axis_const(value: int, description: str) -> Dict[str, Any]:
    return {"type": "const", "value": value, "description": description}


def _axis_var(description: str) -> Dict[str, Any]:
    return {"type": "var", "description": description}


def _tensor(shape: Optional[List[str]], dtype: str, description: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {"shape": shape, "dtype": dtype}
    if description:
        out["description"] = description
    return out


def build_definition(shape: MoeShape) -> Dict[str, Any]:
    shape.validate()
    if shape.quantization == W4A8_QUANTIZATION:
        return build_w4a8_definition(shape, definition_name(shape))
    definition = {
        "name": definition_name(shape),
        "op_type": "moe",
        "axes": {
            "seq_len": _axis_var("Sequence length, or number of routed tokens."),
            "num_experts": _axis_const(shape.num_experts, "Total number of global experts."),
            "num_local_experts": _axis_const(
                shape.num_local_experts, "Experts resident on this rank."
            ),
            "hidden_size": _axis_const(shape.hidden_size, "Hidden dimension."),
            "intermediate_size": _axis_const(
                shape.intermediate_size, "MoE intermediate dimension."
            ),
            "gemm1_out_size": _axis_const(
                shape.gemm1_out_size, "First GEMM output dimension, fixed to 2 * intermediate_size."
            ),
            "num_hidden_blocks": _axis_const(shape.num_hidden_blocks, "hidden_size / 128."),
            "num_intermediate_blocks": _axis_const(
                shape.num_intermediate_blocks, "intermediate_size / 128."
            ),
            "num_gemm1_out_blocks": _axis_const(
                shape.num_gemm1_out_blocks, "gemm1_out_size / 128."
            ),
        },
        "inputs": {
            "routing_logits": _tensor(
                ["seq_len", "num_experts"],
                "float32",
                "Default-routing logits before softmax and top-k selection.",
            ),
            "routing_bias": _tensor(
                ["num_experts"],
                "bfloat16",
                "Optional per-expert routing bias added to routing_logits.",
            ),
            "hidden_states": _tensor(
                ["seq_len", "hidden_size"],
                "float8_e4m3fn",
                "FP8 token activations using 128-column block scales.",
            ),
            "hidden_states_scale": _tensor(
                ["num_hidden_blocks", "seq_len"],
                "float32",
                "Block scales for hidden_states, transposed to FlashInfer layout.",
            ),
            "gemm1_weights": _tensor(
                ["num_local_experts", "gemm1_out_size", "hidden_size"],
                "float8_e4m3fn",
                "FP8 first-layer expert weights containing SwiGLU up and gate halves.",
            ),
            "gemm1_weights_scale": _tensor(
                ["num_local_experts", "num_gemm1_out_blocks", "num_hidden_blocks"],
                "float32",
                "128x128 block scales for gemm1_weights.",
            ),
            "gemm2_weights": _tensor(
                ["num_local_experts", "hidden_size", "intermediate_size"],
                "float8_e4m3fn",
                "FP8 second-layer expert projection weights.",
            ),
            "gemm2_weights_scale": _tensor(
                ["num_local_experts", "num_hidden_blocks", "num_intermediate_blocks"],
                "float32",
                "128x128 block scales for gemm2_weights.",
            ),
            "top_k": _tensor(None, "int32", "Number of selected experts per token."),
            "local_expert_offset": _tensor(
                None, "int32", "Global expert id of local expert index 0."
            ),
            "routed_scaling_factor": _tensor(
                None, "float32", "Scalar multiplier applied to selected routing probabilities."
            ),
        },
        "outputs": {
            "output": _tensor(
                ["seq_len", "hidden_size"],
                "bfloat16",
                "Final local MoE output after default routing, SwiGLU, and expert projection.",
            )
        },
        "reference": REFERENCE_SOURCE,
        "tags": [
            "fi_api:flashinfer.fused_moe.trtllm_fp8_block_scale_moe",
            "quantization:float8_e4m3fn",
            "routing:default",
            "activation:swiglu",
            "cubin:public-online",
            f"model:{shape.model_tag}",
            "scope:local-rank-slice",
        ],
        "description": (
            "FlashInfer FP8 block-scale MoE benchmark using public SwiGLU activation "
            "and online cubin resolution."
        ),
        "constraints": [
            "hidden_size % 128 == 0",
            "intermediate_size % 128 == 0",
            "gemm1_out_size == 2 * intermediate_size",
            "num_hidden_blocks * 128 == hidden_size",
            "num_intermediate_blocks * 128 == intermediate_size",
            "num_gemm1_out_blocks * 128 == gemm1_out_size",
        ],
    }
    if shape.routing_method == "deepseek_v3":
        definition["axes"]["n_group"] = _axis_const(
            int(shape.n_group), "Number of expert groups for DeepSeek routing."
        )
        definition["axes"]["topk_group"] = _axis_const(
            int(shape.topk_group), "Number of expert groups retained per token."
        )
        reordered_inputs: Dict[str, Dict[str, Any]] = {}
        for name, spec in definition["inputs"].items():
            if name == "local_expert_offset":
                reordered_inputs["n_group"] = _tensor(
                    None, "int32", "Number of expert groups for grouped routing."
                )
                reordered_inputs["topk_group"] = _tensor(
                    None, "int32", "Number of groups retained before global top-k."
                )
            reordered_inputs[name] = spec
        definition["inputs"] = reordered_inputs
        definition["reference"] = DEEPSEEK_REFERENCE_SOURCE
        definition["tags"] = [
            "routing:deepseek_v3" if tag == "routing:default" else tag for tag in definition["tags"]
        ]
        definition["description"] = (
            "FlashInfer FP8 block-scale MoE benchmark using DeepSeek-V3 sigmoid, "
            "correction-bias, and grouped top-k routing through the public API."
        )
        definition["outputs"]["output"][
            "description"
        ] = "Final local MoE output after DeepSeek-V3 routing, SwiGLU, and expert projection."
        definition["inputs"]["routing_logits"][
            "description"
        ] = "Routing logits consumed by sigmoid before grouped expert selection."
        definition["inputs"]["routing_bias"][
            "description"
        ] = "Per-expert correction bias used for DeepSeek grouped expert selection."
        definition["constraints"].extend(
            [
                "num_experts % n_group == 0",
                "topk_group <= n_group",
                "top_k <= topk_group * (num_experts // n_group)",
            ]
        )
    return definition


def solution_name_for_definition(definition_name: str, *, multi_definition: bool) -> str:
    if not multi_definition:
        return SOLUTION_NAME
    return f"{SOLUTION_NAME}__{definition_name}"


def build_solution(definition: Dict[str, Any], *, multi_definition: bool = False) -> Dict[str, Any]:
    if "w4a8_mxfp4_mxfp8" in definition["name"]:
        return build_w4a8_solution(definition, multi_definition=multi_definition)
    solution_name = solution_name_for_definition(
        definition["name"], multi_definition=multi_definition
    )
    is_deepseek = "ds_routing" in definition["name"]
    source = (
        FLASHINFER_FP8_MOE_DEEPSEEK_SOLUTION_SOURCE
        if is_deepseek
        else FLASHINFER_FP8_MOE_SOLUTION_SOURCE
    )
    return {
        "name": solution_name,
        "definition": definition["name"],
        "author": SOLUTION_AUTHOR,
        "spec": {
            "language": "python",
            "target_hardware": ["cuda"],
            "dependencies": ["flashinfer-python>=0.6.14"],
            "entry_point": "flashinfer_fp8_moe.py::run",
            "destination_passing_style": False,
        },
        "sources": [{"path": "flashinfer_fp8_moe.py", "content": source}],
        "description": (
            "Calls flashinfer.fused_moe.trtllm_fp8_block_scale_moe through the public API with "
            f"{'DeepSeek-V3 grouped' if is_deepseek else 'default'} routing, SwiGLU activation, "
            "and no private cubin parameters."
        ),
    }


def build_solutions(
    definition: Dict[str, Any], *, multi_definition: bool = False
) -> List[Dict[str, Any]]:
    primary = build_solution(definition, multi_definition=multi_definition)
    if "w4a8_mxfp4_mxfp8" not in definition["name"]:
        return [primary]
    return [primary, build_w4a8_cutlass_solution(definition, multi_definition=multi_definition)]


def _fp8_block_quant_1d(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, hidden_size = x_bf16.shape
    num_blocks = hidden_size // BLOCK_SIZE
    finfo = torch.finfo(torch.float8_e4m3fn)
    x_fp32 = x_bf16.to(torch.float32)
    x_fp8 = torch.empty_like(x_fp32, dtype=torch.float8_e4m3fn)
    scales = torch.empty((seq_len, num_blocks), dtype=torch.float32, device=x_bf16.device)

    for block_idx in range(num_blocks):
        col = slice(block_idx * BLOCK_SIZE, (block_idx + 1) * BLOCK_SIZE)
        block = x_fp32[:, col]
        amax = torch.amax(torch.abs(block), dim=1)
        scale = torch.where(amax > 0, amax / finfo.max, torch.ones_like(amax))
        x_fp8[:, col] = (block / scale.unsqueeze(1)).to(torch.float8_e4m3fn)
        scales[:, block_idx] = scale

    return x_fp8.contiguous(), scales.contiguous()


def dequantize_fp8_block_1d(x_fp8: torch.Tensor, kernel_scales: torch.Tensor) -> torch.Tensor:
    """Dequantize activations using the kernel's [hidden_blocks, tokens] scale layout."""
    if x_fp8.ndim != 2 or kernel_scales.ndim != 2:
        raise ValueError("activation and scale tensors must both be 2D")
    seq_len, hidden_size = x_fp8.shape
    if hidden_size % BLOCK_SIZE != 0:
        raise ValueError(f"hidden_size must be divisible by {BLOCK_SIZE}")
    expected_scale_shape = (hidden_size // BLOCK_SIZE, seq_len)
    if tuple(kernel_scales.shape) != expected_scale_shape:
        raise ValueError(
            f"activation scales must have shape {expected_scale_shape}, "
            f"got {tuple(kernel_scales.shape)}"
        )
    expanded = torch.repeat_interleave(
        kernel_scales.to(torch.float32).transpose(0, 1), BLOCK_SIZE, dim=1
    )
    return x_fp8.to(torch.float32) * expanded


def _fp8_block_quant_2d(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    *prefix, rows, cols = x_bf16.shape
    row_blocks = rows // BLOCK_SIZE
    col_blocks = cols // BLOCK_SIZE
    finfo = torch.finfo(torch.float8_e4m3fn)
    x_fp32 = x_bf16.to(torch.float32).contiguous()
    x_fp8 = torch.empty_like(x_fp32, dtype=torch.float8_e4m3fn)
    scales = torch.empty(
        (*prefix, row_blocks, col_blocks), dtype=torch.float32, device=x_bf16.device
    )

    for row_block in range(row_blocks):
        row = slice(row_block * BLOCK_SIZE, (row_block + 1) * BLOCK_SIZE)
        for col_block in range(col_blocks):
            col = slice(col_block * BLOCK_SIZE, (col_block + 1) * BLOCK_SIZE)
            block = x_fp32[..., row, col]
            amax = torch.amax(torch.abs(block), dim=(-1, -2))
            scale = torch.where(amax > 0, amax / finfo.max, torch.ones_like(amax))
            x_fp8[..., row, col] = (block / scale.unsqueeze(-1).unsqueeze(-1)).to(
                torch.float8_e4m3fn
            )
            scales[..., row_block, col_block] = scale

    return x_fp8.contiguous(), scales.contiguous()


def dequantize_fp8_block_2d(x_fp8: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize expert weights using [prefix..., row_blocks, col_blocks] scales."""
    if x_fp8.ndim < 2:
        raise ValueError("weight tensor must have at least two dimensions")
    *prefix, rows, cols = x_fp8.shape
    if rows % BLOCK_SIZE != 0 or cols % BLOCK_SIZE != 0:
        raise ValueError(f"weight rows and columns must be divisible by {BLOCK_SIZE}")
    expected_scale_shape = (*prefix, rows // BLOCK_SIZE, cols // BLOCK_SIZE)
    if tuple(scales.shape) != expected_scale_shape:
        raise ValueError(
            f"weight scales must have shape {expected_scale_shape}, got {tuple(scales.shape)}"
        )
    expanded = torch.repeat_interleave(
        torch.repeat_interleave(scales.to(torch.float32), BLOCK_SIZE, dim=-2), BLOCK_SIZE, dim=-1
    )
    return x_fp8.to(torch.float32) * expanded


def build_workload_tensors(
    shape: MoeShape, seq_len: int, seed: int, *, quantization_device: str = "cuda:0"
) -> Dict[str, torch.Tensor]:
    shape.validate()
    if shape.quantization == W4A8_QUANTIZATION:
        return build_w4a8_workload_tensors(shape, seq_len, seed, device=quantization_device)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    routing_logits = torch.randn(
        seq_len, shape.num_experts, dtype=torch.float32, generator=generator
    )
    if shape.routing_skew:
        local_start = shape.local_expert_offset
        local_end = local_start + shape.num_local_experts
        routing_logits[:, local_start:local_end] += float(shape.routing_skew)
    if shape.routing_bias_amplitude:
        routing_bias = shape.routing_bias_amplitude * torch.randn(
            shape.num_experts, dtype=torch.bfloat16, generator=generator
        )
    else:
        routing_bias = torch.zeros(shape.num_experts, dtype=torch.bfloat16)

    hidden_bf16 = WORKLOAD_ACTIVATION_AMPLITUDE * torch.randn(
        seq_len, shape.hidden_size, dtype=torch.bfloat16, generator=generator
    )
    hidden_states, hidden_scale_seq = _fp8_block_quant_1d(hidden_bf16)

    gemm1_bf16 = WORKLOAD_WEIGHT_AMPLITUDE * torch.randn(
        shape.num_local_experts,
        shape.gemm1_out_size,
        shape.hidden_size,
        dtype=torch.bfloat16,
        generator=generator,
    )
    gemm2_bf16 = WORKLOAD_WEIGHT_AMPLITUDE * torch.randn(
        shape.num_local_experts,
        shape.hidden_size,
        shape.intermediate_size,
        dtype=torch.bfloat16,
        generator=generator,
    )
    gemm1_weights, gemm1_weights_scale = _fp8_block_quant_2d(gemm1_bf16)
    gemm2_weights, gemm2_weights_scale = _fp8_block_quant_2d(gemm2_bf16)

    return {
        "routing_logits": routing_logits.contiguous(),
        "routing_bias": routing_bias.contiguous(),
        "hidden_states": hidden_states.contiguous(),
        "hidden_states_scale": hidden_scale_seq.transpose(0, 1).contiguous(),
        "gemm1_weights": gemm1_weights.contiguous(),
        "gemm1_weights_scale": gemm1_weights_scale.contiguous(),
        "gemm2_weights": gemm2_weights.contiguous(),
        "gemm2_weights_scale": gemm2_weights_scale.contiguous(),
    }


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _skew_tag(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def _workload_uuid(def_name: str, shape: MoeShape, seq_len: int, seed: int) -> str:
    return (
        f"{def_name}_s{seq_len}_off{shape.local_expert_offset}"
        f"_skew{_skew_tag(shape.routing_skew)}_seed{seed}"
    )


def create_trace_set(
    root: Path,
    shape: MoeShape,
    *,
    seed: int = 0,
    overwrite: bool = False,
    quantization_device: str = "cuda:0",
) -> Path:
    return create_trace_set_from_shapes(
        root, [shape], seed=seed, overwrite=overwrite, quantization_device=quantization_device
    )


def create_trace_set_from_shapes(
    root: Path,
    shapes: Iterable[MoeShape],
    *,
    seed: int = 0,
    overwrite: bool = False,
    quantization_device: str = "cuda:0",
) -> Path:
    shapes = tuple(shapes)
    if not shapes:
        raise ValueError("at least one MoeShape is required")
    for shape in shapes:
        shape.validate()

    root = Path(root)
    if root.exists() and any(root.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{root} already exists and is not empty; pass overwrite=True")
        import shutil

        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)

    workload_traces_by_definition: Dict[str, List[Dict[str, Any]]] = {}
    definition_names = {definition_name(shape) for shape in shapes}
    multi_definition = len(definition_names) > 1
    seen_definitions: set[str] = set()
    workload_index = 0

    for shape in shapes:
        definition = build_definition(shape)
        solutions = build_solutions(definition, multi_definition=multi_definition)
        if definition["name"] not in seen_definitions:
            write_json(definition, root / "definitions" / "moe" / f"{definition['name']}.json")
            for solution in solutions:
                write_json(
                    solution,
                    root
                    / "solutions"
                    / solution["author"]
                    / "moe"
                    / definition["name"]
                    / f"{solution['name']}.json",
                )
            seen_definitions.add(definition["name"])

        workload_traces = workload_traces_by_definition.setdefault(definition["name"], [])
        for seq_len in shape.seq_lens:
            workload_seed = seed + workload_index
            workload_index += 1
            workload_uuid = _workload_uuid(definition["name"], shape, seq_len, workload_seed)
            blob_rel = (
                Path("blob")
                / "workloads"
                / "moe"
                / definition["name"]
                / f"{workload_uuid}.safetensors"
            )
            blob_abs = root / blob_rel
            blob_abs.parent.mkdir(parents=True, exist_ok=True)
            tensors = build_workload_tensors(
                shape, seq_len=seq_len, seed=workload_seed, quantization_device=quantization_device
            )
            safetensors.torch.save_file(tensors, blob_abs)

            inputs: Dict[str, Dict[str, Any]] = {
                name: {"type": "safetensors", "path": str(blob_rel), "tensor_key": name}
                for name in tensors.keys()
            }
            inputs.update(
                {
                    "top_k": {"type": "scalar", "value": shape.top_k},
                    "local_expert_offset": {"type": "scalar", "value": shape.local_expert_offset},
                    "routed_scaling_factor": {
                        "type": "scalar",
                        "value": shape.routed_scaling_factor,
                    },
                }
            )
            if shape.routing_method == "deepseek_v3":
                inputs["n_group"] = {"type": "scalar", "value": shape.n_group}
                inputs["topk_group"] = {"type": "scalar", "value": shape.topk_group}
            workload = {
                "axes": {"seq_len": seq_len},
                "inputs": inputs,
                "uuid": workload_uuid,
                "tags": [
                    f"local_expert_offset:{shape.local_expert_offset}",
                    f"routing_skew:{shape.routing_skew:g}",
                    f"routing_bias_amplitude:{shape.routing_bias_amplitude:g}",
                    f"routing_method:{shape.routing_method}",
                    f"quantization:{shape.quantization}",
                    f"routed_scaling_factor:{shape.routed_scaling_factor:g}",
                    f"model:{shape.model_tag}",
                ],
            }
            workload_traces.append({"definition": definition["name"], "workload": workload})

    for definition_name_, rows in workload_traces_by_definition.items():
        write_jsonl(rows, root / "workloads" / "moe" / f"{definition_name_}.jsonl")

    solution_base_names = sorted(
        {
            name
            for shape in shapes
            for name in (
                (W4A8_SOLUTION_NAME, W4A8_CUTLASS_SOLUTION_NAME)
                if shape.quantization == W4A8_QUANTIZATION
                else (SOLUTION_NAME,)
            )
        }
    )
    write_json(
        {
            "presets": sorted(PRESET_SHAPES.keys()),
            "definitions": sorted(workload_traces_by_definition.keys()),
            "num_workloads": sum(len(rows) for rows in workload_traces_by_definition.values()),
            "solution_base_name": (
                solution_base_names[0] if len(solution_base_names) == 1 else "multiple"
            ),
            "solution_base_names": solution_base_names,
            "model_sources": sorted({shape.model_source for shape in shapes}),
            "coverage_dimensions": {
                "seq_lens": sorted({seq_len for shape in shapes for seq_len in shape.seq_lens}),
                "top_k": sorted({shape.top_k for shape in shapes}),
                "num_local_experts": sorted({shape.num_local_experts for shape in shapes}),
                "local_expert_offsets": sorted({shape.local_expert_offset for shape in shapes}),
                "routing_skew": sorted({shape.routing_skew for shape in shapes}),
                "routing_methods": sorted({shape.routing_method for shape in shapes}),
                "quantization": sorted({shape.quantization for shape in shapes}),
                "n_group": sorted({shape.n_group for shape in shapes if shape.n_group is not None}),
                "topk_group": sorted(
                    {shape.topk_group for shape in shapes if shape.topk_group is not None}
                ),
            },
            "scope": [
                "Fused FP8 block-scale and W4A8 MXFP4 x MXFP8 MoE through public FlashInfer APIs.",
                "Coverage uses local-rank expert slices; it does not claim full TP/EP runtime validation.",
                "Coverage includes default routing and DeepSeek-V3 sigmoid/grouped top-k routing.",
                "DeepSeek-V3 coverage uses non-zero correction bias and routed_scaling_factor=2.5.",
            ],
            "notes": [
                "Private cubin environment variables are rejected by the generated solution.",
                "Inputs match the public FlashInfer MoE fixture: activations use 2.0*randn and weights use randn.",
            ],
        },
        root / "metadata" / "moe_matrix.json",
    )
    return root


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _load_definitions(root: Path) -> Dict[str, Dict[str, Any]]:
    definitions = {}
    for path in sorted((root / "definitions").rglob("*.json")):
        definition = _load_json(path)
        definitions[definition["name"]] = definition
    return definitions


def _select_definition(root: Path, name: Optional[str]) -> Dict[str, Any]:
    definitions = _load_definitions(root)
    if name is not None:
        return definitions[name]
    candidates = [
        definition
        for definition in definitions.values()
        if definition["op_type"] == "moe"
        and (
            "moe_fp8_block_scale" in definition["name"]
            or "moe_w4a8_mxfp4_mxfp8" in definition["name"]
        )
    ]
    if len(candidates) != 1:
        raise ValueError(f"expected one MoE definition, found {len(candidates)}")
    return candidates[0]


def _select_workload(root: Path, definition: Dict[str, Any], uuid: Optional[str]) -> Dict[str, Any]:
    workloads = []
    for path in sorted((root / "workloads").rglob("*.jsonl")):
        for trace in _load_jsonl(path):
            if trace["definition"] == definition["name"]:
                workloads.append(trace["workload"])
    if uuid is not None:
        matches = [workload for workload in workloads if workload["uuid"] == uuid]
        if len(matches) != 1:
            raise ValueError(f"expected one workload uuid={uuid!r}, found {len(matches)}")
        return matches[0]
    if len(workloads) != 1:
        raise ValueError(f"expected one workload for {definition['name']}, found {len(workloads)}")
    return workloads[0]


def list_benchmark_targets(
    root: Path, definition_name: Optional[str] = None, workload_uuid: Optional[str] = None
) -> List[tuple[Dict[str, Any], Dict[str, Any]]]:
    definitions = _load_definitions(root)
    if definition_name is not None:
        selected_definitions = [definitions[definition_name]]
    else:
        selected_definitions = [
            definition
            for definition in definitions.values()
            if definition["op_type"] == "moe"
            and (
                "moe_fp8_block_scale" in definition["name"]
                or "moe_w4a8_mxfp4_mxfp8" in definition["name"]
            )
        ]

    workloads_by_definition: Dict[str, List[Dict[str, Any]]] = {
        definition["name"]: [] for definition in selected_definitions
    }
    for path in sorted((root / "workloads").rglob("*.jsonl")):
        for trace in _load_jsonl(path):
            definition_key = trace["definition"]
            if definition_key in workloads_by_definition:
                workload = trace["workload"]
                if workload_uuid is None or workload["uuid"] == workload_uuid:
                    workloads_by_definition[definition_key].append(workload)

    targets: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    for definition in sorted(selected_definitions, key=lambda item: item["name"]):
        for workload in sorted(
            workloads_by_definition[definition["name"]], key=lambda item: item["uuid"]
        ):
            targets.append((definition, workload))
    if workload_uuid is not None and not targets:
        raise ValueError(f"no workload uuid={workload_uuid!r} found")
    return targets


def _load_inputs(
    root: Path, definition: Dict[str, Any], workload: Dict[str, Any], device: str
) -> List[Any]:
    loaded_files: Dict[str, Dict[str, torch.Tensor]] = {}
    inputs: List[Any] = []
    for name in definition["inputs"].keys():
        spec = workload["inputs"][name]
        if spec["type"] == "scalar":
            inputs.append(spec["value"])
        elif spec["type"] == "safetensors":
            path = str(root / spec["path"])
            if path not in loaded_files:
                loaded_files[path] = safetensors.torch.load_file(path)
            inputs.append(
                loaded_files[path][spec["tensor_key"]].to(device=device, non_blocking=True)
            )
        else:
            raise ValueError(f"unsupported input type for {name}: {spec['type']}")
    return inputs


_FLASHINFER_RUN: Optional[Callable[..., torch.Tensor]] = None
_GENERATED_SOLUTION_RUNS: Dict[str, Callable[..., torch.Tensor]] = {}


def flashinfer_fp8_moe_run(*args: Any) -> torch.Tensor:
    global _FLASHINFER_RUN
    if _FLASHINFER_RUN is None:
        namespace: Dict[str, Any] = {}
        exec(FLASHINFER_FP8_MOE_SOLUTION_SOURCE, namespace)
        _FLASHINFER_RUN = namespace["run"]
    return _FLASHINFER_RUN(*args)


def _load_solutions(root: Path, definition_name: str) -> List[Dict[str, Any]]:
    solutions = []
    for path in sorted((root / "solutions").rglob("*.json")):
        solution = _load_json(path)
        if solution["definition"] == definition_name:
            solutions.append(solution)
    return solutions


def _select_solution(
    root: Path, definition: Dict[str, Any], requested_name: Optional[str]
) -> Dict[str, Any]:
    solutions = _load_solutions(root, definition["name"])
    if requested_name is not None:
        matches = [
            solution
            for solution in solutions
            if solution["name"] == requested_name
            or solution["name"].startswith(f"{requested_name}__")
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected one solution matching {requested_name!r} for "
                f"{definition['name']}, found {len(matches)}"
            )
        return matches[0]
    preferred_base = (
        W4A8_SOLUTION_NAME if "w4a8_mxfp4_mxfp8" in definition["name"] else SOLUTION_NAME
    )
    matches = [
        solution
        for solution in solutions
        if solution["name"] == preferred_base or solution["name"].startswith(f"{preferred_base}__")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one default solution for {definition['name']}, found {len(matches)}"
        )
    return matches[0]


def flashinfer_moe_run(solution: Dict[str, Any], *args: Any) -> torch.Tensor:
    key = solution["name"]
    run = _GENERATED_SOLUTION_RUNS.get(key)
    if run is None:
        namespace: Dict[str, Any] = {}
        exec(solution["sources"][0]["content"], namespace)
        run = namespace["run"]
        _GENERATED_SOLUTION_RUNS[key] = run
    return run(*args)


def time_flashinfer_fp8_moe(
    trace_set_path: Path,
    *,
    definition_name: Optional[str] = None,
    workload_uuid: Optional[str] = None,
    device: str = "cuda:0",
    warmup_runs: int = 10,
    iterations: int = 50,
    repeats: int = 5,
    solution_name: Optional[str] = None,
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the public FlashInfer MoE standalone benchmark")

    root = Path(trace_set_path)
    targets = list_benchmark_targets(root, definition_name, workload_uuid)
    if len(targets) != 1:
        raise ValueError(
            "expected exactly one benchmark target; pass definition/workload filters "
            f"or use time_all_flashinfer_fp8_moe for {len(targets)} targets"
        )
    definition, workload = targets[0]
    return _time_flashinfer_fp8_moe_target(
        root,
        definition,
        workload,
        device=device,
        warmup_runs=warmup_runs,
        iterations=iterations,
        repeats=repeats,
        solution_name=solution_name,
    )


def _time_flashinfer_fp8_moe_target(
    root: Path,
    definition: Dict[str, Any],
    workload: Dict[str, Any],
    *,
    device: str,
    warmup_runs: int,
    iterations: int,
    repeats: int,
    solution_name: Optional[str],
) -> Dict[str, Any]:
    inputs = _load_inputs(root, definition, workload, device)
    solution = _select_solution(root, definition, solution_name)

    def one_call(*call_inputs: Any) -> None:
        with torch.no_grad():
            flashinfer_moe_run(solution, *call_inputs)

    for _ in range(warmup_runs):
        one_call(*inputs)
    torch.cuda.synchronize(device)

    from flashinfer.testing import bench_gpu_time_with_cupti

    latencies: List[float] = []
    for _ in range(repeats):
        samples = bench_gpu_time_with_cupti(
            fn=one_call,
            dry_run_iters=warmup_runs,
            repeat_iters=iterations,
            input_args=tuple(inputs),
            cold_l2_cache=True,
            use_cuda_graph=False,
        )
        latencies.append(statistics.median(samples))

    return {
        "definition": definition["name"],
        "workload_uuid": workload["uuid"],
        "solution": f"{solution['name']}_standalone",
        "latency_ms": statistics.median(latencies),
        "latencies_ms": latencies,
        "warmup_runs": warmup_runs,
        "iterations": iterations,
        "repeats": repeats,
        "device": device,
    }


def time_all_flashinfer_fp8_moe(
    trace_set_path: Path,
    *,
    definition_name: Optional[str] = None,
    workload_uuid: Optional[str] = None,
    device: str = "cuda:0",
    warmup_runs: int = 10,
    iterations: int = 50,
    repeats: int = 1,
    solution_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the public FlashInfer MoE standalone benchmark")

    root = Path(trace_set_path)
    targets = list_benchmark_targets(root, definition_name, workload_uuid)
    if not targets:
        raise ValueError("no benchmark targets found")
    return [
        _time_flashinfer_fp8_moe_target(
            root,
            definition,
            workload,
            device=device,
            warmup_runs=warmup_runs,
            iterations=iterations,
            repeats=repeats,
            solution_name=solution_name,
        )
        for definition, workload in targets
    ]


def parse_seq_lens(values: Iterable[str]) -> tuple[int, ...]:
    seq_lens: List[int] = []
    for value in values:
        seq_lens.extend(int(part) for part in value.split(",") if part)
    return tuple(seq_lens)


def public_runtime_env_summary() -> Dict[str, Optional[str]]:
    keys = [
        "FLASHINFER_CUBIN_DIR",
        "FLASHINFER_CUBINS_REPOSITORY",
        "FLASHINFER_NO_DOWNLOAD",
        "FLASHINFER_PRIVATE_CUBIN_DIR",
        "FLASHINFER_PRIVATE_CUBINS_REPOSITORY",
    ]
    return {key: os.environ.get(key) for key in keys if os.environ.get(key)}
