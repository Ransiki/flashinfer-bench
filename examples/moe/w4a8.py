"""MXFP4 weight x MXFP8 activation support for the public FlashInfer MoE example."""

from __future__ import annotations

import inspect
import os
import re
from importlib import metadata
from typing import Any, Dict

import torch

W4A8_QUANTIZATION = "w4a8_mxfp4_mxfp8"
W4A8_SOLUTION_NAME = "flashinfer_w4a8_block_scale_moe"
W4A8_CUTLASS_SOLUTION_NAME = "flashinfer_cutlass_w4a8_moe"
W4A8_SOLUTION_AUTHOR = "baseline"
MX_BLOCK_SIZE = 32


W4A8_REFERENCE_PREAMBLE = r"""
from __future__ import annotations

import torch


_E2M1_LUT_VALUES = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _unpack_fp4_e2m1(packed: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT_VALUES, dtype=torch.float32, device=packed.device)
    values = packed.view(torch.uint8).to(torch.int64)
    low = lut[values & 0x0F]
    high = lut[(values >> 4) & 0x0F]
    return torch.stack((low, high), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def _decode_ue8m0(scales: torch.Tensor) -> torch.Tensor:
    exponent = scales.view(torch.uint8).to(torch.int64)
    return torch.pow(
        torch.tensor(2.0, dtype=torch.float32, device=scales.device),
        (exponent - 127).to(torch.float32),
    )


def _dequantize_mxfp4(packed: torch.Tensor, linear_scales: torch.Tensor) -> torch.Tensor:
    unpacked = _unpack_fp4_e2m1(packed)
    expanded_scales = _decode_ue8m0(linear_scales).repeat_interleave(32, dim=-1)
    return unpacked * expanded_scales


def _dequantize_mxfp8(values: torch.Tensor, linear_scales: torch.Tensor) -> torch.Tensor:
    expanded_scales = _decode_ue8m0(linear_scales).repeat_interleave(32, dim=-1)
    return values.to(torch.float32) * expanded_scales


def _mxfp8_roundtrip(values: torch.Tensor) -> torch.Tensor:
    original_shape = values.shape
    blocks = values.to(torch.float32).reshape(*original_shape[:-1], -1, 32)
    amax = blocks.abs().amax(dim=-1)
    normalized = amax / 448.0
    exponent = torch.ceil(torch.log2(torch.clamp(normalized, min=2.0 ** -127)))
    exponent = torch.clamp(exponent, min=-127, max=127)
    scales = torch.pow(
        torch.tensor(2.0, dtype=torch.float32, device=values.device), exponent
    )
    scales = torch.where(amax > 0, scales, torch.ones_like(scales))
    quantized = (blocks / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return (quantized.to(torch.float32) * scales.unsqueeze(-1)).reshape(original_shape)


def _run_experts(
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_scale_linear,
    gemm2_weights,
    gemm2_weights_scale_linear,
    weights,
    expert_idx,
    local_expert_offset,
):
    hidden = _dequantize_mxfp8(hidden_states, hidden_states_scale)
    gemm1 = _dequantize_mxfp4(gemm1_weights, gemm1_weights_scale_linear)
    gemm2 = _dequantize_mxfp4(gemm2_weights, gemm2_weights_scale_linear)
    seq_len, hidden_size = hidden.shape
    num_local_experts, gemm1_out_size, _ = gemm1.shape
    intermediate_size = gemm1_out_size // 2
    output = torch.zeros(
        (seq_len, hidden_size), dtype=torch.float32, device=hidden_states.device
    )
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
        up, gate = fc1[:, :intermediate_size], fc1[:, intermediate_size:]
        activated = torch.nn.functional.silu(gate) * up
        activated = _mxfp8_roundtrip(activated)
        expert_out = activated.matmul(gemm2[local_expert].transpose(0, 1))
        slot_weights = weights.index_select(0, token_idx)
        slot_mask = selected.index_select(0, token_idx).to(slot_weights.dtype)
        expert_weight = (slot_weights * slot_mask).sum(dim=1)
        output.index_add_(0, token_idx, expert_out * expert_weight.unsqueeze(1))
    return output.to(torch.bfloat16)
"""


W4A8_DEFAULT_REFERENCE_RUN = r"""
@torch.no_grad()
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale
    del gemm1_weights_scale_cutlass, gemm2_weights_scale_cutlass
    del output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar
    logits = routing_logits.to(torch.float32) + routing_bias.to(torch.float32).reshape(1, -1)
    probabilities = torch.softmax(logits, dim=-1)
    weights, expert_idx = torch.topk(
        probabilities, k=int(top_k), dim=1, largest=True, sorted=False
    )
    weights = weights * float(routed_scaling_factor)
    return _run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights_linear,
        gemm1_weights_scale_linear,
        gemm2_weights_linear,
        gemm2_weights_scale_linear,
        weights,
        expert_idx,
        local_expert_offset,
    )
"""


W4A8_DEEPSEEK_REFERENCE_RUN = r"""
@torch.no_grad()
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights, gemm1_weights_scale, gemm2_weights, gemm2_weights_scale
    del gemm1_weights_scale_cutlass, gemm2_weights_scale_cutlass
    del output1_scale_scalar, output1_scale_gate_scalar, output2_scale_scalar
    seq_len, num_experts = routing_logits.shape
    scores = torch.sigmoid(routing_logits.to(torch.float32))
    selection_scores = scores + routing_bias.to(torch.float32).reshape(1, -1)
    group_size = num_experts // int(n_group)
    grouped = selection_scores.view(seq_len, int(n_group), group_size)
    group_scores = torch.topk(
        grouped, k=2, dim=2, largest=True, sorted=False
    ).values.sum(dim=2)
    selected_groups = torch.topk(
        group_scores, k=int(topk_group), dim=1, largest=True, sorted=False
    ).indices
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, selected_groups, 1.0)
    expert_mask = group_mask.unsqueeze(2).expand_as(grouped).reshape(seq_len, num_experts)
    pruned = selection_scores.masked_fill(
        expert_mask == 0, torch.finfo(torch.float32).min
    )
    expert_idx = torch.topk(
        pruned, k=int(top_k), dim=1, largest=True, sorted=False
    ).indices
    selected_mask = torch.zeros_like(scores)
    selected_mask.scatter_(1, expert_idx, 1.0)
    raw_weights = scores * selected_mask
    normalized = raw_weights / (raw_weights.sum(dim=1, keepdim=True) + 1e-20)
    weights = normalized.gather(1, expert_idx) * float(routed_scaling_factor)
    return _run_experts(
        hidden_states,
        hidden_states_scale,
        gemm1_weights_linear,
        gemm1_weights_scale_linear,
        gemm2_weights_linear,
        gemm2_weights_scale_linear,
        weights,
        expert_idx,
        local_expert_offset,
    )
"""


W4A8_DEFAULT_REFERENCE_SOURCE = W4A8_REFERENCE_PREAMBLE + W4A8_DEFAULT_REFERENCE_RUN
W4A8_DEEPSEEK_REFERENCE_SOURCE = W4A8_REFERENCE_PREAMBLE + W4A8_DEEPSEEK_REFERENCE_RUN


W4A8_SOLUTION_PREAMBLE = r"""
from __future__ import annotations

import inspect
import os
import re
from importlib import metadata

import torch


_RUNTIME_VALIDATED = False


def _require_public_w4a8_runtime(fn) -> None:
    global _RUNTIME_VALIDATED
    if _RUNTIME_VALIDATED:
        return
    blocked = (
        "FLASHINFER_PRIVATE_CUBIN_DIR",
        "FLASHINFER_PRIVATE_CUBINS_REPOSITORY",
    )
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
    if match is None or tuple(int(part) for part in match.groups()) < (0, 6, 15):
        raise RuntimeError(
            "public W4A8 MoE benchmark requires flashinfer-python>=0.6.15; "
            f"found {version}"
        )
    required = {
        "hidden_states_scale",
        "gemm1_weights_scale",
        "output1_scale_scalar",
        "local_expert_offset",
        "routing_method_type",
        "norm_topk_prob",
    }
    missing = sorted(required - set(inspect.signature(fn).parameters))
    if missing:
        raise RuntimeError(
            "incompatible flashinfer.fused_moe.trtllm_fp4_block_scale_moe signature; "
            "missing parameters: " + ", ".join(missing)
        )
    _RUNTIME_VALIDATED = True


def _swiglu_activation_value() -> int:
    try:
        from flashinfer.tllm_enums import ActivationType
        return int(ActivationType.Swiglu)
    except Exception:
        return 3
"""


W4A8_DEFAULT_SOLUTION_RUN = r"""
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights_linear, gemm1_weights_scale_linear
    del gemm2_weights_linear, gemm2_weights_scale_linear
    del gemm1_weights_scale_cutlass, gemm2_weights_scale_cutlass
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe
    _require_public_w4a8_runtime(trtllm_fp4_block_scale_moe)
    gemm1_weights = gemm1_weights.view(torch.uint8)
    gemm2_weights = gemm2_weights.view(torch.uint8)
    output = trtllm_fp4_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        None,
        None,
        None,
        None,
        gemm2_weights,
        gemm2_weights_scale,
        None,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts=int(routing_logits.shape[1]),
        top_k=int(top_k),
        n_group=None,
        topk_group=None,
        intermediate_size=int(gemm2_weights.shape[2] * 2),
        local_expert_offset=int(local_expert_offset),
        local_num_experts=int(gemm1_weights.shape[0]),
        routed_scaling_factor=float(routed_scaling_factor),
        routing_method_type=0,
        do_finalize=True,
        enable_pdl=None,
        activation_type=_swiglu_activation_value(),
        per_token_scale=None,
        output=None,
        tune_max_num_tokens=8192,
        norm_topk_prob=False,
    )
    return output[0] if isinstance(output, (list, tuple)) else output
"""


W4A8_DEEPSEEK_SOLUTION_RUN = r"""
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights_linear, gemm1_weights_scale_linear
    del gemm2_weights_linear, gemm2_weights_scale_linear
    del gemm1_weights_scale_cutlass, gemm2_weights_scale_cutlass
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe
    _require_public_w4a8_runtime(trtllm_fp4_block_scale_moe)
    gemm1_weights = gemm1_weights.view(torch.uint8)
    gemm2_weights = gemm2_weights.view(torch.uint8)
    output = trtllm_fp4_block_scale_moe(
        routing_logits,
        routing_bias,
        hidden_states,
        hidden_states_scale,
        gemm1_weights,
        gemm1_weights_scale,
        None,
        None,
        None,
        None,
        gemm2_weights,
        gemm2_weights_scale,
        None,
        output1_scale_scalar,
        output1_scale_gate_scalar,
        output2_scale_scalar,
        num_experts=int(routing_logits.shape[1]),
        top_k=int(top_k),
        n_group=int(n_group),
        topk_group=int(topk_group),
        intermediate_size=int(gemm2_weights.shape[2] * 2),
        local_expert_offset=int(local_expert_offset),
        local_num_experts=int(gemm1_weights.shape[0]),
        routed_scaling_factor=float(routed_scaling_factor),
        routing_method_type=2,
        do_finalize=True,
        enable_pdl=None,
        activation_type=_swiglu_activation_value(),
        per_token_scale=None,
        output=None,
        tune_max_num_tokens=8192,
        norm_topk_prob=True,
    )
    return output[0] if isinstance(output, (list, tuple)) else output
"""


W4A8_DEFAULT_SOLUTION_SOURCE = W4A8_SOLUTION_PREAMBLE + W4A8_DEFAULT_SOLUTION_RUN
W4A8_DEEPSEEK_SOLUTION_SOURCE = W4A8_SOLUTION_PREAMBLE + W4A8_DEEPSEEK_SOLUTION_RUN


W4A8_CUTLASS_SOLUTION_PREAMBLE = r"""
from __future__ import annotations

import inspect
import os
import re
from importlib import metadata

import torch


_RUNTIME_VALIDATED = False


def _require_public_cutlass_runtime(fn) -> None:
    global _RUNTIME_VALIDATED
    if _RUNTIME_VALIDATED:
        return
    blocked = (
        "FLASHINFER_PRIVATE_CUBIN_DIR",
        "FLASHINFER_PRIVATE_CUBINS_REPOSITORY",
    )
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
    if match is None or tuple(int(part) for part in match.groups()) < (0, 6, 15):
        raise RuntimeError(
            "public CUTLASS W4A8 MoE benchmark requires flashinfer-python>=0.6.15; "
            f"found {version}"
        )
    required = {
        "input_sf",
        "ep_size",
        "ep_rank",
        "use_mxfp8_act_scaling",
        "swizzled_input_sf",
    }
    missing = sorted(required - set(inspect.signature(fn).parameters))
    if missing:
        raise RuntimeError(
            "incompatible flashinfer.fused_moe.cutlass_fused_moe signature; "
            "missing parameters: " + ", ".join(missing)
        )
    _RUNTIME_VALIDATED = True


def _swiglu_activation():
    from flashinfer.tllm_enums import ActivationType
    return ActivationType.Swiglu


def _run_cutlass(
    hidden_states,
    hidden_states_scale,
    gemm1_weights_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output2_scale_scalar,
    selected_experts,
    routing_weights,
    num_experts,
    local_expert_offset,
):
    from flashinfer.fused_moe import cutlass_fused_moe
    _require_public_cutlass_runtime(cutlass_fused_moe)
    local_num_experts = int(gemm1_weights_linear.shape[0])
    if int(num_experts) % local_num_experts:
        raise ValueError("CUTLASS W4A8 requires equal-size expert-parallel slices")
    if int(local_expert_offset) % local_num_experts:
        raise ValueError("local_expert_offset must align to the local expert count")
    ep_size = int(num_experts) // local_num_experts
    ep_rank = int(local_expert_offset) // local_num_experts
    output = torch.empty(
        (hidden_states.shape[0], hidden_states.shape[1]),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    cutlass_fused_moe(
        hidden_states,
        selected_experts.to(torch.int32),
        routing_weights.to(torch.float32),
        gemm1_weights_linear.view(torch.uint8).contiguous().view(torch.long),
        gemm2_weights_linear.view(torch.uint8).contiguous().view(torch.long),
        torch.bfloat16,
        quant_scales=[
            gemm1_weights_scale_cutlass.view(torch.int32),
            output1_scale_scalar,
            gemm2_weights_scale_cutlass.view(torch.int32),
            output2_scale_scalar,
        ],
        input_sf=hidden_states_scale.view(torch.uint8),
        ep_size=ep_size,
        ep_rank=ep_rank,
        use_mxfp8_act_scaling=True,
        swizzled_input_sf=False,
        activation_type=_swiglu_activation(),
        use_fused_finalize=True,
        output=output,
    )
    return output
"""


W4A8_CUTLASS_DEFAULT_SOLUTION_RUN = r"""
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights, gemm1_weights_scale, gemm1_weights_scale_linear
    del gemm2_weights, gemm2_weights_scale, gemm2_weights_scale_linear
    del output1_scale_gate_scalar
    logits = routing_logits.to(torch.float32) + routing_bias.to(torch.float32).reshape(1, -1)
    probabilities = torch.softmax(logits, dim=-1)
    routing_weights, selected_experts = torch.topk(
        probabilities, k=int(top_k), dim=1, largest=True, sorted=False
    )
    routing_weights = routing_weights * float(routed_scaling_factor)
    return _run_cutlass(
        hidden_states,
        hidden_states_scale,
        gemm1_weights_linear,
        gemm1_weights_scale_cutlass,
        gemm2_weights_linear,
        gemm2_weights_scale_cutlass,
        output1_scale_scalar,
        output2_scale_scalar,
        selected_experts,
        routing_weights,
        routing_logits.shape[1],
        local_expert_offset,
    )
"""


W4A8_CUTLASS_DEEPSEEK_SOLUTION_RUN = r"""
def run(
    routing_logits,
    routing_bias,
    hidden_states,
    hidden_states_scale,
    gemm1_weights,
    gemm1_weights_linear,
    gemm1_weights_scale,
    gemm1_weights_scale_linear,
    gemm1_weights_scale_cutlass,
    gemm2_weights,
    gemm2_weights_linear,
    gemm2_weights_scale,
    gemm2_weights_scale_linear,
    gemm2_weights_scale_cutlass,
    output1_scale_scalar,
    output1_scale_gate_scalar,
    output2_scale_scalar,
    top_k,
    n_group,
    topk_group,
    local_expert_offset,
    routed_scaling_factor,
):
    del gemm1_weights, gemm1_weights_scale, gemm1_weights_scale_linear
    del gemm2_weights, gemm2_weights_scale, gemm2_weights_scale_linear
    del output1_scale_gate_scalar
    seq_len, num_experts = routing_logits.shape
    scores = torch.sigmoid(routing_logits.to(torch.float32))
    selection_scores = scores + routing_bias.to(torch.float32).reshape(1, -1)
    group_size = num_experts // int(n_group)
    grouped = selection_scores.view(seq_len, int(n_group), group_size)
    group_scores = torch.topk(grouped, k=2, dim=2, largest=True, sorted=False).values.sum(dim=2)
    selected_groups = torch.topk(
        group_scores, k=int(topk_group), dim=1, largest=True, sorted=False
    ).indices
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, selected_groups, 1.0)
    expert_mask = group_mask.unsqueeze(2).expand_as(grouped).reshape(seq_len, num_experts)
    pruned = selection_scores.masked_fill(
        expert_mask == 0, torch.finfo(torch.float32).min
    )
    selected_experts = torch.topk(
        pruned, k=int(top_k), dim=1, largest=True, sorted=False
    ).indices
    selected_mask = torch.zeros_like(scores)
    selected_mask.scatter_(1, selected_experts, 1.0)
    raw_weights = scores * selected_mask
    normalized = raw_weights / (raw_weights.sum(dim=1, keepdim=True) + 1e-20)
    routing_weights = (
        normalized.gather(1, selected_experts) * float(routed_scaling_factor)
    )
    return _run_cutlass(
        hidden_states,
        hidden_states_scale,
        gemm1_weights_linear,
        gemm1_weights_scale_cutlass,
        gemm2_weights_linear,
        gemm2_weights_scale_cutlass,
        output1_scale_scalar,
        output2_scale_scalar,
        selected_experts,
        routing_weights,
        num_experts,
        local_expert_offset,
    )
"""


W4A8_CUTLASS_DEFAULT_SOLUTION_SOURCE = (
    W4A8_CUTLASS_SOLUTION_PREAMBLE + W4A8_CUTLASS_DEFAULT_SOLUTION_RUN
)
W4A8_CUTLASS_DEEPSEEK_SOLUTION_SOURCE = (
    W4A8_CUTLASS_SOLUTION_PREAMBLE + W4A8_CUTLASS_DEEPSEEK_SOLUTION_RUN
)


def _axis_const(value: int, description: str) -> Dict[str, Any]:
    return {"type": "const", "value": value, "description": description}


def _axis_var(description: str) -> Dict[str, Any]:
    return {"type": "var", "description": description}


def _tensor(shape: list[str] | None, dtype: str, description: str) -> Dict[str, Any]:
    return {"shape": shape, "dtype": dtype, "description": description}


def build_w4a8_definition(shape: Any, name: str) -> Dict[str, Any]:
    axes: Dict[str, Any] = {
        "seq_len": _axis_var("Sequence length, or number of routed tokens."),
        "num_experts": _axis_const(shape.num_experts, "Total number of global experts."),
        "num_local_experts": _axis_const(shape.num_local_experts, "Experts resident on this rank."),
        "hidden_size": _axis_const(shape.hidden_size, "Hidden dimension."),
        "intermediate_size": _axis_const(shape.intermediate_size, "MoE intermediate dimension."),
        "gemm1_out_size": _axis_const(
            2 * shape.intermediate_size, "SwiGLU gate plus up projection."
        ),
        "packed_hidden_size": _axis_const(shape.hidden_size // 2, "Packed MXFP4 hidden size."),
        "packed_intermediate_size": _axis_const(
            shape.intermediate_size // 2, "Packed MXFP4 intermediate size."
        ),
        "num_mx_hidden_blocks": _axis_const(
            shape.hidden_size // MX_BLOCK_SIZE, "hidden_size / 32."
        ),
        "num_mx_intermediate_blocks": _axis_const(
            shape.intermediate_size // MX_BLOCK_SIZE, "intermediate_size / 32."
        ),
    }
    inputs: Dict[str, Any] = {
        "routing_logits": _tensor(["seq_len", "num_experts"], "bfloat16", "Routing logits."),
        "routing_bias": _tensor(["num_experts"], "bfloat16", "Per-expert routing correction bias."),
        "hidden_states": _tensor(
            ["seq_len", "hidden_size"], "float8_e4m3fn", "MXFP8 token activations."
        ),
        "hidden_states_scale": _tensor(
            ["seq_len", "num_mx_hidden_blocks"],
            "float8_e4m3fn",
            "Linear UE8M0 scales for MXFP8 activations, viewed as bytes by the kernel.",
        ),
        "gemm1_weights": _tensor(
            ["num_local_experts", "gemm1_out_size", "packed_hidden_size"],
            "int8",
            "Kernel-shuffled E2M1 MXFP4 bytes; the solution reinterprets them as uint8.",
        ),
        "gemm1_weights_linear": _tensor(
            ["num_local_experts", "gemm1_out_size", "packed_hidden_size"],
            "int8",
            "Linear packed E2M1 MXFP4 weights used only by the Torch reference.",
        ),
        "gemm1_weights_scale": _tensor(
            ["num_local_experts", "gemm1_out_size", "num_mx_hidden_blocks"],
            "float8_e4m3fn",
            "Kernel-swizzled UE8M0 bytes viewed as float8 for the public ABI.",
        ),
        "gemm1_weights_scale_linear": _tensor(
            ["num_local_experts", "gemm1_out_size", "num_mx_hidden_blocks"],
            "int8",
            "Linear UE8M0 scales used only by the independent Torch reference.",
        ),
        "gemm1_weights_scale_cutlass": _tensor(
            ["num_local_experts", "gemm1_out_size", "num_mx_hidden_blocks"],
            "int8",
            "CUTLASS 128x4-interleaved UE8M0 scales stored as bytes.",
        ),
        "gemm2_weights": _tensor(
            ["num_local_experts", "hidden_size", "packed_intermediate_size"],
            "int8",
            "Kernel-shuffled E2M1 MXFP4 bytes; the solution reinterprets them as uint8.",
        ),
        "gemm2_weights_linear": _tensor(
            ["num_local_experts", "hidden_size", "packed_intermediate_size"],
            "int8",
            "Linear packed E2M1 MXFP4 weights used only by the Torch reference.",
        ),
        "gemm2_weights_scale": _tensor(
            ["num_local_experts", "hidden_size", "num_mx_intermediate_blocks"],
            "float8_e4m3fn",
            "Kernel-swizzled UE8M0 bytes viewed as float8 for the public ABI.",
        ),
        "gemm2_weights_scale_linear": _tensor(
            ["num_local_experts", "hidden_size", "num_mx_intermediate_blocks"],
            "int8",
            "Linear UE8M0 scales used only by the independent Torch reference.",
        ),
        "gemm2_weights_scale_cutlass": _tensor(
            ["num_local_experts", "hidden_size", "num_mx_intermediate_blocks"],
            "int8",
            "CUTLASS 128x4-interleaved UE8M0 scales stored as bytes.",
        ),
        "output1_scale_scalar": _tensor(
            ["num_local_experts"], "float32", "Per-expert FC1 output scales."
        ),
        "output1_scale_gate_scalar": _tensor(
            ["num_local_experts"], "float32", "Per-expert FC1 gate output scales."
        ),
        "output2_scale_scalar": _tensor(
            ["num_local_experts"], "float32", "Per-expert FC2 output scales."
        ),
        "top_k": _tensor(None, "int32", "Number of selected experts per token."),
        "local_expert_offset": _tensor(
            None, "int32", "Global expert id corresponding to local expert zero."
        ),
        "routed_scaling_factor": _tensor(
            None, "float32", "Multiplier applied to selected routing weights."
        ),
    }
    reference = W4A8_DEFAULT_REFERENCE_SOURCE
    tags = [
        "fi_api:flashinfer.fused_moe.trtllm_fp4_block_scale_moe",
        "quantization:w4a8",
        "weight_quantization:mxfp4",
        "activation_quantization:mxfp8",
        "routing:default",
        "activation:swiglu",
        "cubin:public-online",
        f"model:{shape.model_tag}",
        "scope:local-rank-slice",
    ]
    if shape.routing_method == "deepseek_v3":
        axes["n_group"] = _axis_const(int(shape.n_group), "Number of expert groups.")
        axes["topk_group"] = _axis_const(int(shape.topk_group), "Number of retained expert groups.")
        reordered: Dict[str, Any] = {}
        for input_name, spec in inputs.items():
            if input_name == "local_expert_offset":
                reordered["n_group"] = _tensor(None, "int32", "Number of expert groups.")
                reordered["topk_group"] = _tensor(
                    None, "int32", "Number of retained expert groups."
                )
            reordered[input_name] = spec
        inputs = reordered
        reference = W4A8_DEEPSEEK_REFERENCE_SOURCE
        tags = ["routing:deepseek_v3" if tag == "routing:default" else tag for tag in tags]

    return {
        "name": name,
        "op_type": "moe",
        "axes": axes,
        "inputs": inputs,
        "outputs": {
            "output": _tensor(["seq_len", "hidden_size"], "bfloat16", "Final local MoE output.")
        },
        "reference": reference,
        "tags": tags,
        "description": (
            "Public FlashInfer W4A8 fused MoE with MXFP4 expert weights, "
            "MXFP8 activations, SwiGLU, and "
            f"{'DeepSeek-V3 grouped' if shape.routing_method == 'deepseek_v3' else 'default'} "
            "routing."
        ),
        "constraints": [
            "hidden_size % 128 == 0",
            "intermediate_size % 128 == 0",
            "gemm1_out_size == 2 * intermediate_size",
            "packed_hidden_size * 2 == hidden_size",
            "packed_intermediate_size * 2 == intermediate_size",
            "num_mx_hidden_blocks * 32 == hidden_size",
            "num_mx_intermediate_blocks * 32 == intermediate_size",
        ],
    }


def build_w4a8_solution(definition: Dict[str, Any], *, multi_definition: bool) -> Dict[str, Any]:
    is_deepseek = "ds_routing" in definition["name"]
    name = f"{W4A8_SOLUTION_NAME}__{definition['name']}" if multi_definition else W4A8_SOLUTION_NAME
    source = W4A8_DEEPSEEK_SOLUTION_SOURCE if is_deepseek else W4A8_DEFAULT_SOLUTION_SOURCE
    return {
        "name": name,
        "definition": definition["name"],
        "author": W4A8_SOLUTION_AUTHOR,
        "spec": {
            "language": "python",
            "target_hardware": ["cuda"],
            "dependencies": ["flashinfer-python>=0.6.15"],
            "entry_point": "flashinfer_w4a8_moe.py::run",
            "destination_passing_style": False,
        },
        "sources": [{"path": "flashinfer_w4a8_moe.py", "content": source}],
        "description": (
            "Calls public trtllm_fp4_block_scale_moe with MXFP4 weights, "
            "MXFP8 activations, and no private cubin parameters."
        ),
    }


def build_w4a8_cutlass_solution(
    definition: Dict[str, Any], *, multi_definition: bool
) -> Dict[str, Any]:
    is_deepseek = "ds_routing" in definition["name"]
    name = (
        f"{W4A8_CUTLASS_SOLUTION_NAME}__{definition['name']}"
        if multi_definition
        else W4A8_CUTLASS_SOLUTION_NAME
    )
    source = (
        W4A8_CUTLASS_DEEPSEEK_SOLUTION_SOURCE
        if is_deepseek
        else W4A8_CUTLASS_DEFAULT_SOLUTION_SOURCE
    )
    return {
        "name": name,
        "definition": definition["name"],
        "author": W4A8_SOLUTION_AUTHOR,
        "spec": {
            "language": "python",
            "target_hardware": ["cuda"],
            "dependencies": ["flashinfer-python>=0.6.15"],
            "entry_point": "flashinfer_cutlass_w4a8_moe.py::run",
            "destination_passing_style": False,
        },
        "sources": [{"path": "flashinfer_cutlass_w4a8_moe.py", "content": source}],
        "description": (
            "Calls public cutlass_fused_moe with MXFP4 weights, MXFP8 activations, "
            "and the same routing semantics as the TRT-LLM W4A8 solution."
        ),
    }


def _require_public_quantization_runtime(device: str) -> None:
    blocked = ("FLASHINFER_PRIVATE_CUBIN_DIR", "FLASHINFER_PRIVATE_CUBINS_REPOSITORY")
    configured = [name for name in blocked if os.environ.get(name)]
    if configured:
        raise RuntimeError(
            "W4A8 generation forbids private cubin environment variables: " + ", ".join(configured)
        )
    if os.environ.get("FLASHINFER_NO_DOWNLOAD"):
        raise RuntimeError("W4A8 generation requires public online cubin/JIT resolution")
    if not torch.cuda.is_available():
        raise RuntimeError("W4A8 workload generation requires a Blackwell CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability[0] != 10:
        raise RuntimeError(
            "TRT-LLM MXFP4 x MXFP8 MoE generation is validated on SM100/SM103; "
            f"found compute capability {capability}"
        )
    version = metadata.version("flashinfer-python")
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version)
    if match is None or tuple(int(part) for part in match.groups()) < (0, 6, 15):
        raise RuntimeError(
            f"W4A8 workload generation requires flashinfer-python>=0.6.15, found {version}"
        )
    from flashinfer import fp4_quantize, mxfp8_quantize

    required_fp4 = {"sf_vec_size", "sf_use_ue8m0", "is_sf_swizzled_layout"}
    if not required_fp4.issubset(inspect.signature(fp4_quantize).parameters):
        raise RuntimeError("public fp4_quantize does not expose the MXFP4 contract")
    if "is_sf_swizzled_layout" not in inspect.signature(mxfp8_quantize).parameters:
        raise RuntimeError("public mxfp8_quantize does not expose linear scale layout")


def _quantize_mxfp4_experts(
    weights: torch.Tensor, device: str, is_gated: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from flashinfer import fp4_quantize
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )
    from flashinfer.quantization import block_scale_interleave

    kernel_packed = []
    linear_packed = []
    swizzled_scales = []
    linear_scales = []
    cutlass_scales = []
    global_scale = torch.ones(1, dtype=torch.float32, device=device)
    rows = weights.shape[-2]
    blocks = weights.shape[-1] // MX_BLOCK_SIZE
    permute_cache: Dict[Any, torch.Tensor] = {}
    for expert in weights:
        expert = expert.to(device=device, non_blocking=True)
        quantized, linear = fp4_quantize(
            expert,
            global_scale,
            sf_vec_size=MX_BLOCK_SIZE,
            sf_use_ue8m0=True,
            is_sf_swizzled_layout=False,
        )
        quantized = quantized.view(torch.uint8)
        linear = linear.view(torch.uint8).reshape(rows, blocks)
        cutlass = block_scale_interleave(linear.contiguous()).reshape(rows, blocks)
        if is_gated:
            weight_indices = _maybe_get_cached_w3_w1_permute_indices(
                permute_cache, quantized, 128, is_gated_act_gemm=True
            )
            scale_indices = _maybe_get_cached_w3_w1_permute_indices(
                permute_cache, linear, 128, num_elts_per_sf=16, is_gated_act_gemm=True
            )
        else:
            weight_indices = get_w2_permute_indices_with_cache(permute_cache, quantized, 128)
            scale_indices = get_w2_permute_indices_with_cache(
                permute_cache, linear, 128, num_elts_per_sf=16
            )
        shuffled_weights = quantized[weight_indices.to(device)].contiguous()
        shuffled_scales = block_scale_interleave(linear[scale_indices.to(device)].contiguous())
        kernel_packed.append(shuffled_weights.cpu())
        linear_packed.append(quantized.cpu())
        swizzled_scales.append(
            shuffled_scales.view(torch.float8_e4m3fn).reshape(rows, blocks).cpu()
        )
        linear_scales.append(linear.reshape(rows, blocks).cpu())
        cutlass_scales.append(cutlass.cpu())
    return (
        torch.stack(kernel_packed).view(torch.int8).contiguous(),
        torch.stack(linear_packed).view(torch.int8).contiguous(),
        torch.stack(swizzled_scales).contiguous(),
        torch.stack(linear_scales).view(torch.int8).contiguous(),
        torch.stack(cutlass_scales).view(torch.int8).contiguous(),
    )


def build_w4a8_workload_tensors(
    shape: Any, seq_len: int, seed: int, *, device: str
) -> Dict[str, torch.Tensor]:
    _require_public_quantization_runtime(device)
    from flashinfer import mxfp8_quantize

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    routing_logits = torch.randn(
        seq_len, shape.num_experts, dtype=torch.bfloat16, generator=generator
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

    hidden_bf16 = 2.0 * torch.randn(
        seq_len, shape.hidden_size, dtype=torch.bfloat16, generator=generator
    )
    hidden_states, hidden_states_scale = mxfp8_quantize(
        hidden_bf16.to(device=device), is_sf_swizzled_layout=False
    )
    hidden_states = hidden_states.cpu().contiguous()
    hidden_states_scale = (
        hidden_states_scale.view(torch.float8_e4m3fn)
        .reshape(seq_len, shape.hidden_size // MX_BLOCK_SIZE)
        .cpu()
        .contiguous()
    )

    gemm1_source = torch.randn(
        shape.num_local_experts,
        2 * shape.intermediate_size,
        shape.hidden_size,
        dtype=torch.bfloat16,
        generator=generator,
    )
    gemm2_source = torch.randn(
        shape.num_local_experts,
        shape.hidden_size,
        shape.intermediate_size,
        dtype=torch.bfloat16,
        generator=generator,
    )
    (gemm1_weights, gemm1_weights_linear, gemm1_scale, gemm1_scale_linear, gemm1_scale_cutlass) = (
        _quantize_mxfp4_experts(gemm1_source, device, True)
    )
    (gemm2_weights, gemm2_weights_linear, gemm2_scale, gemm2_scale_linear, gemm2_scale_cutlass) = (
        _quantize_mxfp4_experts(gemm2_source, device, False)
    )
    output_scale = torch.ones(shape.num_local_experts, dtype=torch.float32)
    return {
        "routing_logits": routing_logits.contiguous(),
        "routing_bias": routing_bias.contiguous(),
        "hidden_states": hidden_states,
        "hidden_states_scale": hidden_states_scale,
        "gemm1_weights": gemm1_weights,
        "gemm1_weights_linear": gemm1_weights_linear,
        "gemm1_weights_scale": gemm1_scale,
        "gemm1_weights_scale_linear": gemm1_scale_linear,
        "gemm1_weights_scale_cutlass": gemm1_scale_cutlass,
        "gemm2_weights": gemm2_weights,
        "gemm2_weights_linear": gemm2_weights_linear,
        "gemm2_weights_scale": gemm2_scale,
        "gemm2_weights_scale_linear": gemm2_scale_linear,
        "gemm2_weights_scale_cutlass": gemm2_scale_cutlass,
        "output1_scale_scalar": output_scale,
        "output1_scale_gate_scalar": output_scale.clone(),
        "output2_scale_scalar": output_scale.clone(),
    }
