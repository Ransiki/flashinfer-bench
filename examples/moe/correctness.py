"""Numerical validation helpers for public FlashInfer FP8 block-scale MoE."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch

from examples.moe.common import (
    REFERENCE_SOURCE,
    MoeShape,
    build_workload_tensors,
    flashinfer_fp8_moe_run,
)


_REFERENCE_RUN: Callable[..., torch.Tensor] | None = None


def _reference_run(*args: Any) -> torch.Tensor:
    global _REFERENCE_RUN
    if _REFERENCE_RUN is None:
        namespace: Dict[str, Any] = {}
        exec(REFERENCE_SOURCE, namespace)
        _REFERENCE_RUN = namespace["run"]
    return _REFERENCE_RUN(*args)


def _ordered_inputs(
    tensors: Dict[str, torch.Tensor], shape: MoeShape, local_expert_offset: int
) -> List[Any]:
    return [
        tensors["routing_logits"],
        tensors["routing_bias"],
        tensors["hidden_states"],
        tensors["hidden_states_scale"],
        tensors["gemm1_weights"],
        tensors["gemm1_weights_scale"],
        tensors["gemm2_weights"],
        tensors["gemm2_weights_scale"],
        shape.top_k,
        local_expert_offset,
        shape.routed_scaling_factor,
    ]


def error_metrics(
    output: torch.Tensor,
    reference: torch.Tensor,
    *,
    rtol: float,
    atol: float,
    required_matched_ratio: float,
) -> Dict[str, Any]:
    output_fp32 = output.to(torch.float32)
    reference_fp32 = reference.to(torch.float32)
    abs_error = torch.abs(output_fp32 - reference_fp32)
    rel_error = abs_error / (torch.abs(reference_fp32) + 1e-8)
    matched = (abs_error <= atol) | (rel_error <= rtol)
    matched_ratio = float(matched.to(torch.float32).mean().item())
    return {
        "passed": matched_ratio >= required_matched_ratio,
        "max_absolute_error": float(abs_error.max().item()),
        "max_relative_error": float(rel_error.max().item()),
        "mean_absolute_error": float(abs_error.mean().item()),
        "matched_ratio": matched_ratio,
        "rtol": rtol,
        "atol": atol,
        "required_matched_ratio": required_matched_ratio,
    }


def _slice_expert_tensors(
    tensors: Dict[str, torch.Tensor], start: int, count: int
) -> Dict[str, torch.Tensor]:
    end = start + count
    result = dict(tensors)
    for name in ("gemm1_weights", "gemm1_weights_scale", "gemm2_weights", "gemm2_weights_scale"):
        result[name] = tensors[name][start:end].contiguous()
    return result


@torch.no_grad()
def validate_public_moe_correctness(
    *,
    device: str = "cuda:0",
    seq_len: int = 16,
    num_experts: int = 8,
    top_k: int = 2,
    hidden_size: int = 1024,
    intermediate_size: int = 512,
    shard_size: int = 2,
    seed: int = 0,
    rtol: float = 2e-1,
    atol: float = 1e-1,
    required_matched_ratio: float = 0.85,
) -> Dict[str, Any]:
    """Validate full and EP-sliced kernels against one independent Torch reference."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for public FlashInfer MoE correctness validation")
    if num_experts % shard_size != 0:
        raise ValueError("num_experts must be divisible by shard_size")

    shape = MoeShape(
        seq_lens=(seq_len,),
        num_experts=num_experts,
        top_k=top_k,
        num_local_experts=num_experts,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
    )
    cpu_tensors = build_workload_tensors(shape, seq_len=seq_len, seed=seed)
    tensors = {name: tensor.to(device) for name, tensor in cpu_tensors.items()}

    full_inputs = _ordered_inputs(tensors, shape, 0)
    full_reference = _reference_run(*full_inputs)
    full_kernel = flashinfer_fp8_moe_run(*full_inputs)
    torch.cuda.synchronize(device)

    metric_kwargs = {"rtol": rtol, "atol": atol, "required_matched_ratio": required_matched_ratio}
    full_metrics = error_metrics(full_kernel, full_reference, **metric_kwargs)

    shard_references: List[torch.Tensor] = []
    shard_kernels: List[torch.Tensor] = []
    shard_results: List[Dict[str, Any]] = []
    for start in range(0, num_experts, shard_size):
        shard_tensors = _slice_expert_tensors(tensors, start, shard_size)
        shard_inputs = _ordered_inputs(shard_tensors, shape, start)
        shard_reference = _reference_run(*shard_inputs)
        shard_kernel = flashinfer_fp8_moe_run(*shard_inputs)
        torch.cuda.synchronize(device)
        shard_references.append(shard_reference.to(torch.float32))
        shard_kernels.append(shard_kernel.to(torch.float32))
        shard_results.append(
            {
                "local_expert_offset": start,
                "local_num_experts": shard_size,
                **error_metrics(shard_kernel, shard_reference, **metric_kwargs),
            }
        )

    summed_reference = torch.stack(shard_references).sum(dim=0).to(torch.bfloat16)
    summed_kernel = torch.stack(shard_kernels).sum(dim=0).to(torch.bfloat16)
    # Each shard obeys the BF16 output contract before the host-side sum, while the
    # full reference casts once after accumulating all experts in FP32.
    reference_slice_metrics = error_metrics(
        summed_reference, full_reference, rtol=1e-2, atol=1e-2, required_matched_ratio=0.95
    )
    kernel_slice_metrics = error_metrics(summed_kernel, full_reference, **metric_kwargs)

    selected_experts = torch.topk(
        torch.softmax(tensors["routing_logits"].to(torch.float32), dim=-1),
        k=top_k,
        dim=-1,
        sorted=False,
    ).indices
    expert_counts = torch.bincount(selected_experts.flatten(), minlength=num_experts).cpu().tolist()

    passed = (
        full_metrics["passed"]
        and reference_slice_metrics["passed"]
        and kernel_slice_metrics["passed"]
        and all(result["passed"] for result in shard_results)
    )
    return {
        "passed": passed,
        "device": device,
        "shape": {
            "seq_len": seq_len,
            "num_experts": num_experts,
            "top_k": top_k,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "shard_size": shard_size,
            "seed": seed,
        },
        "selected_expert_counts": expert_counts,
        "full_kernel_vs_reference": full_metrics,
        "sum_bf16_reference_slices_vs_full_reference": reference_slice_metrics,
        "sum_kernel_slices_vs_full_reference": kernel_slice_metrics,
        "shards": shard_results,
    }
