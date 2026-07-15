from importlib import metadata

import pytest
import torch
from packaging.version import Version

from examples.moe.common import (
    BLOCK_SIZE,
    PRESET_SHAPES,
    MoeShape,
    _fp8_block_quant_1d,
    _fp8_block_quant_2d,
    build_workload_tensors,
    build_definition,
    build_solution,
    dequantize_fp8_block_1d,
    dequantize_fp8_block_2d,
)
from examples.moe.correctness import validate_public_moe_correctness


def test_fp8_activation_quantization_uses_kernel_scale_layout():
    first = torch.linspace(-0.25, 0.25, BLOCK_SIZE, dtype=torch.float32)
    second = torch.linspace(-4.0, 4.0, BLOCK_SIZE, dtype=torch.float32)
    source = torch.stack((torch.cat((first, second)), torch.cat((second, first)))).to(
        torch.bfloat16
    )

    quantized, token_major_scales = _fp8_block_quant_1d(source)
    kernel_scales = token_major_scales.transpose(0, 1).contiguous()
    dequantized = dequantize_fp8_block_1d(quantized, kernel_scales)

    assert tuple(kernel_scales.shape) == (2, 2)
    assert kernel_scales[0, 0] < kernel_scales[1, 0]
    assert kernel_scales[0, 1] > kernel_scales[1, 1]
    expected = quantized.to(torch.float32) * torch.repeat_interleave(
        token_major_scales, BLOCK_SIZE, dim=1
    )
    torch.testing.assert_close(dequantized, expected, rtol=0, atol=0)


def test_fp8_weight_quantization_uses_128x128_scale_blocks():
    source = torch.empty((2, 2 * BLOCK_SIZE, 2 * BLOCK_SIZE), dtype=torch.bfloat16)
    amplitudes = ((0.25, 1.0), (4.0, 16.0))
    pattern = torch.linspace(-1.0, 1.0, BLOCK_SIZE * BLOCK_SIZE).reshape(BLOCK_SIZE, BLOCK_SIZE)
    for expert in range(2):
        for row_block in range(2):
            for col_block in range(2):
                amplitude = amplitudes[row_block][col_block] * (expert + 1)
                source[
                    expert,
                    row_block * BLOCK_SIZE : (row_block + 1) * BLOCK_SIZE,
                    col_block * BLOCK_SIZE : (col_block + 1) * BLOCK_SIZE,
                ] = (pattern * amplitude).to(torch.bfloat16)

    quantized, scales = _fp8_block_quant_2d(source)
    dequantized = dequantize_fp8_block_2d(quantized, scales)

    assert tuple(scales.shape) == (2, 2, 2)
    assert torch.all(scales[1] > scales[0])
    expanded = torch.repeat_interleave(
        torch.repeat_interleave(scales, BLOCK_SIZE, dim=-2), BLOCK_SIZE, dim=-1
    )
    torch.testing.assert_close(dequantized, quantized.to(torch.float32) * expanded, rtol=0, atol=0)


def test_fp8_zero_blocks_match_public_flashinfer_scale_semantics():
    activations = torch.zeros((2, BLOCK_SIZE), dtype=torch.bfloat16)
    weights = torch.zeros((2, BLOCK_SIZE, BLOCK_SIZE), dtype=torch.bfloat16)

    activation_fp8, activation_scales = _fp8_block_quant_1d(activations)
    weight_fp8, weight_scales = _fp8_block_quant_2d(weights)

    assert torch.count_nonzero(activation_fp8.to(torch.float32)).item() == 0
    assert torch.count_nonzero(weight_fp8.to(torch.float32)).item() == 0
    assert torch.equal(activation_scales, torch.ones_like(activation_scales))
    assert torch.equal(weight_scales, torch.ones_like(weight_scales))


def test_workload_generation_is_seed_deterministic():
    shape = MoeShape(
        seq_lens=(3,),
        num_experts=2,
        top_k=1,
        num_local_experts=2,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
    )

    first = build_workload_tensors(shape, seq_len=3, seed=17)
    repeated = build_workload_tensors(shape, seq_len=3, seed=17)
    changed = build_workload_tensors(shape, seq_len=3, seed=18)

    assert first.keys() == repeated.keys()
    assert all(torch.equal(first[name], repeated[name]) for name in first)
    assert any(not torch.equal(first[name], changed[name]) for name in first)


def test_coverage_preset_sweeps_core_dimensions():
    shapes = PRESET_SHAPES["coverage"]

    assert {1, 2, 4, 8}.issubset({shape.top_k for shape in shapes})
    assert {1, 16, 64}.issubset({seq_len for shape in shapes for seq_len in shape.seq_lens})
    assert {0.0, 2.0, 8.0}.issubset({shape.routing_skew for shape in shapes})
    assert {1, 2, 4, 8}.issubset({shape.num_local_experts for shape in shapes})
    assert len({shape.local_expert_offset for shape in shapes}) >= 5
    assert {"deepseek-v3-r1-local-slice", "qwen3-235b-a22b-local-slice"}.issubset(
        {shape.model_tag for shape in shapes}
    )
    assert any(
        shape.routing_method == "deepseek_v3"
        and shape.n_group == 8
        and shape.topk_group == 4
        and shape.routed_scaling_factor == 2.5
        for shape in shapes
    )
    assert all(shape.top_k < shape.num_experts for shape in shapes)


def test_moe_shape_rejects_top_k_equal_to_num_experts():
    with pytest.raises(ValueError, match="top_k"):
        MoeShape(num_experts=8, top_k=8).validate()


def test_deepseek_routing_definition_and_solution_match_public_api():
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=8,
        top_k=2,
        num_local_experts=4,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
        routing_bias_amplitude=0.1,
        routed_scaling_factor=2.5,
        routing_method="deepseek_v3",
        n_group=2,
        topk_group=1,
    )

    definition = build_definition(shape)
    solution = build_solution(definition)
    reference = definition["reference"]
    source = solution["sources"][0]["content"]

    assert "ds_routing_topk2_ng2_kg1" in definition["name"]
    assert list(definition["inputs"])[-5:] == [
        "top_k",
        "n_group",
        "topk_group",
        "local_expert_offset",
        "routed_scaling_factor",
    ]
    assert "torch.sigmoid" in reference
    assert "group_scores" in reference
    assert "routing_method_type=2" in source
    assert "norm_topk_prob=True" in source
    assert "n_group=int(n_group)" in source


def test_deepseek_routing_workload_has_nonzero_bias():
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=8,
        top_k=2,
        num_local_experts=4,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
        routing_bias_amplitude=0.1,
        routed_scaling_factor=2.5,
        routing_method="deepseek_v3",
        n_group=2,
        topk_group=1,
    )

    tensors = build_workload_tensors(shape, seq_len=2, seed=0)

    assert torch.count_nonzero(tensors["routing_bias"]).item() > 0
    assert tensors["routing_bias"].dtype == torch.bfloat16


@pytest.mark.requires_torch_cuda
def test_public_flashinfer_moe_full_and_ep_slice_correctness(monkeypatch: pytest.MonkeyPatch):
    try:
        flashinfer_version = Version(metadata.version("flashinfer-python"))
    except metadata.PackageNotFoundError:
        pytest.skip("flashinfer-python is not installed")
    if flashinfer_version < Version("0.6.14"):
        pytest.skip("public MoE correctness test requires flashinfer-python>=0.6.14")

    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBIN_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBINS_REPOSITORY", raising=False)
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    result = validate_public_moe_correctness(
        seq_len=16,
        num_experts=8,
        top_k=2,
        hidden_size=1024,
        intermediate_size=512,
        shard_size=2,
        seed=0,
    )

    assert all(count > 0 for count in result["selected_expert_counts"])
    assert result["sum_bf16_reference_slices_vs_full_reference"]["passed"]
    assert result["full_kernel_vs_reference"]["passed"]
    assert result["sum_kernel_slices_vs_full_reference"]["passed"]
    assert all(shard["passed"] for shard in result["shards"])
