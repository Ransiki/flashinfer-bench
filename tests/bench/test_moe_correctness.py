from importlib import metadata

import pytest
import torch
from packaging.version import Version

from examples.moe.common import (
    BLOCK_SIZE,
    FP8_QUANTIZATION,
    PRESET_SHAPES,
    MoeShape,
    _fp8_block_quant_1d,
    _fp8_block_quant_2d,
    build_definition,
    build_solution,
    build_solutions,
    build_workload_tensors,
    dequantize_fp8_block_1d,
    dequantize_fp8_block_2d,
)
from examples.moe.correctness import validate_public_moe_correctness
from examples.moe.w4a8 import W4A8_CUTLASS_SOLUTION_NAME, W4A8_QUANTIZATION, W4A8_SOLUTION_NAME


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


def test_w4a8_definition_and_solution_match_public_api():
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=8,
        top_k=2,
        num_local_experts=4,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
        quantization=W4A8_QUANTIZATION,
    )

    definition = build_definition(shape)
    solution = build_solution(definition)
    solutions = build_solutions(definition)
    source = solution["sources"][0]["content"]

    assert definition["name"].startswith("moe_w4a8_mxfp4_mxfp8_default_routing")
    assert "quantization:w4a8" in definition["tags"]
    assert not any(tag.startswith(("fi_api:", "cubin:")) for tag in definition["tags"])
    assert definition["inputs"]["hidden_states"]["dtype"] == "float8_e4m3fn"
    assert definition["inputs"]["gemm1_weights"]["dtype"] == "int8"
    assert definition["inputs"]["gemm1_weights_scale"]["dtype"] == "int8"
    assert not any(
        suffix in input_name
        for input_name in definition["inputs"]
        for suffix in ("_linear", "_cutlass")
    )
    assert not any(input_name.startswith("output") for input_name in definition["inputs"])
    assert solution["name"] == W4A8_SOLUTION_NAME
    assert "trtllm_fp4_block_scale_moe" in source
    assert "_prepare_trtllm_weight_layout" in source
    assert "routing_method_type=0" in source
    assert "FLASHINFER_PRIVATE_CUBIN_DIR" in source
    assert "ActivationType.Situ" not in source
    assert [item["name"] for item in solutions] == [W4A8_SOLUTION_NAME, W4A8_CUTLASS_SOLUTION_NAME]
    cutlass_source = solutions[1]["sources"][0]["content"]
    assert "cutlass_fused_moe" in cutlass_source
    assert "_prepare_cutlass_scale_layout" in cutlass_source
    assert "use_mxfp8_act_scaling=True" in cutlass_source
    assert "swizzled_input_sf=False" in cutlass_source


def test_solution_definition_mapping_is_quantization_specific():
    all_shapes = {shape for shapes in PRESET_SHAPES.values() for shape in shapes}
    for shape in all_shapes:
        definition = build_definition(shape)
        solutions = build_solutions(definition)
        solution_names = [solution["name"].split("__", 1)[0] for solution in solutions]
        assert not any(tag.startswith(("fi_api:", "cubin:")) for tag in definition.get("tags", ()))
        if shape.quantization == W4A8_QUANTIZATION:
            assert solution_names == [W4A8_SOLUTION_NAME, W4A8_CUTLASS_SOLUTION_NAME]
        else:
            assert solution_names == ["flashinfer_fp8_block_scale_moe"]
        assert all(solution["definition"] == definition["name"] for solution in solutions)


def test_w4a8_presets_cover_smoke_and_real_deepseek_routing():
    assert len(PRESET_SHAPES["w4a8-smoke"]) == 1
    shapes = PRESET_SHAPES["w4a8"]

    assert all(shape.quantization == W4A8_QUANTIZATION for shape in shapes)
    assert any(
        shape.routing_method == "default" and {1, 16, 64}.issubset(set(shape.seq_lens))
        for shape in shapes
    )
    assert any(
        shape.routing_method == "deepseek_v3"
        and shape.num_experts == 256
        and shape.top_k == 8
        and shape.n_group == 8
        and shape.topk_group == 4
        and shape.hidden_size == 7168
        and shape.intermediate_size == 2048
        for shape in shapes
    )
    assert all(
        shape.quantization == FP8_QUANTIZATION
        for preset in ("smoke", "correctness", "coverage", "nightly")
        for shape in PRESET_SHAPES[preset]
    )


@pytest.mark.requires_torch_cuda
def test_public_w4a8_quantization_layout(monkeypatch: pytest.MonkeyPatch):
    try:
        flashinfer_version = Version(metadata.version("flashinfer-python"))
    except metadata.PackageNotFoundError:
        pytest.skip("flashinfer-python is not installed")
    if flashinfer_version < Version("0.6.15"):
        pytest.skip("public W4A8 test requires flashinfer-python>=0.6.15")

    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBIN_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBINS_REPOSITORY", raising=False)
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=4,
        top_k=2,
        num_local_experts=2,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
        quantization=W4A8_QUANTIZATION,
    )

    tensors = build_workload_tensors(shape, seq_len=2, seed=0, quantization_device="cuda:0")

    assert tensors["hidden_states"].dtype == torch.float8_e4m3fn
    assert tuple(tensors["hidden_states_scale"].shape) == (2, BLOCK_SIZE // 32)
    assert tensors["gemm1_weights"].dtype == torch.int8
    assert tensors["gemm1_weights"].shape[-1] == BLOCK_SIZE // 2
    assert tensors["gemm1_weights_scale"].dtype == torch.int8
    assert set(tensors) == {
        "routing_logits",
        "routing_bias",
        "hidden_states",
        "hidden_states_scale",
        "gemm1_weights",
        "gemm1_weights_scale",
        "gemm2_weights",
        "gemm2_weights_scale",
    }


@pytest.mark.requires_torch_cuda
def test_public_w4a8_solutions_share_canonical_workload(monkeypatch: pytest.MonkeyPatch):
    try:
        flashinfer_version = Version(metadata.version("flashinfer-python"))
    except metadata.PackageNotFoundError:
        pytest.skip("flashinfer-python is not installed")
    if flashinfer_version < Version("0.6.15"):
        pytest.skip("public W4A8 test requires flashinfer-python>=0.6.15")

    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBIN_DIR", raising=False)
    monkeypatch.delenv("FLASHINFER_PRIVATE_CUBINS_REPOSITORY", raising=False)
    monkeypatch.delenv("FLASHINFER_NO_DOWNLOAD", raising=False)
    shape = MoeShape(
        seq_lens=(16,),
        num_experts=8,
        top_k=2,
        num_local_experts=8,
        hidden_size=1024,
        intermediate_size=512,
        quantization=W4A8_QUANTIZATION,
    )
    definition = build_definition(shape)
    tensors = build_workload_tensors(shape, seq_len=16, seed=7, quantization_device="cuda:0")
    scalar_inputs = {
        "top_k": shape.top_k,
        "local_expert_offset": shape.local_expert_offset,
        "routed_scaling_factor": shape.routed_scaling_factor,
    }
    args = [
        tensors[name].to("cuda:0") if name in tensors else scalar_inputs[name]
        for name in definition["inputs"]
    ]

    reference_namespace: dict = {}
    exec(definition["reference"], reference_namespace)
    reference = reference_namespace["run"](*args)
    outputs = []
    for solution in build_solutions(definition):
        namespace: dict = {}
        exec(solution["sources"][0]["content"], namespace)
        output = namespace["run"](*args)
        assert output.shape == reference.shape
        assert output.dtype == reference.dtype
        assert torch.isfinite(output.to(torch.float32)).all()
        diff = (output.to(torch.float32) - reference.to(torch.float32)).abs()
        matched_ratio = ((diff <= 0.1) | (diff <= 0.85 * reference.abs())).float().mean()
        assert matched_ratio.item() >= 0.92
        outputs.append(output)

    backend_diff = (outputs[0].to(torch.float32) - outputs[1].to(torch.float32)).abs()
    backend_matched_ratio = (
        ((backend_diff <= 0.1) | (backend_diff <= 0.85 * outputs[0].abs())).float().mean()
    )
    assert backend_matched_ratio.item() >= 0.92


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
