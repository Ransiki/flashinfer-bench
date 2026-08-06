import json
from pathlib import Path

import safetensors.torch
import torch

import examples.moe.common as moe_common
from examples.moe.compare_perf import _find_bench_latency
from examples.moe.common import (
    BLOCK_SIZE,
    FLASHINFER_FP8_MOE_SOLUTION_SOURCE,
    PRESET_SHAPES,
    SOLUTION_NAME,
    MoeShape,
    build_definition,
    build_solution,
    create_trace_set,
    create_trace_set_from_shapes,
    list_benchmark_targets,
)
from examples.moe.models import W4A8_QUANTIZATION
from examples.moe.w4a8 import W4A8_CUTLASS_SOLUTION_NAME, W4A8_SOLUTION_NAME
from flashinfer_bench.data import TraceSet


def test_moe_solution_uses_public_swiglu_path():
    source = FLASHINFER_FP8_MOE_SOLUTION_SOURCE

    assert "trtllm_fp8_block_scale_moe" in source
    assert "ActivationType.Swiglu" in source
    assert "ActivationType.Situ" not in source
    assert "is_private" not in source
    assert "local_cubins" not in source


def test_moe_trace_set_is_loadable(tmp_path: Path):
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=2,
        top_k=1,
        num_local_experts=2,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
    )
    root = create_trace_set(tmp_path / "trace", shape, overwrite=True)

    definition_paths = list((root / "definitions").rglob("*.json"))
    solution_paths = list((root / "solutions").rglob("*.json"))
    workload_paths = list((root / "workloads").rglob("*.jsonl"))
    assert len(definition_paths) == 1
    assert len(solution_paths) == 1
    assert len(workload_paths) == 1

    definition = json.loads(definition_paths[0].read_text(encoding="utf-8"))
    solution = json.loads(solution_paths[0].read_text(encoding="utf-8"))
    workload_trace = json.loads(workload_paths[0].read_text(encoding="utf-8").strip())
    workload = workload_trace["workload"]

    assert definition["op_type"] == "moe"
    assert "moe_fp8_block_scale" in definition["name"]
    assert solution["name"] == SOLUTION_NAME
    assert solution["definition"] == definition["name"]
    assert workload_trace["definition"] == definition["name"]
    assert set(workload["axes"]) == {"seq_len"}

    hidden_spec = workload["inputs"]["hidden_states"]
    tensors = safetensors.torch.load_file(root / hidden_spec["path"])
    assert str(tensors["hidden_states"].dtype) == "torch.float8_e4m3fn"
    assert (tensors["hidden_states_scale"] > 0).all().item()


def test_moe_matrix_trace_set_contains_offsets_and_metadata(tmp_path: Path):
    assert "coverage" in PRESET_SHAPES

    root = create_trace_set_from_shapes(
        tmp_path / "trace",
        (
            MoeShape(
                seq_lens=(2, 3),
                num_experts=2,
                top_k=1,
                num_local_experts=2,
                hidden_size=BLOCK_SIZE,
                intermediate_size=BLOCK_SIZE,
            ),
            MoeShape(
                seq_lens=(2,),
                num_experts=4,
                top_k=1,
                num_local_experts=2,
                local_expert_offset=1,
                routing_skew=2.0,
                hidden_size=BLOCK_SIZE,
                intermediate_size=BLOCK_SIZE,
            ),
        ),
        overwrite=True,
    )

    metadata = json.loads((root / "metadata" / "moe_matrix.json").read_text(encoding="utf-8"))
    targets = list_benchmark_targets(root)

    assert metadata["num_workloads"] == len(targets)
    assert metadata["solution_base_name"] == SOLUTION_NAME
    assert len(targets) >= 3
    assert any(workload["inputs"]["local_expert_offset"]["value"] != 0 for _, workload in targets)
    multi_workload_definition = next(
        definition["name"]
        for definition, _ in targets
        if sum(item[0]["name"] == definition["name"] for item in targets) == 2
    )
    shared_workloads = [
        workload
        for definition, workload in targets
        if definition["name"] == multi_workload_definition
    ]
    assert len({item["inputs"]["gemm1_weights"]["path"] for item in shared_workloads}) == 1
    assert len({item["inputs"]["hidden_states"]["path"] for item in shared_workloads}) == 2


def test_moe_definition_and_solution_validate_without_flashinfer_import():
    shape = MoeShape(
        seq_lens=(2,),
        num_experts=2,
        top_k=1,
        num_local_experts=2,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
    )
    definition = build_definition(shape)
    solution = build_solution(definition)

    assert definition["name"] == solution["definition"]
    assert solution["spec"]["destination_passing_style"] is False
    assert solution["sources"][0]["path"] == "flashinfer_fp8_moe.py"


def test_w4a8_trace_set_loads_both_solutions(tmp_path: Path, monkeypatch):
    shape = MoeShape(
        seq_lens=(1,),
        num_experts=8,
        top_k=2,
        num_local_experts=8,
        hidden_size=BLOCK_SIZE,
        intermediate_size=BLOCK_SIZE,
        quantization=W4A8_QUANTIZATION,
    )

    def fake_workload_tensors(*args, include_static=True, **kwargs):
        tensors = {
            "routing_logits": torch.zeros((1, 8), dtype=torch.float32),
            "routing_bias": torch.zeros(8, dtype=torch.bfloat16),
            "hidden_states": torch.zeros((1, BLOCK_SIZE), dtype=torch.float8_e4m3fn),
            "hidden_states_scale": torch.ones((1, 4), dtype=torch.float8_e4m3fn),
        }
        if include_static:
            tensors.update(
                {
                    "gemm1_weights": torch.zeros(
                        (8, 2 * BLOCK_SIZE, BLOCK_SIZE // 2), dtype=torch.int8
                    ),
                    "gemm1_weights_scale": torch.ones((8, 2 * BLOCK_SIZE, 4), dtype=torch.int8),
                    "gemm2_weights": torch.zeros(
                        (8, BLOCK_SIZE, BLOCK_SIZE // 2), dtype=torch.int8
                    ),
                    "gemm2_weights_scale": torch.ones((8, BLOCK_SIZE, 4), dtype=torch.int8),
                }
            )
        return tensors

    monkeypatch.setattr(moe_common, "build_workload_tensors", fake_workload_tensors)
    root = create_trace_set(tmp_path / "trace", shape, overwrite=True)
    trace_set = TraceSet.from_path(str(root))
    definition_name = next(iter(trace_set.definitions))

    assert [solution.name for solution in trace_set.solutions[definition_name]] == [
        W4A8_CUTLASS_SOLUTION_NAME,
        W4A8_SOLUTION_NAME,
    ]
    assert all(
        workload.solution is None and workload.evaluation is None
        for workload in trace_set.workloads[definition_name]
    )


def test_moe_compare_reads_bench_traces(tmp_path: Path):
    trace_root = tmp_path / "trace"
    trace_path = trace_root / "traces" / "baseline" / "moe" / "def.jsonl"
    trace_path.parent.mkdir(parents=True)
    old_trace = {
        "definition": "def",
        "workload": {"uuid": "wl", "axes": {"seq_len": 1}, "inputs": {}},
        "solution": SOLUTION_NAME,
        "evaluation": {
            "status": "PASSED",
            "performance": {
                "latency_ms": 0.5,
                "reference_latency_ms": 10.0,
                "speedup_factor": 20.0,
            },
        },
    }
    trace = {
        "definition": "def",
        "workload": {"uuid": "wl", "axes": {"seq_len": 1}, "inputs": {}},
        "solution": f"{SOLUTION_NAME}__def",
        "evaluation": {
            "status": "PASSED",
            "performance": {
                "latency_ms": 1.25,
                "reference_latency_ms": 10.0,
                "speedup_factor": 8.0,
            },
        },
    }
    trace_path.write_text(json.dumps(old_trace) + "\n" + json.dumps(trace) + "\n", encoding="utf-8")

    solution_name, latency = _find_bench_latency(trace_root, "def", "wl", SOLUTION_NAME)

    assert solution_name == f"{SOLUTION_NAME}__def"
    assert latency == 1.25
