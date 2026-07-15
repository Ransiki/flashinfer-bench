import json
from pathlib import Path

import safetensors.torch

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

    metadata = json.loads(
        (root / "metadata" / "moe_matrix.json").read_text(encoding="utf-8")
    )
    targets = list_benchmark_targets(root)

    assert metadata["num_workloads"] == len(targets)
    assert metadata["solution_base_name"] == SOLUTION_NAME
    assert len(targets) >= 3
    assert any(
        workload["inputs"]["local_expert_offset"]["value"] != 0
        for _, workload in targets
    )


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
        "solution": SOLUTION_NAME,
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

    assert solution_name == SOLUTION_NAME
    assert latency == 1.25
