"""Run the standalone public FlashInfer FP8 MoE benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from examples.moe.common import (
    public_runtime_env_summary,
    time_all_flashinfer_fp8_moe,
    time_flashinfer_fp8_moe,
    write_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-set", type=Path, required=True)
    parser.add_argument("--definition")
    parser.add_argument("--workload-uuid")
    parser.add_argument("--solution", help="Generated solution name or base name.")
    parser.add_argument("--all", action="store_true", help="Benchmark all matching workloads.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.all:
        result = time_all_flashinfer_fp8_moe(
            args.trace_set,
            definition_name=args.definition,
            workload_uuid=args.workload_uuid,
            device=args.device,
            warmup_runs=args.warmup_runs,
            iterations=args.iterations,
            repeats=args.repeats,
            solution_name=args.solution,
        )
        for item in result:
            item["flashinfer_env"] = public_runtime_env_summary()
    else:
        result = time_flashinfer_fp8_moe(
            args.trace_set,
            definition_name=args.definition,
            workload_uuid=args.workload_uuid,
            device=args.device,
            warmup_runs=args.warmup_runs,
            iterations=args.iterations,
            repeats=args.repeats,
            solution_name=args.solution,
        )
        result["flashinfer_env"] = public_runtime_env_summary()

    if args.output:
        write_json(result, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
