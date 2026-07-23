"""Compare standalone MoE latency against flashinfer-bench trace output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from examples.moe.common import write_json


def _load_standalone(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    return [data]


def _find_bench_latency(
    trace_set: Path, definition: str, workload_uuid: str, solution_name: Optional[str]
) -> tuple[str, float]:
    candidates = []
    for path in sorted((trace_set / "traces").rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            trace = json.loads(line)
            if trace.get("definition") != definition:
                continue
            if trace.get("workload", {}).get("uuid") != workload_uuid:
                continue
            if solution_name is not None:
                trace_solution = trace.get("solution") or ""
                if trace_solution != solution_name and not trace_solution.startswith(
                    f"{solution_name}__"
                ):
                    continue
            evaluation = trace.get("evaluation") or {}
            if evaluation.get("status") != "PASSED":
                continue
            performance = evaluation.get("performance") or {}
            latency = performance.get("latency_ms")
            if latency is None:
                continue
            candidates.append((trace.get("solution"), float(latency)))

    if not candidates:
        raise ValueError(
            "no passed flashinfer-bench trace found for "
            f"definition={definition!r} workload={workload_uuid!r} solution={solution_name!r}"
        )
    return candidates[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standalone-json", type=Path, required=True)
    parser.add_argument("--trace-set", type=Path, required=True)
    parser.add_argument("--solution", default=None)
    parser.add_argument("--max-regression", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    standalone_results = _load_standalone(args.standalone_json)
    results: List[Dict[str, Any]] = []
    for standalone in standalone_results:
        requested_solution = args.solution
        if requested_solution is None:
            requested_solution = standalone.get("solution", "").removesuffix("_standalone") or None
        solution_name, bench_latency = _find_bench_latency(
            args.trace_set,
            standalone["definition"],
            standalone["workload_uuid"],
            requested_solution,
        )

        standalone_latency = float(standalone["latency_ms"])
        ratio = bench_latency / standalone_latency
        passed = ratio <= 1.0 + args.max_regression
        results.append(
            {
                "passed": passed,
                "definition": standalone["definition"],
                "workload_uuid": standalone["workload_uuid"],
                "solution": solution_name,
                "standalone_latency_ms": standalone_latency,
                "flashinfer_bench_latency_ms": bench_latency,
                "ratio": ratio,
                "max_regression": args.max_regression,
            }
        )

    if len(results) == 1:
        result: Dict[str, Any] = results[0]
    else:
        result = {
            "passed": all(item["passed"] for item in results),
            "num_results": len(results),
            "max_ratio": max(item["ratio"] for item in results),
            "max_regression": args.max_regression,
            "results": results,
        }
    if args.output:
        write_json(result, args.output)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
