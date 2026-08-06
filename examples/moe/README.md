# FlashInfer MoE Benchmark

This example builds portable FP8 block-scale and W4A8 MoE benchmarks for
`flashinfer-bench`.

The generated solutions cover three public FlashInfer execution paths:

- TRTLLM-Gen FP8 block-scale through `trtllm_fp8_block_scale_moe`.
- TRTLLM-Gen W4A8 through `trtllm_fp4_block_scale_moe`.
- CUTLASS W4A8 through `cutlass_fused_moe`.

W4A8 means MXFP4 expert weights and MXFP8 activations; it is not the NvFP4 x NvFP4 W4A4 path.
No solution passes private cubin arguments or uses local cubin pools, and all solutions fix the
activation to public SwiGLU.

This example targets the latest FlashInfer release API and is currently validated with public
`flashinfer-python==0.6.16.post1`. FP8 requires `flashinfer-python>=0.6.14`; W4A8 requires
`flashinfer-python>=0.6.15` and an SM100/SM103 Blackwell GPU for public MXFP4/MXFP8 workload
generation and execution.

Generate a local trace-set:

```bash
python -m examples.moe.generate_trace_set \
  --out tmp/moe-trace \
  --preset smoke \
  --overwrite
```

Available presets:

- `smoke`: one small correctness/perf sanity workload.
- `correctness`: a small full-expert case plus two complementary EP slices.
- `coverage`: 24 workloads covering token counts `1/16/64`, top-k `1/2/4/8`, balanced through
  heavily skewed routing, local expert counts `1/2/4/8/16`, multiple offsets, and one representative
  Qwen3-235B-A22B shape plus both default-routing and real DeepSeek-V3 routing variants.
- `nightly`: 33 workloads: the coverage matrix plus model-sourced token counts through 256.
- `w4a8-smoke`: one small MXFP4 x MXFP8 correctness/performance sanity workload.
- `w4a8`: four workloads covering token counts `1/16/64` plus a real DeepSeek-V3 W4A8 local
  expert slice with grouped routing.

Manual shape generation is still available by omitting `--preset` and passing `--seq-len`,
`--hidden-size`, `--intermediate-size`, `--num-experts`, `--num-local-experts`, `--top-k`,
`--local-expert-offset`, and `--routing-skew`. DeepSeek-V3 routing additionally uses
`--routing-method deepseek_v3`, `--n-group`, `--topk-group`, `--routing-bias-amplitude`, and
`--routed-scaling-factor`. Manual W4A8 generation additionally passes
`--quantization w4a8_mxfp4_mxfp8`; `--quantization-device` selects the Blackwell device used by
the public quantization helpers.

Generate W4A8 workloads:

```bash
env -u FLASHINFER_PRIVATE_CUBIN_DIR \
    -u FLASHINFER_PRIVATE_CUBINS_REPOSITORY \
    -u FLASHINFER_NO_DOWNLOAD \
  python -m examples.moe.generate_trace_set \
    --out tmp/moe-w4a8 \
    --preset w4a8-smoke \
    --quantization-device cuda:0 \
    --overwrite
```

Run through `flashinfer-bench`:

```bash
flashinfer-bench run --local tmp/moe-trace \
  --solutions flashinfer_fp8_block_scale_moe \
  --warmup-runs 10 \
  --iterations 50 \
  --num-trials 3
```

W4A8 definitions generate both TRTLLM-Gen and CUTLASS solutions. Omit `--solutions` to run both.
For multi-definition presets, solution names are suffixed with the definition name so each solution
remains uniquely bound to one definition. The first CUTLASS run JIT-compiles the public fused-MoE
module and can take several minutes; subsequent runs reuse the FlashInfer cache.

The runner executes the definition's independent Torch reference before timing every solution. The
low-bit evaluator writes maximum absolute/relative error and matched ratio into every output trace.
`examples/moe/eval_config.yaml` uses the public FlashInfer FP8 fused-MoE test policy: `atol=0.1`,
`rtol=0.2`, and at least 85% matched BF16 output elements. These tolerances account for fused FP8
GEMM accumulation and are applied as a hard pass/fail gate, with detailed errors stored in traces.
For W4A8, use `examples/moe/eval_config_w4a8.yaml`, matching the public `FP4Moe` fixture:
`atol=0.1`, `rtol=0.85`, and at least 92% matched BF16 output elements.

Run the focused full-expert and EP-slice correctness diagnostic:

```bash
python -m examples.moe.validate_correctness \
  --output tmp/moe-correctness.json
```

This uses one deterministic full-expert workload to check the full kernel, each local expert slice,
the sum of reference slices, and the sum of kernel slices against the same full Torch reference.

Run the independent standalone benchmark on the same trace-set:

```bash
python -m examples.moe.standalone_bench \
  --trace-set tmp/moe-trace \
  --solution flashinfer_fp8_block_scale_moe \
  --all \
  --warmup-runs 10 \
  --iterations 50 \
  --repeats 3 \
  --output tmp/moe-standalone.json
```

For W4A8, run the standalone command once with
`--solution flashinfer_w4a8_block_scale_moe` and once with
`--solution flashinfer_cutlass_w4a8_moe`.

Compare migrated flashinfer-bench latency against the standalone result:

```bash
python -m examples.moe.compare_perf \
  --standalone-json tmp/moe-standalone.json \
  --trace-set tmp/moe-trace \
  --max-regression 0.05
```

The standalone path uses `flashinfer.testing.bench_gpu_time_with_cupti` with the same
`cold_l2_cache=True` and `use_cuda_graph=False` timing settings as `flashinfer-bench`.
This keeps the migration comparison focused on the data-model integration rather than timing
method differences.

Current scope covers FP8 block-scale and W4A8 MXFP4 x MXFP8 MoE with default routing and
DeepSeek-V3 sigmoid/correction-bias/grouped-top-k routing through the public FlashInfer release.
The W4A8 workload stores one canonical linear MXFP4/UE8M0 layout. Each solution converts and caches
its backend-specific layout before timed execution. Workloads for different token counts share one
static expert-weight blob instead of duplicating model weights. The example validates the numerical
contract of local EP slices, but does not run a distributed TP/EP process group. Private
activation/cubin paths remain out of scope.
