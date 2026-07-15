# FlashInfer MoE Benchmark

This example builds a portable FP8 block-scale MoE benchmark for `flashinfer-bench`.

The generated solution calls `flashinfer.fused_moe.trtllm_fp8_block_scale_moe` through the
public FlashInfer Python API. It does not pass private cubin arguments, does not use local cubin
pools, and fixes the activation to public SwiGLU.

This example targets the latest FlashInfer release API. As of this implementation, install
`flashinfer-python>=0.6.14`; older releases such as `0.6.4` do not expose the same MoE signature.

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

Manual shape generation is still available by omitting `--preset` and passing `--seq-len`,
`--hidden-size`, `--intermediate-size`, `--num-experts`, `--num-local-experts`, `--top-k`,
`--local-expert-offset`, and `--routing-skew`. DeepSeek-V3 routing additionally uses
`--routing-method deepseek_v3`, `--n-group`, `--topk-group`, `--routing-bias-amplitude`, and
`--routed-scaling-factor`.

Run through `flashinfer-bench`:

```bash
flashinfer-bench run --local tmp/moe-trace \
  --solutions flashinfer_fp8_block_scale_moe \
  --warmup-runs 10 \
  --iterations 50 \
  --num-trials 1
```

For multi-definition presets, omit `--solutions` to run all generated FlashInfer solutions. Multi-definition
trace-sets suffix the solution name with the definition name so each solution remains uniquely
bound to one definition.

The runner executes the definition's independent Torch reference before timing every solution. The
low-bit evaluator writes maximum absolute/relative error and matched ratio into every output trace.
`examples/moe/eval_config.yaml` uses the public FlashInfer FP8 fused-MoE test policy: `atol=0.1`,
`rtol=0.2`, and at least 85% matched BF16 output elements. These tolerances account for fused FP8
GEMM accumulation and are applied as a hard pass/fail gate, with detailed errors stored in traces.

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
  --all \
  --warmup-runs 10 \
  --iterations 50 \
  --repeats 1 \
  --output tmp/moe-standalone.json
```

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

Current scope covers default routing and DeepSeek-V3 sigmoid/correction-bias/grouped-top-k routing
through the public FlashInfer release and online cubin path. It validates the numerical contract of
local EP slices, but does not run a distributed TP/EP process group. Private activation/cubin paths
remain out of scope.
