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
- `coverage`: DeepSeek-V3/R1 and Qwen3-235B-A22B local-rank expert-slice shapes using
  default routing with skewed logits toward local experts.
- `perf`: the same model-sourced shapes with additional sequence lengths for manual or nightly
  performance checks.

Manual shape generation is still available by omitting `--preset` and passing `--seq-len`,
`--hidden-size`, `--intermediate-size`, `--num-experts`, `--num-local-experts`, `--top-k`,
`--local-expert-offset`, and `--routing-skew`.

Run through `flashinfer-bench`:

```bash
flashinfer-bench run --local tmp/moe-trace \
  --solutions flashinfer_fp8_block_scale_moe \
  --warmup-runs 10 \
  --iterations 50 \
  --num-trials 1
```

For `coverage` or `perf`, omit `--solutions` to run all generated FlashInfer solutions. Multi-definition
trace-sets suffix the solution name with the definition name so each solution remains uniquely
bound to one definition.

Use `--config examples/moe/eval_config.yaml` for the model-sourced `coverage` and `perf`
presets. Their larger FP8 reductions need a looser absolute tolerance than the small smoke case.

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

Current scope is intentionally default-routing FP8 block-scale MoE through the public FlashInfer
release and online cubin path. It does not yet cover DeepSeekV3 routing semantics, grouped top-k
routing, end-to-end TP/EP execution, or private activation/cubin paths.
