# Gemma 4 benchmark and correctness checks

Use the released `gemma4_eval_package` as input. The runner reads the original
benchmark JSON, text prompts and media manifest, and verifies the media files
against the published checksums. Run from a checkout with a built and installed
InfiniLM that includes the benchmark trace scopes, registers Gemma 4, and loads
the target device providers. Use the same checkpoint files for both engines.

## Decode graphs

Pass `--graph` to request single-row static BF16 decode graphs on Mars or MetaX.
Use `INFINILM_REQUIRE_DEVICE_GRAPH=1` for validation and check the actual
`execution` counts in the native report. A `mixed_graph` step launches device
graphs interleaved with host-dispatched device attention. The `capture`
subcommand saves correctness artifacts and does not enable graphs by itself.
See the [walkthrough and regression test](../../docs/gemma4_graph_decode.md).

## Full suite

```bash
python scripts/gemma4_eval/run.py suite --eval-root /data/eval_gemma4 \
    --model /data/models/gemma-4-E2B-it --output results/e2b
```

The suite launches each mode in its own process and writes its exit code to
`suite.json`. For 31B, use `--tp 2 --hf-device-map balanced`. Set the experiment
options once when launching the suite.

## Mars X203 and MetaX C550

Use `--device mars` for HPCC and `--device metax` for MACA (the default).
Build InfiniRT with `-DWITH_CPU=ON` and the target accelerator enabled.
InfiniLM creates host input tensors via `from_list` before transfer. Rebuild
InfiniLM after changing InfiniRT because its headers select enabled devices
at compile time. Install all components into the same prefix.

MetaX uses `docs/ops_metax_gemma4.json`. Add `-DINFINIOPS_METAX_MC_FLASH=ON`
to the InfiniOps build for native BF16 single-row decode with mcFlashAttn.
See [C550 build and replay checks](../../docs/gemma4_graph_decode.md#metax-c550-原生-mcflashattn).
Run `graph_stability.py` with `--device metax` for MACA.

Mars uses `docs/ops_mars_gemma4.json`. Add `-DINFINIOPS_MARS_HC_FLASH=ON`
to enable native BF16 decode attention with hcFlashAttn.

Keep both options off for strict comparisons. Native attention changes BF16
reduction order. In the [December 20 experiments](../../docs/gemma4_experiments.md),
12 of 14 Mars sequences matched eager and none matched all logits bit for bit.
On MetaX, 71 of 73 sequences matched eager. E4B first diverged on image-001
at token 7. On a 64 GiB Mars X203, the 31B stress test with a 2048-token cache
left about 1.25 MiB free with native attention. Check memory headroom before
enabling it. These measurements cover dense models.

Both manifests request `FlashAttnWithKvcache` slot 1. InfiniOps registers
that slot only when the matching native provider is compiled. Static decode
uses it for a single BF16 row with head dimension 256 or 512, a device KV
slot writer, and a device length tensor. Other supported graph configurations
keep segmented replay. Rebuild and restart the process when switching
providers. The 26B MoE expert-parallel benchmark runs without `--graph`.

The reduced NVIDIA manifest (`docs/ops_nvidia_gemma4_fusion.json`) exercises
the CUDA fusion and grouped-expert tests. It does not qualify audio or the
Mars/MetaX device-routing path. The pinned native Clip, Softplus and
RoutedExperts implementations target Mars and MetaX. Router/expert decode
fusion is similarly gated on those devices in the model.
For Mars, set the following InfiniOps CMake options from the InfiniLM root
in an HPCC environment with `htcc` on PATH.

```bash
OPS_SRC="$PWD/third_party/InfiniCore/submodules/InfiniOps"
cmake -S "$OPS_SRC" -B build/ops-mars -DWITH_MARS=ON \
    -DCMAKE_CXX_COMPILER="$OPS_SRC/scripts/htcc_wrapper.sh" \
    -DINFINI_OPS_OPS="$PWD/docs/ops_mars_gemma4.json" \
    -DINFINI_RT_ROOT="$INFINI_ROOT" -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
cmake --build build/ops-mars -j 8
cmake --install build/ops-mars
```

After rebuilding and installing InfiniLM, check device availability and run
the model tests. Tests require local checkpoints and benchmark assets.

```bash
python -c 'import infinilm._core as c; print(c.get_device_count("cpu"), c.get_device_count("mars"))'
GEMMA4_DEVICE=mars python -m pytest -rs test/runtime/test_provider_device.py test/models/gemma4
python scripts/gemma4_eval/run.py trace --device mars --eval-root /data/eval_gemma4 \
    --model /data/models/gemma-4-E2B-it --output results/mars-e2b
```

To check the native providers directly, build matching InfiniOps Python
bindings with `-DGENERATE_PYTHON_BINDINGS=ON`, then run from `$OPS_SRC`.

```bash
python -m pytest -q -rs --devices mars -- tests/test_{argmax,cast,clip,layer_norm,routed_experts,softplus,tril,triu}.py tests/test_mul.py::test_mul_scalar
```

## C550 routed experts for 26B-A4B

Use the InfiniOps revision pinned by the InfiniCore submodule.
From a clean InfiniLM checkout, synchronize existing submodule URLs before
updating. This also picks up the nested remote when upgrading an older checkout.

```bash
git submodule sync -- third_party/InfiniCore
git submodule update --init third_party/InfiniCore
git submodule sync --recursive
git submodule update --init --recursive
OPS_SRC="$PWD/third_party/InfiniCore/submodules/InfiniOps"
OPS_PROFILE="$PWD/docs/ops_metax_gemma4.json"
git -C "$OPS_SRC" rev-parse HEAD
```

With that revision checked out, configure InfiniOps with
`-DWITH_METAX=ON -DINFINI_OPS_OPS="$OPS_PROFILE"`. Use the same clean
install prefix for building and running InfiniLM. Check the generated
`operator_call_instantiations.h` for both `Clip` overloads (optional
double and optional Tensor). The profile enables native `Cast`, `Softplus`,
`Clip` and `RoutedExperts` at slot 0. For operator tests, install the
matching InfiniOps Python bindings and run from the InfiniOps checkout:

```bash
python -m pytest -q tests/test_cast.py tests/test_clip.py tests/test_softplus.py tests/test_routed_experts.py
```

Check the executed MetaX cases and skips. In InfiniLM, run the model tests
and inspect the post-load and forward transfers. Audio projections require
device clipping and the audio scale requires device FP32 Softplus. MoE
requires BF16 MetaX device dispatch. Missing providers must fail explicitly.
Verify that the MoE trace contains `RoutedExperts` in prefill and decode.

```bash
python scripts/gemma4_eval/run.py suite --eval-root /data/eval_gemma4 \
    --model /data/models/gemma-4-26B-A4B-it --device metax --tp 1 \
    --trace-tokens 8 --compare-tokens 8 --output results/26b-routed
```

For a dispatch A/B test, compare InfiniLM `d1e4b00` (InfiniOps `378c32b`)
with this revision. Rebuild each pinned stack in a separate prefix. Run
`tests/test_routed_experts.py` from the updated operator checkout with MetaX
bindings, including 16, 17 and 2048 tokens. The chat suite at batch one
exercises long prefill and single-token decode only. Compare TTFT, end-to-end
throughput, decode throughput and token parity at equal actual lengths.

## Experimental 26B expert parallelism

Use a matching InfiniOps build where `RoutedExperts` accepts `expert_map`.
A clean installation must include the updated nested dependency before this
example can run. Check the generated header and the installed library in the
same prefix. Rebuild all three components together after advancing the pins.
Earlier single-rank SDKs remain supported for `--tp 1`.

```bash
python scripts/gemma4_eval/run.py suite --device metax --tp 2 --expert-parallel \
    --eval-root /data/eval_gemma4 --model /data/models/gemma-4-26B-A4B-it \
    --hf-device-map balanced --require-token-match --require-clean-trace \
    --require-benchmark-lengths --output results/26b-ep2
```

For the baseline use `--tp 1`, omit `--expert-parallel` and choose a fresh
output directory. Keep the HF setup, prompts, preprocessing and lengths
identical for both runs. The flag reaches only native subprocesses.
Use `--device mars` on HPCC. Do not use `--graph` or pipeline parallelism.
This path requires BF16 MoE and a `local_allreduce` group matching the
tensor-parallel group. All ranks must own equal expert counts of at least K.
The 128-expert model uses 64 complete experts per rank on two devices.

Collectives operate on [N,H] local partials. An SDK can advertise
`kFp32ExpertPartials` for whole-expert shards with an expert map and
`kFp32WidthPartials` for tensor-parallel width shards without a map.
In either supported layout, reduce in FP32 and round once to BF16 before
normalization. This doubles the expert payload relative to BF16. Older
providers without the corresponding capability retain their BF16 path.
Check token agreement and measure decode on the actual devices. The order
of floating-point additions can still differ from a single device. Inspect the
per-rank trace and verify that all `RoutedExperts` calls execute on their
intended devices.

### Optional native execution settings

Set these before loading the model. Each setting defaults to off. The JSON
report records explicit values, including `0`. Run a separate process for
each comparison and keep the model, media, prompt IDs, output length, device
affinity and TP/EP layout fixed.

| Variable set to 1 | Effect and limits |
| --- | --- |
| `INFINILM_GEMMA4_VISION_BATCH` | Process two adjacent compatible BF16 images as an independent batch on Mars, MetaX or NVIDIA. Other spans keep their own attention and positions. |
| `INFINILM_GEMMA4_VISION_QKV` | Pack the vision Q/K/V projections at load time when clipped linears are disabled. |
| `INFINILM_GEMMA4_DEVICE_DECODE` | Enable the single-token Mars/MetaX fusion paths for Q/K/V normalization with RoPE and cache write, and for router/expert normalization. Eligible parallel steps also pair the two local feed-forward results for one AllReduce. |
| `INFINILM_GEMMA4_FP32_REDUCTIONS` | Use tiled FP32 attention softmax and FP32 vision pooling on eligible paths. Measure the extra casts and memory separately. |

When decoding one BF16 row outside graph capture on Mars or MetaX with a
parallel communication group, the shared MLP defers its AllReduce. Its local
BF16 result and the expert partial occupy separate rows of one [2,H] buffer.
For FP32 expert partials, widening the shared row is exact. The collective
sums the two rows independently across ranks. The results are converted back
to BF16 before their respective normalizations. Two collective launches
become one per eligible layer. The wider shared row can increase total bytes,
so check both the trace and untraced latency. Multi-row prefill and graph
capture keep separate reductions.

With vision batching, the attention masks and positions remain independent.
Mars keeps the original per-image FFN projection shapes to preserve the BF16
GEMM reduction order. Check both the encoder output and generation with
`test/models/gemma4/test_vision_batch.py`. Run
`test/models/gemma4/test_parallel_decode.py` on two devices to compare
generated IDs and the per-rank AllReduce counts and sizes with fusion off
and on. These short regressions do not replace the full capture comparison.

In single-row eager attention the reusable score buffer grows geometrically.
For H local query heads, C active keys and B bytes per score, its retained
capacity stays below 2 × H × C × B bytes per layer, with C the maximum seen
by that layer. Prefill and graph recording allocate separately. Check the
maximum per-rank process usage over the target cache lengths before raising
the limit. Snapshot memory after a short workload is not a peak measurement.

Use the corresponding `docs/ops_{mars,metax}_gemma4.json` profile when
building InfiniOps. Record the actual device and communication library.
For greedy validation, keep early stopping in both runners and report
the first unequal token including EOS. A performance run forces the configured
output length and cannot establish sequence equivalence.

## Performance and trace

```bash
BENCH=scripts/gemma4_eval/run.py
EVAL=/data/eval_gemma4
MODEL=/data/models/gemma-4-E2B-it

python "$BENCH" performance --eval-root "$EVAL" --model "$MODEL" --output results/e2b/perf
python "$BENCH" trace --eval-root "$EVAL" --model "$MODEL" --output results/e2b/trace
```

The defaults are MetaX, TP=1, static KV cache and greedy decoding. Use
`--tp 2` for a double-GPU run and `--device cuda` for NVIDIA. Each model runs
the modalities in its configuration. Repeat `--modality` to choose a subset.
Set `--cache-len`, `--pre-transpose` and `--weight-load-mode` to match the
experiment. The script reads the official warmup, repeat, prompt length and
output token settings. Text uses the official
repeated fox sentence. The report also saves the actual token count after
the chat template. Use `--require-benchmark-lengths` with `suite` or
`performance` to fail after saving reports if any measured text input differs
from 2048 tokens or an output length differs from 128. The
`competition_length_match` column checks lengths only. Keep the official
processor and input unchanged. Use end-to-end generated tokens/s for scoring
and decode tokens/s for diagnosis. The official HTTP evaluator remains the source for scores
that include server and network overhead.

`performance.csv` contains medians by modality. `performance.json` includes
every measured run, token timestamps, model load time, the experiment and
environment, and device snapshots before loading, after loading and after runs.
Each memory snapshot reports usage at one sampled instant.

| Metric | Measurement |
| --- | --- |
| Model load | Host wall time through `LLM` initialization, including weights, cache and processor |
| TTFT | Local chat entry until the first token is published, including input preparation |
| Prefill | First prefill execution through the model runner, including input assembly and first-token sampling |
| TPOT | Time from first to last token divided by the number of intervals |
| TPOT p50 and p90 | Percentiles over inter-token intervals in a measured run |
| Prefill throughput | Actual prompt tokens divided by prefill time |
| Decode throughput | Tokens after the first divided by first-to-last token time |
| End-to-end time and throughput | Local chat wall time and completion tokens divided by that time |

`trace` runs in a separate process and uses eager execution by default.
When `--graph` is requested, check `execution` in `trace_workload.json` for
the actual modes. The trace writes the raw
InfiniOps call stream alongside native per-device scopes for weight loading,
post-load work, prefill, decode and sampling. The trace also records CCL
collectives and runtime host transfers. `trace_summary.json` reports observed
operator calls by implementation, per-workload phase coverage and
device-to-host transfers during critical phases. Native events carry host
timestamps. Use a device profiler for kernel durations. `--require-clean-trace`
makes critical-phase readback fail the command. Inspect the raw log when
reasoning about metadata reads or uninstrumented host code.
Operator trace and transfer evidence cover instrumented paths in the selected
workload. Additional model-specific code that bypasses these boundaries needs
source inspection or platform profiling to establish complete device residency.

## Transformers comparison

```bash
python "$BENCH" capture --eval-root "$EVAL" --model "$MODEL" --output results/e2b/native
python "$BENCH" reference --eval-root "$EVAL" --model "$MODEL" \
    --hf-device cuda --output results/e2b/hf
python "$BENCH" compare --capture-dir results/e2b/native --reference-dir results/e2b/hf \
    --output results/e2b/parity --require-token-match
```

Run the two engines separately so the checkpoint can reuse GPU memory. The
reference uses Transformers eager BF16 and FFmpeg for audio. Use
`--hf-device-map balanced` with Accelerate when the reference needs two devices.

On torch-mars builds without `grouped_mm` and without support for concatenating
a one-dimensional empty tensor with rank-4 KV, pass `--hf-mars-compat` to
`reference` or `suite`. This selects Transformers eager experts for MoE and
gives each empty cache tensor its per-layer batch, head and width dimensions
with a sequence length of zero. The change is scoped to the reference process
during generation. It preserves cached generation, logits and independent
greedy selection. The report records the selected expert implementation,
cache setting and compatibility flag. Keep reference processes isolated
because the scoped override affects the Transformers class in that process.
`--compare-tokens` applies the same output limit to both captures. The default
uses the official correctness limits, 256 for text and 128 for media. Each
capture stores full FP32 logits rows and can use several GB of disk.

`comparison.json` reports input ID matches, raw token IDs by output position,
the matched sequence prefix, and logits RMSE, MAE, maximum absolute error and
HF-token logit delta for positions with identical token history. The first
divergent prediction is included in the logits comparison. Later predictions
reflect different contexts, so those rows show token IDs and the context flag.
Model metadata is hashed and checkpoint shards are identified by file name and
size. Use the same checkpoint copy for strict numerical experiments.
Strict token matching requires identical prompt IDs and generated sequences.
The official text substring result is also recorded separately.
