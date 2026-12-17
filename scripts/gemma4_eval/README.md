# Gemma 4 benchmark and correctness checks

Use the released `gemma4_eval_package` as input. The runner reads the original
benchmark JSON, text prompts and media manifest, and verifies the media files
against the published checksums. Run from a checkout with a built and installed
InfiniLM that includes the benchmark trace scopes, registers Gemma 4, and loads
the target device providers. Use the same checkpoint files for both engines.

## Full suite

```bash
python scripts/gemma4_eval/run.py suite --eval-root /data/eval_gemma4 \
    --model /data/models/gemma-4-E2B-it --output results/e2b
```

The suite launches each mode in its own process and writes its exit code to
`suite.json`. For 31B, use `--tp 2 --hf-device-map balanced`. Set the experiment
options once when launching the suite.

## BF16 routed experts and gated activation for 26B-A4B

### Team build on MetaX C550

The team build pins InfiniLM `7bec0f6`, InfiniCore `05acd4d` and InfiniOps
`fee8bdd` on `stable-infra`. It uses selected files from InfiniOps
`dev-dwp` (`5b0886b`, routed experts, Cast, Clip and Softplus) and `dev-gjl` (`adfd7b8`,
gated activation). The local overlays register the MetaX implementation,
keep layer scales on device and preserve BF16 rounding. Stage the sources
outside the checkout so the submodule stays on the pinned commit.

```bash
ROOT=$(pwd)
OPS_SRC="$ROOT/third_party/InfiniCore/submodules/InfiniOps"
git -C "$OPS_SRC" fetch origin dev-dwp dev-gjl
python scripts/gemma4_eval/prepare_metax_ops.py --output build/team --fast-router --expert-parallel
TEAM_SRC=$(mktemp -d)
git -C "$OPS_SRC" -c core.autocrlf=false archive HEAD | tar -xf - -C "$TEAM_SRC"
git -C "$TEAM_SRC" apply "$ROOT/build/team/team-metax.patch"
OPS_PROFILE="$ROOT/build/team/team-metax.json"
export CPATH="${MACA_PATH:-/opt/maca}/tools/cu-bridge/include${CPATH:+:$CPATH}"
```

Use `$TEAM_SRC` as the InfiniOps CMake source and pass
`-DWITH_METAX=ON -DINFINI_OPS_OPS="$OPS_PROFILE"`. Link the engine against
the new headers and libraries, InfiniRT and InfiniCCL with MCCL enabled.
For the router control build omit `--fast-router`. The optional specialization
handles BF16 logits with 128 experts, eight normalized FP32 weights, INT32
indices and no bias, padding or softcap. Other cases use the original kernel.
The standalone `test/bench/gemma4_top8.maca` compares weights, indices and
slot IDs bit-for-bit to the generic provider on the same device.

Run the submodule's checks from the staged source in addition to InfiniLM
tests. Use clang-format 21 and Ruff 0.15.22. The Python binding build needs
InfiniRT, pybind11, libclang and the dependencies in InfiniOps CONTRIBUTING.md.
Use a fresh build tree, set `INFINI_RT_ROOT` to the installed runtime, and
use the same operation profile as the engine.

```bash
cd "$TEAM_SRC"
mapfile -t changed < <(awk '/^diff --git / {print substr($4,3)}' "$ROOT/build/team/team-metax.patch")
printf '%s\n' "${changed[@]}" | grep '^src/' | xargs clang-format --dry-run --Werror
printf '%s\n' "${changed[@]}" | grep '^tests/' | xargs ruff check
printf '%s\n' "${changed[@]}" | grep '^tests/' | xargs ruff format --check
cmake -S . -B build-metax -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DINFINI_RT_ROOT="$INFINI_RT_ROOT" -DINFINI_OPS_OPS="$OPS_PROFILE" \
    -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    -DAUTO_DETECT_DEVICES=OFF -DAUTO_DETECT_BACKENDS=OFF \
    -DWITH_METAX=ON -DWITH_TORCH=OFF -DWITH_CPU=OFF -DWITH_LINKED=OFF \
    -DGENERATE_PYTHON_BINDINGS=ON
cmake --build build-metax --target ops -j8
cmake --install build-metax --prefix "$PWD/build-metax/install/infini"
export LD_LIBRARY_PATH="$PWD/build-metax/install/infini:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$PWD/build-metax/install:${PYTHONPATH:-}"
python -m pytest --devices metax tests/test_{cast,clip,softplus,gelu_tanh_and_mul,residual_add_scale,routed_experts,topk_softmax}.py
bash scripts/dev/test.sh metax --no-build --smoke
cd "$ROOT"
```

Run GPU tests serially with model benchmarks. Check the TP2 communication
pattern with `python scripts/gemma4_eval/check_tp2_decode.py path/to/trace.log`
on a Gemma 4 26B-A4B TP2 single-request trace. This check is specific to the
30-layer MetaX configuration with the paired decode reductions enabled.

Check measured input counts after applying the chat template.
`performance --require-benchmark-lengths` fails on any measured length mismatch.
Use `--require-token-match` for reference comparisons and
`trace --require-clean-trace` separately from timing runs.

### C550 expert parallelism on 26B-A4B

The device calculation changes integrate InfiniLM dev-dwp `44f79f8` on top
of dev-sangelege `86793bb`. Use the staged build above and rebuild InfiniLM
against the matching installed headers and library. The preparation flag
`--expert-parallel` adds the expert map argument to the MetaX RoutedExperts
interface. Pass `None` for an unsharded bank in its Python binding. Omit
that build flag to retain DWP's original interface. Keep separate prefixes
for these two builds.

Runtime EP is opt-in. With `--tp 2 --expert-parallel`, both ranks select
eight global IDs, each rank holds 64 complete experts, and MCCL sums the
local outputs. Attention and the shared MLP still use TP. The backend is
`local_allreduce` and the EP group is the TP group. The static GEMM batch
may include padding for remote experts. Output rounding and throughput
can differ from TP. See the [operator contracts](../../docs/gemma4_operator_alignment.md).

```bash
EVAL=/data/eval_gemma4
MODEL=/data/models/gemma-4-26B-A4B-it
BENCH=scripts/gemma4_eval/run.py
export GEMMA4_MEDIA_MANIFEST="$EVAL/assets/media_manifest.json"
export GEMMA4_TEST_DEVICE=metax GEMMA4_TEST_EP=1 GEMMA4_26B_MODEL_DIR="$MODEL"
python -m pytest -q test/models/gemma4/test_moe.py
unset INFINILM_BENCH_TRACE INFINI_OPS_TRACE_CALLS
python "$BENCH" performance --device metax --tp 2 --expert-parallel \
    --eval-root "$EVAL" --model "$MODEL" --output results/26b-ep2-perf
python "$BENCH" trace --device metax --tp 2 --expert-parallel \
    --eval-root "$EVAL" --model "$MODEL" --trace-tokens 3 \
    --require-clean-trace --output results/26b-ep2-trace
python scripts/gemma4_eval/check_tp2_decode.py results/26b-ep2-trace/trace.log
```

Repeat with `--tp 1` and `--tp 2` without the runtime EP flag for controls.
Use separate output directories for all runs. Run the communication check
on dual-card traces only.

### Standalone control build

The following two patches are a separate control configuration for
InfiniOps `fee8bdd`. Start from an unpatched copy. Each tensor-parallel rank
keeps every expert and computes its slice of the intermediate dimension.
The engine reduces the expert outputs before RMS normalization. For the
shared MLP and unclipped vision MLP, the optional gated activation consumes
packed gate and up projections and preserves the BF16 intermediate rounding.
Apply the patches in a separate InfiniOps source checkout and install
under a separate prefix.

```bash
ROOT=$(pwd)  # InfiniLM checkout
git -C "$OPS_SRC" apply "$ROOT/patches/infiniops/routed-experts-metax.patch"
git -C "$OPS_SRC" apply "$ROOT/patches/infiniops/gelu-tanh-and-mul.patch"
python - "$ROOT/docs/ops_metax_gemma4.json" "$OPS_PROFILE" <<'PYTHON'
import json
import sys
from pathlib import Path

profile = json.loads(Path(sys.argv[1]).read_text())
profile["routed_experts"] = {"implementations": [0]}
profile["gelu_tanh_and_mul"] = {"implementations": [0]}
Path(sys.argv[2]).write_text(json.dumps(profile, indent=2) + "\n")
PYTHON
```

Pass `-DINFINI_OPS_OPS="$OPS_PROFILE"` to the InfiniOps build and build
InfiniLM with its installed headers and library. At runtime, use the same
InfiniOps library. Check the trace for `RoutedExperts` and `GeluTanhAndMul`
on MetaX. This older control needs a working device Cast implementation
for MoE and device Clip or Softplus for towers that use them. Missing
required providers stop initialization. Use the team build for validation. Check that the selected runtime supplies the device enums
and graph capture headers required by the operator and engine sources.

For an independent Mars build, `--device mars` records `ht-smi`. This
requires Mars providers for the operators used by the model, including
`RoutedExperts` and `Cast` for MoE. TP > 1 also needs a working communication backend.
Keep those measurements separate from C550 runs.

```bash
python scripts/gemma4_eval/run.py suite --eval-root /data/eval_gemma4 \
    --model /data/models/gemma-4-26B-A4B-it --device metax --tp 1 \
    --trace-tokens 8 --compare-tokens 8 --output results/26b-routed
```

To validate 26B-A4B tensor parallelism, repeat the suite with `--tp 2` and
`--output results/26b-routed-tp2` on two devices with a working collective
backend. Keep expert parallelism disabled. The two ranks split the expert
intermediate width of 704 into 352 channels each. Check the generated tokens
against the same reference and inspect both traces before comparing timings.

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
the chat template. The official HTTP evaluator remains the source for scores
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

`trace` runs in a separate process with eager execution. It writes the raw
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
The official text substring result is also recorded separately.
