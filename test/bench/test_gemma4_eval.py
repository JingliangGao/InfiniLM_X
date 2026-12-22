"""Check timing math, parity comparisons and device evidence without a GPU."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def benchmark(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts" / "gemma4_eval"
    monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location("gemma4_eval_cli", path / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "generated,common,compared", [([1, 2], 2, 2), ([0, 2], 0, 1), ([1, 0], 1, 2)]
)
def test_graph_reference_prefix(benchmark, generated, common, compared):
    import graph_stability as stability

    assert stability.comparison_lengths([1, 2], generated) == (common, compared)
    with pytest.raises(ValueError, match="length"):
        stability.comparison_lengths([1, 2], generated[:1])


def test_graph_rejects_invalid_capture_in_optimized_python(benchmark):
    import subprocess

    # Load the script with assertions disabled and run the real validator.
    cmd = "import graph_stability as g; g.validate_capture('image', [1], g.np.array([[float('nan')]]), 1)"
    proc = subprocess.run(
        [sys.executable, "-O", "-c", cmd],
        cwd=Path(benchmark.__file__).parent,
        text=True,
        capture_output=True,
    )
    assert proc.returncode != 0
    assert "non-finite logits" in proc.stderr


def test_native_timing_uses_actual_input_and_token_arrivals(benchmark, monkeypatch):
    from runners import NativeRunner
    from workloads import Case

    calls = iter((1.0, 1.01, 1.11, 1.12, 1.14, 1.18, 1.20))
    monkeypatch.setattr("runners.time.perf_counter", lambda: next(calls))
    sampling = ModuleType("infinilm.llm.sampling_params")
    sampling.SamplingParams = SimpleNamespace
    monkeypatch.setitem(sys.modules, sampling.__name__, sampling)
    request = SimpleNamespace(prompt_token_ids=[2, 3, 4, 5], generated_token_ids=[])
    runner = NativeRunner.__new__(NativeRunner)
    model_runner = SimpleNamespace(execute_model=lambda data: data, model_engine=None)
    engine = SimpleNamespace(
        add_request=lambda request: None, model_runner=model_runner
    )

    def step():
        engine.model_runner.execute_model(
            SimpleNamespace(is_prefill=not request.generated_token_ids)
        )
        request.generated_token_ids.append(17)
        return True

    def chat(messages, sampling_params, use_tqdm):
        assert messages == [{"role": "user", "content": "Test"}]
        assert sampling_params.ignore_eos
        engine.add_request(request)
        for _ in range(sampling_params.max_tokens):
            engine.step()
        return [
            SimpleNamespace(
                outputs=[SimpleNamespace(token_ids=[17, 17, 17], text="abc")]
            )
        ]

    engine.step = step
    runner.llm = SimpleNamespace(engine=engine, chat=chat)
    result = runner.run(Case("text-fixed", "text", "Test"), 3, True, measure=True)

    elapsed = result["metrics"]
    assert elapsed["input_tokens"] == 4
    assert elapsed["ttft_ms"] == pytest.approx(120)
    assert elapsed["prefill_tokens_per_s"] == pytest.approx(40)
    assert elapsed["tpot_ms_per_token"] == pytest.approx(30)
    assert elapsed["tpot_p50_ms"] == pytest.approx(30)
    assert elapsed["tpot_p90_ms"] == pytest.approx(38)
    assert elapsed["decode_tokens_per_s"] == pytest.approx(2 / 0.06)
    assert elapsed["e2e_tokens_per_s"] == pytest.approx(15)


def test_compare_stops_logits_after_greedy_divergence(benchmark, tmp_path):
    from reports import save_case, write_json
    from workloads import Case

    def save(mode, tokens, logits):
        directory = tmp_path / mode
        directory.mkdir()
        record = save_case(
            directory,
            Case("text-001", "text", "Test"),
            {
                "input_ids": [9, 8],
                "token_ids": tokens,
                "text": "response",
                "logits": logits,
            },
        )
        write_json(
            directory / "capture.json",
            {
                "mode": mode,
                "environment": {},
                "model_identity": {},
                "assets_sha256": {},
                "cases": [{**record, "max_tokens": 3}],
            },
        )
        return directory

    ref = save("reference", [1, 1, 1], [[1, 2], [0, 2], [0, 2]])
    native = save("capture", [1, 0, 1], [[1, 2], [2, 0], [0, 2]])
    result = benchmark.compare_cases(native, ref)["cases"][0]
    assert result["matching_prefix_tokens"] == 1
    assert result["first_output_mismatch"] == 1
    assert result["positions_compared"] == 2
    assert result["positions"][1]["logits"]["rmse"] == 2
    assert result["positions"][2]["match"]
    assert "logits" not in result["positions"][2]
    assert np.load(native / "text-001.npy").shape == (3, 2)


def test_trace_flags_post_load_readback_and_missing_data(benchmark, tmp_path):
    trace = tmp_path / "trace.log"
    trace.write_text(
        '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Gemm","device_type":"metax","implementation":0}\n'
        '[INFINILM_BENCH_TRACE] {"event":"d2h","device":"metax:0","phase":"post_load","bytes":32}\n',
        encoding="utf-8",
    )
    report = benchmark.audit_trace(trace, "metax", 1)
    assert report["status"] == "incomplete"
    assert report["provider_calls"] == {"metax": 1}
    assert report["critical_phase_d2h"] == [
        {"phase": "post_load", "device": "metax:0", "bytes": 32}
    ]
    with trace.open("a", encoding="utf-8") as output:
        for phase in ("load_weights", "post_load", "prefill", "decode", "sampling"):
            for event in ("begin", "end"):
                row = json.dumps({"event": event, "device": "metax:0", "phase": phase})
                output.write(f"[INFINILM_BENCH_TRACE] {row}\n")
    assert (
        benchmark.audit_trace(trace, "metax", 1)["status"]
        == "host_readback_review_required"
    )
    assert benchmark.audit_trace(trace, "cuda", 1)["status"] == "unexpected_device"
    with trace.open("a", encoding="utf-8") as output:
        output.write('[INFINILM_BENCH_CASE] {"id":"test-text"}\n')
        output.write(
            '[INFINI_OPS_TRACE_CALLS] {"operator_name":"Embedding","device_type":"metax","implementation":0}\n'
        )
    result = benchmark.audit_trace(trace, "metax", 1)
    assert result["status"] == "incomplete"
    assert result["workloads"]["test-text"]["operator_calls"] == {"Embedding": 1}
    assert result["missing_workload_phases"]["test-text"] == [
        "prefill",
        "decode",
        "sampling",
    ]


def test_suite_applies_shared_config_and_reports_trace_failure(
    benchmark, tmp_path, monkeypatch
):
    result_dir = tmp_path / "shared results"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "suite",
            "--output",
            str(result_dir),
            "--eval-root",
            str(tmp_path),
            "--model",
            str(tmp_path / "same model"),
            "--device",
            "mars",
            "--tp",
            "2",
            "--modality",
            "text",
            "--hf-device-map",
            "balanced",
            "--require-clean-trace",
            "--require-benchmark-lengths",
            "--require-token-match",
        ],
    )
    calls = {}

    def run(command, check):
        assert not check
        mode = command[2]
        calls[mode] = command[3:]
        return SimpleNamespace(returncode=int(mode == "trace"))

    monkeypatch.setattr(benchmark.subprocess, "run", run)
    assert benchmark.main() == 1
    assert list(calls) == ["performance", "trace", "capture", "reference", "compare"]
    for mode in ("performance", "trace", "capture"):
        assert calls[mode][calls[mode].index("--device") + 1] == "mars"
    assert calls["capture"][calls["capture"].index("--tp") + 1] == "2"
    assert "--require-benchmark-lengths" in calls["performance"]
    assert "--require-benchmark-lengths" not in calls["trace"]
    assert "--require-clean-trace" in calls["trace"]
    assert "--require-token-match" in calls["compare"]
    assert str(result_dir / "capture") in calls["compare"]
    assert str(tmp_path / "same model") in calls["reference"]
    assert "--hf-device-map" in calls["reference"]
    outcomes = json.loads((result_dir / "suite.json").read_text(encoding="utf-8"))
    assert outcomes["exit_codes"]["trace"] == 1
    assert outcomes["exit_codes"]["compare"] == 0


@pytest.mark.parametrize(
    "lengths, expected", [([1871, 2048], False), ([2048, 2048], True)]
)
def test_text_length_checks_every_measured_run(benchmark, lengths, expected):
    from workloads import Case

    counts = iter(lengths)
    config = dict(
        batch_size=1,
        temperature=0,
        top_k=1,
        ignore_eos=True,
        output_tokens=128,
        warmup_runs=0,
        measured_runs=2,
    )
    workloads = SimpleNamespace(
        config={"text": config},
        performance_case=lambda *_: Case("text-fixed", "text", "test"),
    )
    runner = SimpleNamespace(
        tokenizer=None,
        run=lambda *args, **kwargs: dict(
            input_ids=[1] * next(counts),
            token_ids=[2] * 128,
            metrics={"input_tokens": 1},
        ),
    )
    report = benchmark.performance(runner, workloads, ["text"])[0]
    assert report["competition_length_match"] is expected


def test_strict_compare_rejects_prompt_mismatch(benchmark, monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "compare",
            "--capture-dir",
            str(tmp_path),
            "--reference-dir",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--require-token-match",
        ],
    )
    monkeypatch.setattr(
        benchmark,
        "compare_cases",
        lambda *_: dict(prompt_id_matches=0, sequence_matches=1, cases=[{}]),
    )
    assert benchmark.main() == 1


@pytest.mark.parametrize("device", ["metax", "mars"])
def test_expert_parallel_native_only(benchmark, monkeypatch, tmp_path, device):
    argv = [
        "run.py",
        "suite",
        "--output",
        str(tmp_path),
        "--model",
        str(tmp_path),
        "--eval-root",
        str(tmp_path),
        "--device",
        device,
        "--tp",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert not benchmark.parse_args().expert_parallel
    argv.append("--expert-parallel")
    args = benchmark.parse_args()
    for mode in ("performance", "capture", "trace", "_trace_worker"):
        command = benchmark.model_command(args, mode, tmp_path)
        assert command.count("--expert-parallel") == 1
        assert command[command.index("--tp") + 1] == "2"
    assert "--expert-parallel" not in benchmark.model_command(
        args, "reference", tmp_path
    )


@pytest.mark.parametrize("extra", [["--tp", "1"], ["--device", "cuda"], ["--graph"]])
def test_reject_unsupported_expert_parallel(benchmark, monkeypatch, tmp_path, extra):
    argv = [
        "run.py",
        "suite",
        "--output",
        str(tmp_path),
        "--model",
        str(tmp_path),
        "--eval-root",
        str(tmp_path),
        "--tp",
        "2",
        "--expert-parallel",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as error:
        benchmark.parse_args()
    assert error.value.code == 2


def test_graph_option_tracks_actual_execution(benchmark, monkeypatch, tmp_path):
    argv = [
        "run.py",
        "suite",
        "--output",
        str(tmp_path),
        "--model",
        str(tmp_path),
        "--eval-root",
        str(tmp_path),
        "--device",
        "mars",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    args = benchmark.parse_args()
    assert not args.graph
    argv.append("--graph")
    args = benchmark.parse_args()
    for mode in ("performance", "capture", "trace", "_trace_worker"):
        assert "--graph" in benchmark.model_command(args, mode, tmp_path)
    assert "--graph" not in benchmark.model_command(args, "reference", tmp_path)

    runner = benchmark.NativeRunner.__new__(benchmark.NativeRunner)
    runner.execution = {}
    for mode in ("eager", "mixed_graph", "mixed_graph", "host_replay"):
        runner._record_step({"mode": mode})
    assert {key: value["steps"] for key, value in runner.execution.items()} == {
        "eager": 1,
        "mixed_graph": 2,
        "host_replay": 1,
    }


@pytest.mark.parametrize("down", ["b16gemvt_kernel", "b16gemvt_wave_kernel"])
def test_mars_down_projection_profile(benchmark, down):
    from mars_decode_profile import classify

    names = ["gemvt"]  # PLE input
    for layer in range(42):
        dim = 512 if layer % 6 == 5 else 256
        names.extend(
            [
                "gemvt",
                f"flash_fwd_traits<{dim},",
                f"flash_fwd_combine_traits<{dim},",
                "gemvt",
            ]
        )
        names.extend(["gemvt", "Gelutanh", "MulKernel", down])
        names.extend(["gemvt", "Gelutanh", "MulKernel", "gemvt"])
    names.append("gemvt")
    labels = list(classify([{"name": n} for n in names], 42, True))
    assert labels.count("MLP down") == labels.count("PLE down") == 42
    assert labels.count("QKV/O") == 84
    assert labels[-1] == "LM head"


def test_gemma4_backend_operator_profiles():
    docs = Path(__file__).resolve().parents[2] / "docs"
    mars = json.loads((docs / "ops_mars_gemma4.json").read_text(encoding="utf8"))
    metax = json.loads((docs / "ops_metax_gemma4.json").read_text(encoding="utf8"))
    # The extension also compiles Clover even when only Gemma is loaded.
    for name in (
        "clover_block_conv1d",
        "clover_coreset",
        "clover_live_mask",
        "clover_local_memory",
        "clover_mask_routes",
        "clover_merge_moe",
    ):
        assert mars[name] == metax[name] == {"public_api_only": True}
    assert mars.pop("flash_attn_with_kvcache") == {"implementations": [1]}
    assert metax.pop("flash_attn_with_kvcache") == {"implementations": [1]}
    assert mars == metax


def test_softcap_experiment_metadata(benchmark, monkeypatch):
    """Keep separate records for default and experimental builds."""
    flag = "INFINILM_GEMMA4_BF16_SOFTCAP"
    monkeypatch.setattr(benchmark, "command_output", lambda *args: None)
    monkeypatch.delenv(flag, raising=False)
    assert flag not in benchmark.environment("metax")["env"]
    monkeypatch.setenv(flag, "1")
    assert benchmark.environment("metax")["env"][flag] == "1"


@pytest.mark.parametrize("device", ["mars", "metax"])
def test_graph_stability_detects_replay_drift(benchmark, monkeypatch, tmp_path, device):
    import graph_stability as stability
    from workloads import Case

    (tmp_path / "config.json").write_text('{"sliding_window": 32}', encoding="utf8")
    args = SimpleNamespace(
        model=tmp_path,
        output=tmp_path,
        eval_root=tmp_path,
        cache_len=64,
        mode="eager",
        rounds=2,
        device=device,
    )
    monkeypatch.setattr(
        stability, "free_memory", lambda backend: 123 if backend == device else 0
    )
    monkeypatch.setattr(
        stability,
        "Workloads",
        lambda _: SimpleNamespace(cases={"image": [Case("image", "image", "x")]}),
    )
    monkeypatch.setattr(stability, "loaded_libraries", lambda: [])

    class Runner:
        def __init__(self, drift=False):
            self.drift = drift
            self.execution = {}

        def run(self, case, count, *unused, **kwargs):
            ids = [1] * (len(case.prompt.split()) + 3)
            tokens = [2] * count
            logits = np.ones((count, 4), dtype=np.float32)
            if args.mode != "eager":
                for mode, steps in [("eager", 1), (args.mode, count - 1)]:
                    entry = self.execution.setdefault(
                        mode,
                        {
                            "steps": 0,
                            "example": {"device_graph_segments": 1, "host_segments": 0},
                        },
                    )
                    entry["steps"] += steps
                if args.mode in ("device_graph", "host_replay"):
                    logits[1, 0] += 0.5
                if self.drift and self.execution["eager"]["steps"] > 1:
                    logits[-1, 0] += 1
            return {"input_ids": ids, "token_ids": tokens, "logits": logits}

    for mode in ("eager", "mixed_graph", "device_graph", "host_replay"):
        args.mode = mode
        stability.check(args, Runner())
    report = json.loads((tmp_path / "host_replay.json").read_text(encoding="utf8"))
    assert report["device"] == device and report["free_bytes"] == [123, 123]
    assert report["cases"]["window"]["matches_capture"]
    assert report["cases"]["window"]["max_abs"] == 0.5
    with pytest.raises(RuntimeError, match="changed on repeat"):
        stability.check(args, Runner(drift=True))

    args.mode = "device_graph"
    for device_segments, host_segments in [(2, 0), (1, 1)]:
        runner = Runner()
        runner.execution["device_graph"] = {
            "steps": 0,
            "example": {
                "device_graph_segments": device_segments,
                "host_segments": host_segments,
            },
        }
        with pytest.raises(RuntimeError, match="one device graph segment and no host"):
            stability.check(args, runner)

    runner = Runner()
    runner.execution["eager"] = {"steps": 1}
    with pytest.raises(RuntimeError, match="execution counts"):
        stability.check(args, runner)


def test_hf_mars_compat_reference_only(benchmark, monkeypatch, tmp_path):
    argv = [
        "run.py",
        "suite",
        "--output",
        str(tmp_path),
        "--model",
        str(tmp_path),
        "--eval-root",
        str(tmp_path),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert not benchmark.parse_args().hf_mars_compat
    argv.append("--hf-mars-compat")
    args = benchmark.parse_args()
    assert "--hf-mars-compat" in benchmark.model_command(args, "reference", tmp_path)
    for mode in ("performance", "capture", "trace", "_trace_worker"):
        assert "--hf-mars-compat" not in benchmark.model_command(args, mode, tmp_path)
    argv[1] = "capture"
    with pytest.raises(SystemExit):
        benchmark.parse_args()


def test_rank_empty_kv_preserves_values_and_layout(benchmark):
    from runners import _rank_empty_kv

    torch = pytest.importorskip("torch")
    keys = torch.randn(2, 4, 3, 8, dtype=torch.bfloat16)
    values = torch.randn(2, 4, 3, 16, dtype=torch.bfloat16)
    cache = SimpleNamespace(keys=keys.new_empty(0), values=values.new_empty(0))
    _rank_empty_kv(cache, keys, values)
    for empty, data in ((cache.keys, keys), (cache.values, values)):
        assert empty.shape == (*data.shape[:2], 0, data.shape[-1])
        assert empty.dtype == data.dtype and empty.device == data.device
        assert torch.equal(torch.cat([empty, data], dim=-2), data)
    cache.keys, cache.values = keys, values
    _rank_empty_kv(cache, keys, values)
    assert cache.keys is keys and cache.values is values


def test_mars_cache_scoped_initialization(benchmark):
    from runners import _mars_dynamic_cache

    torch = pytest.importorskip("torch")
    cache = pytest.importorskip("transformers.cache_utils")
    original = cache.DynamicLayer.lazy_initialization
    k = torch.randn(1, 2, 5, 8)
    v = torch.randn_like(k)
    with _mars_dynamic_cache():
        for layer in (cache.DynamicLayer(), cache.DynamicSlidingWindowLayer(4)):
            layer.lazy_initialization(k, v)
            assert layer.keys.shape == layer.values.shape == (1, 2, 0, 8)
            actual = layer.update(k, v)
            assert torch.equal(actual[0], k)
            assert torch.equal(actual[1], v)
            k2, v2 = layer.update(k[:, :, :1], v[:, :, :1])
            span = 3 if layer.is_sliding else 5
            assert torch.equal(k2, torch.cat([k[:, :, -span:], k[:, :, :1]], dim=-2))
            assert torch.equal(v2, torch.cat([v[:, :, -span:], v[:, :, :1]], dim=-2))
    assert cache.DynamicLayer.lazy_initialization is original
