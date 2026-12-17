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


def test_gemma4_tp2_decode_collectives(benchmark):
    from check_tp2_decode import check

    def step(rank, small, paired):
        calls = [("begin", 0)] + [("allreduce", 5632)] * small
        calls += [("allreduce", 11264)] * paired + [("end", 0)]
        return [
            "[INFINILM_BENCH_TRACE] "
            + json.dumps(dict(event=event, phase="decode", device=rank, bytes=size))
            for event, size in calls
        ]

    first = step("metax:0", 30, 30)
    second = step("metax:1", 30, 30)
    assert check(first + second) == {"metax:0": 1, "metax:1": 1}
    for invalid in [[], first, first + second[:-1], first + step("metax:1", 90, 0)]:
        with pytest.raises(ValueError):
            check(invalid)


@pytest.mark.parametrize("device, utility", [("mars", "ht-smi"), ("metax", "mx-smi")])
def test_accelerator_snapshot_uses_selected_device(
    benchmark, monkeypatch, tmp_path, device, utility
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "trace",
            "--device",
            device,
            "--model",
            str(tmp_path),
            "--eval-root",
            str(tmp_path),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    monkeypatch.setattr(benchmark, "command_output", lambda command: command)
    assert benchmark.device_snapshot(benchmark.parse_args().device) == [utility]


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


@pytest.mark.parametrize("device,tp", [("metax", "1"), ("mars", "2"), ("cpu", "2")])
def test_ep_rejects_unsupported_device_or_tp(
    benchmark, tmp_path, monkeypatch, capsys, device, tp
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "trace",
            "--output",
            str(tmp_path),
            "--model",
            ".",
            "--eval-root",
            ".",
            "--expert-parallel",
            "--device",
            device,
            "--tp",
            tp,
        ],
    )
    with pytest.raises(SystemExit):
        benchmark.parse_args()
    assert "--expert-parallel requires" in capsys.readouterr().err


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
            "--tp",
            "2",
            "--expert-parallel",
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
    assert calls["capture"][calls["capture"].index("--tp") + 1] == "2"
    for stage, command in calls.items():
        assert ("--expert-parallel" in command) == (
            stage in {"capture", "trace", "performance"}
        )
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
