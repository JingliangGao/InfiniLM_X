"""Run the official Gemma 4 workloads with InfiniLM timings and trace evidence."""

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from reports import audit_trace, compare_cases, save_case, write_json
from runners import NativeRunner, ReferenceRunner
from workloads import MODALITIES, Workloads, sha256, summarize


def command_output(args, directory=None):
    try:
        result = subprocess.run(
            args,
            cwd=directory,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def device_snapshot(device):
    if device == "mars":
        return command_output(["ht-smi"])
    if device == "metax":
        return command_output(["mx-smi"])
    if device == "cuda":
        return command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.used",
                "--format=csv",
            ]
        )
    return None


def environment(device):
    source = Path(__file__).resolve().parents[2]
    loaded = sys.modules.get("infinilm")
    package = str(loaded.__file__) if loaded is not None else None
    repo = Path(package).parent if package else source
    extension = sys.modules.get("infinilm.lib._infinilm")
    binary = Path(extension.__file__) if extension is not None else None
    return {
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("InfiniLM", "transformers", "torch", "numpy")
        },
        "benchmark_commit": command_output(["git", "rev-parse", "HEAD"], source),
        "benchmark_worktree_status": command_output(
            ["git", "status", "--short"], source
        ),
        "engine_commit": command_output(["git", "rev-parse", "HEAD"], repo)
        if package
        else None,
        "engine_submodules": command_output(
            ["git", "submodule", "status", "--recursive"], repo
        )
        if package
        else None,
        "infinilm_module": package,
        "native_extension_sha256": sha256(binary) if binary else None,
        "device": device,
        "env": {
            key: os.environ[key]
            for key in (
                "CUDA_VISIBLE_DEVICES",
                "MACA_VISIBLE_DEVICES",
                "MACA_PATH",
                "NCCL_P2P_DISABLE",
                "MCCL_PCIE_BUFFER_MODE",
                "OMP_NUM_THREADS",
                "INFINI_OPS_TRACE_CALLS",
                "INFINILM_BENCH_TRACE",
                "INFINILM_GEMMA4_VISION_BATCH",
                "INFINILM_GEMMA4_VISION_QKV",
                "INFINILM_GEMMA4_DEVICE_DECODE",
                "INFINILM_GEMMA4_BF16_SOFTCAP",
                "INFINILM_GEMMA4_FP32_REDUCTIONS",
                "MARS_VISIBLE_DEVICES",
                "HPCC_VISIBLE_DEVICES",
            )
            if key in os.environ
        },
    }


def model_identity(path):
    inputs = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "processor_config.json",
        "model.safetensors.index.json",
    )
    return {
        "identity_files_sha256": {
            name: sha256(path / name) for name in inputs if (path / name).is_file()
        },
        "weight_file_sizes": {
            file.name: file.stat().st_size
            for file in sorted(path.glob("*.safetensors"))
        },
    }


def selected_modalities(args):
    if args.modality:
        return list(dict.fromkeys(args.modality))
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    return [
        "text",
        *[
            kind
            for kind, field in (("image", "vision_config"), ("audio", "audio_config"))
            if config.get(field) is not None
        ],
    ]


def performance(runner, workloads, modalities, trace_tokens=None, trace=False):
    reports = []
    for kind in modalities:
        config = workloads.config[kind]
        if (
            config["batch_size"] != 1
            or config["temperature"] != 0
            or config["top_k"] != 1
        ):
            raise ValueError(
                "This runner requires the official batch-one greedy configuration"
            )
        if not config["ignore_eos"]:
            raise ValueError(
                "The official benchmark must force the requested output token count"
            )
        case = workloads.performance_case(kind, runner.tokenizer)
        output_tokens = (
            trace_tokens if trace_tokens is not None else config["output_tokens"]
        )
        print(f"Running {case.id} with {output_tokens} output tokens", flush=True)
        if trace:
            print(f"[INFINILM_BENCH_CASE] {json.dumps({'id': case.id})}", flush=True)
        if not trace:
            for _ in range(config["warmup_runs"]):
                runner.run(case, output_tokens, config["ignore_eos"])
        iterations = 1 if trace else config["measured_runs"]
        if iterations < 1:
            raise ValueError("At least one measured run is required")
        samples = []
        lengths = []
        for _ in range(iterations):
            result = runner.run(
                case, output_tokens, config["ignore_eos"], measure=not trace
            )
            lengths.append(len(result["input_ids"]))
            observed = len(result["token_ids"])
            if observed != output_tokens:
                raise RuntimeError(
                    f"{case.id} emitted {observed} tokens; expected {output_tokens}"
                )
            if not trace:
                samples.append(result["metrics"])
        if trace:
            print('[INFINILM_BENCH_CASE] {"id": null}', flush=True)
        length_match = output_tokens == 128 and (
            kind != "text" or all(length == 2048 for length in lengths)
        )
        if not trace and not length_match:
            print(
                f"Diagnostic only: {case.id} has input lengths {lengths} and {output_tokens} output tokens.",
                flush=True,
            )
        reports.append(
            {
                "case": case.identity(),
                "competition_length_match": length_match,
                "official_config": config,
                "actual_output_tokens": output_tokens,
                "actual_input_tokens": len(result["input_ids"]),
                "runs": samples,
                "median": summarize(samples) if samples else None,
            }
        )
    return reports


def generate_artifacts(runner, workloads, modalities, args):
    artifact_dir = args.output / "logits" / uuid4().hex
    artifact_dir.mkdir(parents=True)
    rows = []
    for kind in modalities:
        max_tokens = args.compare_tokens or (256 if kind == "text" else 128)
        for case in workloads.cases[kind]:
            print(f"Recording {case.id}", flush=True)
            if args.mode == "capture":
                result = runner.run(case, max_tokens, False, capture_logits=True)
            else:
                result = runner.run(case, max_tokens)
            record = save_case(artifact_dir, case, result)
            record["logits_file"] = (
                (artifact_dir / record["logits_file"])
                .relative_to(args.output)
                .as_posix()
            )
            rows.append({**record, "max_tokens": max_tokens})
    return rows


def run_native(worker_args, modalities, workloads):
    before = device_snapshot(worker_args.device)
    runner = NativeRunner(
        worker_args.model,
        worker_args.device,
        worker_args.tp,
        worker_args.cache_len,
        graph=worker_args.graph,
        expert_parallel=worker_args.expert_parallel,
        pre_transpose=worker_args.pre_transpose,
        weight_load_mode=worker_args.weight_load_mode,
    )
    try:
        report = {
            "model_load_ms": runner.load_ms,
            "environment": environment(worker_args.device),
            "device_before_load": before,
            "device_after_load": device_snapshot(worker_args.device),
        }
        if worker_args.mode == "capture":
            report["cases"] = generate_artifacts(
                runner, workloads, modalities, worker_args
            )
        else:
            trace = worker_args.mode == "_trace_worker"
            report["workloads"] = performance(
                runner, workloads, modalities, worker_args.trace_tokens, trace
            )
            report["timing_scope"] = (
                "local InfiniLM chat API with media and prompt preprocessing"
            )
        if worker_args.graph:
            report["execution"] = runner.execution
        report["device_after_runs"] = device_snapshot(worker_args.device)
        return report
    finally:
        runner.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=[
            "suite",
            "performance",
            "trace",
            "capture",
            "reference",
            "compare",
            "_trace_worker",
        ],
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--eval-root", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument(
        "--device", default="metax", choices=["metax", "mars", "cuda", "cpu"]
    )
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument(
        "--expert-parallel",
        action="store_true",
        help="Shard complete experts across the native Mars or MetaX TP group",
    )
    parser.add_argument("--cache-len", type=int, default=4096)
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Request decode graphs and report actual execution modes",
    )
    parser.add_argument("--pre-transpose", action="store_true")
    parser.add_argument(
        "--weight-load-mode", choices=["async", "sync"], default="async"
    )
    parser.add_argument("--modality", action="append", choices=MODALITIES)
    parser.add_argument("--trace-tokens", type=int)
    parser.add_argument("--compare-tokens", type=int)
    parser.add_argument(
        "--hf-mars-compat",
        action="store_true",
        help="Use eager MoE and rank-aware empty KV tensors for the torch-mars reference",
    )
    parser.add_argument("--hf-device", default="cuda")
    parser.add_argument("--hf-device-map", choices=["balanced", "auto"])
    parser.add_argument("--capture-dir", type=Path)
    parser.add_argument("--reference-dir", type=Path)
    parser.add_argument("--require-benchmark-lengths", action="store_true")
    parser.add_argument("--require-token-match", action="store_true")
    parser.add_argument("--require-clean-trace", action="store_true")
    args = parser.parse_args()
    if args.hf_mars_compat and args.mode not in ("reference", "suite"):
        parser.error("--hf-mars-compat applies to reference and suite only")
    if args.expert_parallel:
        if args.mode in ("reference", "compare"):
            parser.error("--expert-parallel applies to native workloads only")
        if args.tp < 2 or args.device not in ("mars", "metax"):
            parser.error("--expert-parallel requires --tp >= 2 on Mars or MetaX")
        if args.graph:
            parser.error("Gemma 4 MoE does not support --graph")
    if args.require_benchmark_lengths and args.mode not in ("suite", "performance"):
        parser.error("--require-benchmark-lengths applies only to suite or performance")
    if args.mode == "compare" and not (args.capture_dir and args.reference_dir):
        parser.error("compare requires --capture-dir and --reference-dir")
    if args.mode != "compare" and not (args.eval_root and args.model):
        parser.error("this mode requires --eval-root and --model")
    if any(
        value is not None and value < 1
        for value in (args.tp, args.cache_len, args.trace_tokens, args.compare_tokens)
    ):
        parser.error("token counts, cache length and TP size must be positive")
    if args.trace_tokens is not None and args.mode not in (
        "suite",
        "trace",
        "_trace_worker",
    ):
        parser.error("--trace-tokens applies only to suite or trace")
    if args.trace_tokens == 1:
        parser.error("--trace-tokens must be at least two to exercise decode")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    return args


def subcommand(mode, output):
    return [
        sys.executable,
        str(Path(__file__).resolve()),
        mode,
        "--output",
        str(output),
    ]


def model_command(args, mode, output):
    command = subcommand(mode, output)
    command += ["--eval-root", str(args.eval_root), "--model", str(args.model)]
    for modality in args.modality or ():
        command += ["--modality", modality]
    if mode == "reference":
        command += ["--hf-device", args.hf_device]
        if args.hf_mars_compat:
            command.append("--hf-mars-compat")
        if args.hf_device_map is not None:
            command += ["--hf-device-map", args.hf_device_map]
    else:
        command += [
            "--device",
            args.device,
            "--tp",
            str(args.tp),
            "--cache-len",
            str(args.cache_len),
            "--weight-load-mode",
            args.weight_load_mode,
        ]
        if args.graph:
            command.append("--graph")
        if args.expert_parallel:
            command.append("--expert-parallel")
        if args.pre_transpose:
            command.append("--pre-transpose")
    if mode in ("trace", "_trace_worker") and args.trace_tokens is not None:
        command += ["--trace-tokens", str(args.trace_tokens)]
    if mode == "performance" and args.require_benchmark_lengths:
        command.append("--require-benchmark-lengths")
    if mode == "trace" and args.require_clean_trace:
        command.append("--require-clean-trace")
    if mode in ("capture", "reference") and args.compare_tokens is not None:
        command += ["--compare-tokens", str(args.compare_tokens)]
    return command


def run_suite(args):
    outcomes = {}
    for mode in ("performance", "trace", "capture", "reference"):
        print(f"Starting {mode}", flush=True)
        command = model_command(args, mode, args.output / mode)
        outcomes[mode] = subprocess.run(command, check=False).returncode
    outcomes["compare"] = None
    if outcomes["capture"] == outcomes["reference"] == 0:
        command = subcommand("compare", args.output / "compare")
        command += [
            "--capture-dir",
            str(args.output / "capture"),
            "--reference-dir",
            str(args.output / "reference"),
        ]
        if args.require_token_match:
            command.append("--require-token-match")
        outcomes["compare"] = subprocess.run(command, check=False).returncode
    write_json(args.output / "suite.json", {"exit_codes": outcomes})
    return int(any(status != 0 for status in outcomes.values()))


def main():
    args = parse_args()
    if args.mode == "suite":
        return run_suite(args)
    if args.mode == "compare":
        report = compare_cases(args.capture_dir, args.reference_dir)
        write_json(args.output / "comparison.json", report)
        print(
            f"Prompt IDs {report['prompt_id_matches']}/{len(report['cases'])}, "
            f"exact sequence {report['sequence_matches']}/{len(report['cases'])}"
        )
        return int(
            args.require_token_match
            and (
                not report["cases"]
                or report["prompt_id_matches"] != len(report["cases"])
                or report["sequence_matches"] != len(report["cases"])
            )
        )

    if args.mode == "trace":
        env = {
            **os.environ,
            "INFINI_OPS_TRACE_CALLS": "1",
            "INFINILM_BENCH_TRACE": "1",
            "PYTHONUNBUFFERED": "1",
        }
        log = args.output / "trace.log"
        with log.open("wb") as target:
            result = subprocess.run(
                model_command(args, "_trace_worker", args.output),
                env=env,
                stdout=target,
                stderr=subprocess.STDOUT,
            )
        report = audit_trace(log, args.device, args.tp)
        report["worker_exit_code"] = result.returncode
        write_json(args.output / "trace_summary.json", report)
        print(f"Trace status {report['status']}, worker exit code {result.returncode}")
        accepted = {"device_evidence_available"}
        if not args.require_clean_trace:
            accepted.add("host_readback_review_required")
        return int(result.returncode != 0 or report["status"] not in accepted)

    if args.mode == "performance" and any(
        os.environ.get(key) == "1"
        for key in ("INFINI_OPS_TRACE_CALLS", "INFINILM_BENCH_TRACE")
    ):
        raise ValueError(
            "Disable both trace environment variables before measuring performance"
        )

    workloads = Workloads(args.eval_root)
    modalities = selected_modalities(args)
    report = {
        "mode": args.mode,
        "model_path": str(args.model.resolve()),
        "model_identity": model_identity(args.model),
        "assets_sha256": workloads.assets_sha256,
        "experiment": {"modalities": modalities},
    }
    if args.mode == "reference":
        runner = ReferenceRunner(
            args.model,
            args.hf_device,
            args.hf_device_map,
            mars_compat=args.hf_mars_compat,
        )
        report.update(
            cases=generate_artifacts(runner, workloads, modalities, args),
            model_load_ms=runner.load_ms,
            environment=environment(args.hf_device),
            device_after_runs=device_snapshot(args.hf_device.split(":")[0]),
            experiment={
                "modalities": modalities,
                "hf_device": args.hf_device,
                "hf_device_map": args.hf_device_map,
                "resolved_device_map": runner.device_map,
                "dtype": "bfloat16",
                "attention": "eager",
                "experts": runner.experts,
                "use_cache": runner.use_cache,
                "hf_mars_compat": args.hf_mars_compat,
                "ffmpeg": shutil.which("ffmpeg"),
            },
        )
    else:
        report["experiment"].update(
            tp=args.tp,
            expert_parallel=args.expert_parallel,
            moe_ep_size=args.tp if args.expert_parallel else 1,
            cache_len=args.cache_len,
            cache="static",
            pre_transpose=args.pre_transpose,
            weight_load_mode=args.weight_load_mode,
            graph=args.graph,
            prefix_cache=False,
        )
        report.update(run_native(args, modalities, workloads))

    name = {
        "performance": "performance.json",
        "_trace_worker": "trace_workload.json",
    }.get(args.mode, "capture.json")
    write_json(args.output / name, report)
    if args.mode == "performance":
        summaries = [
            {
                "modality": row["case"]["modality"],
                "model_load_ms": report["model_load_ms"],
                "competition_length_match": row["competition_length_match"],
                **row["median"],
            }
            for row in report["workloads"]
        ]
        with (args.output / "performance.csv").open(
            "w", newline="", encoding="utf-8"
        ) as target:
            writer = csv.DictWriter(target, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        if args.require_benchmark_lengths:
            return int(any(not row["competition_length_match"] for row in summaries))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
