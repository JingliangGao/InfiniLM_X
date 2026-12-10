#!/usr/bin/env python3
"""End-to-end profiling for a single Gemma-4-E2B-it inference on InfiniLM.

Collects, for the whole process lifetime:
  * model construction (weight load) time and teardown time,
  * wall time of every inference run,
  * per-step latencies: the prefill step (TTFT-ish) and every decode step,
  * decode throughput (tokens/s) and latency percentiles,
  * GPU memory / utilisation and host RSS sampled during the run,
  * a cProfile breakdown of the host-side call tree,
  * raw step / GPU traces as CSV.

All artifacts land in --output-dir (profile.json, profile_report.txt, steps.csv,
gpu_memory.csv, cprofile.txt, cprofile.pstats, environment.txt).
"""

import argparse
import cProfile
import json
import os
import pstats
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="InfiniLM single-request profiling")
    parser.add_argument("--model", default="/home/kylin/gjl/model/gemma-4-E2B-it")
    parser.add_argument(
        "--device", default="cuda", help="cuda / cpu / ... (LLM device string)"
    )
    parser.add_argument("--prompt", default="用一句话解释什么是机器学习：")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1, help="untimed warmup runs")
    parser.add_argument("--repeat", type=int, default=3, help="timed runs")
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--ignore-eos", action="store_true", default=True)
    parser.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false")
    parser.add_argument("--enable-graph", action="store_true")
    parser.add_argument("--attn", default="default")
    parser.add_argument("--cache-type", default="static", choices=["static", "paged"])
    parser.add_argument("--sampler-interval-ms", type=float, default=100.0)
    parser.add_argument("--no-resource-sampler", dest="sampler", action="store_false")
    parser.add_argument("--no-cprofile", dest="cprofile", action="store_false")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def run_command(cmd, timeout=20):
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return completed.stdout.strip()
    except Exception as error:  # pragma: no cover - best effort diagnostics
        return f"<{type(error).__name__}: {error}>"


def gpu_snapshot():
    """Return [(index, name, total_mib)] for every visible GPU."""
    out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            gpus.append((int(parts[0]), parts[1], int(float(parts[2]))))
    return gpus


def gpu_usage():
    out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        timeout=10,
    )
    usage = {}
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            try:
                usage[int(parts[0])] = (float(parts[1]), float(parts[2]))
            except ValueError:
                continue
    return usage


def host_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class ResourceSampler(threading.Thread):
    """Samples GPU memory/utilisation and host RSS while the engine runs."""

    def __init__(self, interval_s):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self.samples = []

    def run(self):
        start = time.perf_counter()
        while not self._stop_event.is_set():
            usage = gpu_usage()
            self.samples.append(
                {
                    "t_s": round(time.perf_counter() - start, 4),
                    "rss_mib": round(host_rss_mib(), 1),
                    "gpu": {str(index): value for index, value in usage.items()},
                }
            )
            self._stop_event.wait(self.interval_s)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)


def percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def summarize(values):
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "total_ms": round(sum(values), 3),
        "mean_ms": round(sum(values) / len(values), 3),
        "p50_ms": round(percentile(values, 0.5), 3),
        "p90_ms": round(percentile(values, 0.9), 3),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


def environment_report(args):
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
        "repo_root": str(REPO_ROOT),
        "arguments": vars(args),
        "cwd": os.getcwd(),
        "git_commit": run_command(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "git_status": run_command(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], timeout=30
        ),
        "nvidia_smi": run_command(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        "cuda_version": run_command(["nvcc", "--version"]),
        "cpu": run_command(["bash", "-lc", "lscpu | head -n 12"]),
    }
    try:
        import infinilm

        report["infinilm"] = getattr(infinilm, "__version__", "unknown")
        report["infinilm_path"] = os.path.dirname(os.path.abspath(infinilm.__file__))
    except Exception as error:
        report["infinilm"] = f"<{type(error).__name__}: {error}>"
    return report


def main():
    args = parse_args()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else REPO_ROOT
        / "outputs"
        / f"profile_gemma4_e2b_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    environment = environment_report(args)
    gpus = gpu_snapshot()

    sampler = (
        ResourceSampler(args.sampler_interval_ms / 1000.0) if args.sampler else None
    )
    if sampler is not None:
        sampler.start()

    load_start = time.perf_counter()
    model = LLM(
        model_path=args.model,
        device=args.device,
        cache_type=args.cache_type,
        max_batch_size=1,
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        enable_graph=args.enable_graph,
        attn_backend=args.attn,
    )
    load_s = time.perf_counter() - load_start

    engine = model.engine
    original_step = engine.step
    step_records = []
    active_run = {"index": -1}

    def timed_step():
        started = time.perf_counter()
        progressed = original_step()
        finished = time.perf_counter()
        step_records.append(
            {
                "run": active_run["index"],
                "index": len(
                    [s for s in step_records if s["run"] == active_run["index"]]
                ),
                "ms": (finished - started) * 1000.0,
                "scheduled": bool(progressed),
            }
        )
        return progressed

    engine.step = timed_step

    conversations = [
        [{"role": "user", "content": [{"type": "text", "text": args.prompt}]}]
    ]
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
        ignore_eos=args.ignore_eos,
    )

    for _ in range(args.warmup):
        model.chat(
            messages=conversations, sampling_params=sampling_params, use_tqdm=False
        )

    runs = []
    outputs = []
    for run_index in range(args.repeat):
        active_run["index"] = run_index
        started = time.perf_counter()
        run_outputs = model.chat(
            messages=conversations, sampling_params=sampling_params, use_tqdm=False
        )
        wall_s = time.perf_counter() - started
        runs.append({"run": run_index, "wall_ms": round(wall_s * 1000.0, 3)})
        outputs.append(
            {
                "run": run_index,
                "prompt": run_outputs[0].prompt,
                "text": run_outputs[0].outputs[0].text,
            }
        )

    engine.step = original_step

    profile_stats = None
    if args.cprofile:
        active_run["index"] = -2
        profiler = cProfile.Profile()
        profiler.enable()
        model.chat(
            messages=conversations, sampling_params=sampling_params, use_tqdm=False
        )
        profiler.disable()
        profile_stats = pstats.Stats(profiler)
        profile_stats.dump_stats(str(output_dir / "cprofile.pstats"))

    close_start = time.perf_counter()
    model.close()
    close_s = time.perf_counter() - close_start

    if sampler is not None:
        sampler.stop()

    # ---------------- aggregates ----------------
    per_run_steps = {}
    for record in step_records:
        if record["run"] < 0:
            continue
        per_run_steps.setdefault(record["run"], []).append(record)

    for run in runs:
        steps = [s["ms"] for s in per_run_steps.get(run["run"], []) if s["scheduled"]]
        if steps:
            prefill_ms = steps[0]
            decode = steps[1:]
            run["prefill_ms"] = round(prefill_ms, 3)
            run["decode"] = summarize(decode)
            decode_total_s = sum(decode) / 1000.0
            run["decode_tokens"] = len(decode)
            run["decode_tokens_per_s"] = (
                round(len(decode) / decode_total_s, 2) if decode_total_s > 0 else 0.0
            )
            run["steps"] = len(steps)
        else:
            run["prefill_ms"] = None
            run["decode"] = {"count": 0}

    # The first scheduled step of a run is the prefill; the rest are decode steps.
    decode_pool = []
    for run_index, records in per_run_steps.items():
        scheduled = [r["ms"] for r in records if r["scheduled"]]
        decode_pool.extend(scheduled[1:])
    prefill_pool = [
        [r["ms"] for r in records if r["scheduled"]][0]
        for records in per_run_steps.values()
        if any(r["scheduled"] for r in records)
    ]

    wall_ms = [run["wall_ms"] for run in runs]
    resource_summary = {}
    if sampler is not None and sampler.samples:
        gpu_peaks = {}
        gpu_util_peaks = {}
        for sample in sampler.samples:
            for index, (memory_mib, util_pct) in sample["gpu"].items():
                gpu_peaks[index] = max(gpu_peaks.get(index, 0.0), memory_mib)
                gpu_util_peaks[index] = max(gpu_util_peaks.get(index, 0.0), util_pct)
        resource_summary = {
            "samples": len(sampler.samples),
            "interval_ms": args.sampler_interval_ms,
            "gpu_peak_used_mib": gpu_peaks,
            "gpu_peak_util_pct": gpu_util_peaks,
            "host_rss_peak_mib": max(sample["rss_mib"] for sample in sampler.samples),
        }

    summary = {
        "load_ms": round(load_s * 1000.0, 3),
        "close_ms": round(close_s * 1000.0, 3),
        "wall": summarize(wall_ms),
        "prefill": summarize(prefill_pool),
        "decode_per_token": summarize(decode_pool),
        "decode_tokens_per_s_mean": round(
            sum(run.get("decode_tokens_per_s", 0.0) for run in runs)
            / max(len(runs), 1),
            2,
        ),
        "max_new_tokens": args.max_new_tokens,
    }

    profile = {
        "environment": environment,
        "model": {
            "path": args.model,
            "device": args.device,
            "gpus": gpus,
            "cache_type": args.cache_type,
            "attn_backend": args.attn,
            "enable_graph": args.enable_graph,
            "prompt": args.prompt,
        },
        "summary": summary,
        "runs": runs,
        "resources": resource_summary,
        "outputs": outputs,
    }

    with open(output_dir / "profile.json", "w", encoding="utf-8") as handle:
        json.dump(profile, handle, ensure_ascii=False, indent=2)

    with open(output_dir / "steps.csv", "w", encoding="utf-8") as handle:
        handle.write("run,step,phase,ms,scheduled\n")
        for record in step_records:
            if record["run"] < 0:
                continue
            phase = "prefill" if record["index"] == 0 else "decode"
            handle.write(
                f"{record['run']},{record['index']},{phase},{record['ms']:.3f},{int(record['scheduled'])}\n"
            )

    if sampler is not None:
        with open(output_dir / "gpu_memory.csv", "w", encoding="utf-8") as handle:
            indices = sorted(
                {key for sample in sampler.samples for key in sample["gpu"]}
            )
            handle.write(
                "t_s,rss_mib,"
                + ",".join(f"gpu{key}_used_mib,gpu{key}_util_pct" for key in indices)
                + "\n"
            )
            for sample in sampler.samples:
                row = [f"{sample['t_s']:.3f}", f"{sample['rss_mib']:.1f}"]
                for index in indices:
                    memory_mib, util_pct = sample["gpu"].get(index, ("", ""))
                    row.extend([str(memory_mib), str(util_pct)])
                handle.write(",".join(row) + "\n")

    with open(output_dir / "environment.txt", "w", encoding="utf-8") as handle:
        for key, value in environment.items():
            handle.write(f"{key}: {value}\n")

    if profile_stats is not None:
        with open(output_dir / "cprofile.txt", "w", encoding="utf-8") as handle:
            profile_stats.stream = handle
            profile_stats.sort_stats("cumulative").print_stats(60)

    report_lines = [
        "InfiniLM Gemma-4-E2B-it single-request profile",
        f"model            : {args.model}",
        f"device           : {args.device}  cache={args.cache_type}  attn={args.attn}  graph={args.enable_graph}",
        f"prompt           : {args.prompt}",
        f"max_new_tokens   : {args.max_new_tokens}  (ignore_eos={args.ignore_eos})",
        "",
        f"model load       : {summary['load_ms']:.1f} ms",
        f"model close      : {summary['close_ms']:.1f} ms",
        f"run wall time    : mean {summary['wall']['mean_ms']:.1f} ms "
        f"(p50 {summary['wall']['p50_ms']:.1f}, min {summary['wall']['min_ms']:.1f}, "
        f"max {summary['wall']['max_ms']:.1f})",
        f"prefill step     : mean {summary['prefill']['mean_ms']:.1f} ms "
        f"(p50 {summary['prefill']['p50_ms']:.1f}, min {summary['prefill']['min_ms']:.1f}, "
        f"max {summary['prefill']['max_ms']:.1f})",
        f"decode per token : mean {summary['decode_per_token']['mean_ms']:.1f} ms "
        f"(p50 {summary['decode_per_token']['p50_ms']:.1f}, "
        f"p90 {summary['decode_per_token']['p90_ms']:.1f}, "
        f"min {summary['decode_per_token']['min_ms']:.1f}, "
        f"max {summary['decode_per_token']['max_ms']:.1f}, "
        f"n={summary['decode_per_token']['count']})",
        f"decode speed     : {summary['decode_tokens_per_s_mean']:.2f} tokens/s",
        f"steps per run    : {[run.get('steps') for run in runs]}",
    ]
    if resource_summary:
        report_lines.extend(
            [
                "",
                f"GPU peak used    : {resource_summary['gpu_peak_used_mib']} MiB",
                f"GPU peak util    : {resource_summary['gpu_peak_util_pct']} %",
                f"host RSS peak    : {resource_summary['host_rss_peak_mib']:.0f} MiB",
            ]
        )
    report_lines.extend(["", "artifacts:"])
    for name in sorted(os.listdir(output_dir)):
        report_lines.append(f"  {name}")

    report = "\n".join(report_lines)
    (output_dir / "profile_report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nprofile directory: {output_dir}")


if __name__ == "__main__":
    main()
