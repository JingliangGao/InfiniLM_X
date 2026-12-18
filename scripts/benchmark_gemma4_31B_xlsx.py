#!/usr/bin/env python3
"""对 Gemma-4-31B 按 data_template.xlsx 中的场景执行推理，生成新的结果 xlsx，不覆盖模板。"""

import argparse
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from openpyxl import load_workbook

REPO_ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description="Gemma-4-31B inference benchmark to xlsx")
    parser.add_argument("--model", default="/home/kylin/gjl/model/gemma-4-31B-it")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="张量并行 GPU 数；显存不足时会自动回退到流水线并行",
    )
    parser.add_argument(
        "--pipeline-parallel-size",
        type=int,
        default=0,
        help="流水线并行阶段数；0 表示自动选择（显存放不下时自动按 GPU 拆分）",
    )
    parser.add_argument("--prompt", default="用一句话解释什么是机器学习：")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false")
    parser.add_argument("--cache-type", default="static", choices=["static", "paged"])
    parser.add_argument("--attn", default="default")
    parser.add_argument("--enable-graph", action="store_true")
    parser.add_argument("--max-cache-len", type=int, default=4096)
    parser.add_argument("--sampler-interval-ms", type=float, default=100.0)
    parser.add_argument(
        "--template",
        type=Path,
        default=REPO_ROOT / "data" / "data_template.xlsx",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data" / "gemma4_31B_benchmark.xlsx",
        help="新建的结果 xlsx 路径，默认 data/gemma4_31B_benchmark.xlsx",
    )
    args = parser.parse_args()
    if args.output.resolve() == args.template.resolve():
        parser.error("--output 不能与 --template 相同，禁止覆盖 data_template.xlsx")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.tensor_parallel_size < 1:
        parser.error("--tensor-parallel-size must be positive")
    if args.pipeline_parallel_size < 0:
        parser.error("--pipeline-parallel-size must be >= 0")
    if args.pipeline_parallel_size > 1 and args.tensor_parallel_size > 1:
        parser.error("31B 脚本暂不支持同时启用 tensor parallel 与 pipeline parallel")
    return args


def run_command(cmd, timeout=10):
    try:
        completed = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_usage():
    out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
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


class GpuSampler(threading.Thread):
    """在后台采样各 GPU 的显存占用与利用率。"""

    def __init__(self, interval_s):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self._stop_event = threading.Event()
        self.samples = []

    def run(self):
        while not self._stop_event.is_set():
            usage = gpu_usage()
            timestamp = time.perf_counter()
            if usage:
                self.samples.append((timestamp, usage))
            self._stop_event.wait(self.interval_s)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)

    def summarize(self, baseline, run_start=None, run_end=None, gpu_ids=None):
        if not self.samples:
            return "N/A", "N/A"
        indices = list(gpu_ids) if gpu_ids else []
        if not indices:
            peak_delta = {}
            for _, usage in self.samples:
                for index, (memory_mib, _) in usage.items():
                    base = baseline.get(index, (0.0, 0.0))[0]
                    peak_delta[index] = max(
                        peak_delta.get(index, 0.0), memory_mib - base
                    )
            if not peak_delta:
                return "N/A", "N/A"
            indices = [max(peak_delta, key=peak_delta.get)]
        memory_parts = []
        util_parts = []
        for index in indices:
            base = baseline.get(index, (0.0, 0.0))[0]
            peak_delta = 0.0
            for _, usage in self.samples:
                if index in usage:
                    peak_delta = max(peak_delta, usage[index][0] - base)
            peak_util = None
            for timestamp, usage in self.samples:
                if run_start is not None and not (
                    run_start <= timestamp <= run_end
                ):
                    continue
                if index in usage:
                    peak_util = max(peak_util or 0.0, usage[index][1])
            if peak_util is None:
                for _, usage in self.samples:
                    if index in usage:
                        peak_util = max(peak_util or 0.0, usage[index][1])
            memory_parts.append(
                f"GPU{index} {max(0.0, peak_delta) / 1024.0:.2f} GB"
            )
            util_parts.append(
                f"GPU{index} {peak_util:.1f}%"
                if peak_util is not None
                else f"GPU{index} N/A"
            )
        return " / ".join(memory_parts), " / ".join(util_parts)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def measure_run(llm, messages, sampling_params):
    """采集单次 chat 的 TTFT、TPOT、prefill 与端到端指标。"""
    engine = llm.engine
    runner = engine.model_runner
    add_request = engine.add_request
    step = engine.step
    execute_model = runner.execute_model

    requests = []
    arrivals = []
    prefill_s = None

    def observe_request(request):
        requests.append(request)
        return add_request(request)

    def observe_prefill(scheduler_output):
        nonlocal prefill_s
        if prefill_s is not None or not scheduler_output.is_prefill:
            return execute_model(scheduler_output)
        started = time.perf_counter()
        result = execute_model(scheduler_output)
        prefill_s = time.perf_counter() - started
        return result

    def record_step():
        before = len(requests[0].generated_token_ids)
        result = step()
        emitted = len(requests[0].generated_token_ids) - before
        if emitted > 1:
            raise RuntimeError("per-token timing requires one emitted token per step")
        if emitted:
            arrivals.append(time.perf_counter())
        return result

    with ExitStack() as stack:
        stack.enter_context(patch.object(engine, "add_request", observe_request))
        stack.enter_context(patch.object(runner, "execute_model", observe_prefill))
        stack.enter_context(patch.object(engine, "step", record_step))
        started = time.perf_counter()
        output = llm.chat(messages, sampling_params=sampling_params, use_tqdm=False)[0]
        finished = time.perf_counter()
        text = output.outputs[0].text
        tokens = list(output.outputs[0].token_ids)

    if prefill_s is None or prefill_s <= 0:
        raise RuntimeError("模型执行中未捕获到 prefill 阶段")
    if len(arrivals) != len(tokens):
        raise RuntimeError("计时时间戳数量与生成 token 数量不一致")
    if not arrivals:
        raise RuntimeError("推理未产生任何 token")

    input_tokens = len(requests[0].prompt_token_ids)
    gaps = [right - left for left, right in zip(arrivals, arrivals[1:])]
    decode_s = arrivals[-1] - arrivals[0] if gaps else 0.0
    e2e_s = finished - started
    return {
        "text": text,
        "input_tokens": input_tokens,
        "output_tokens": len(tokens),
        "ttft_ms": (arrivals[0] - started) * 1000.0,
        "prefill_ms": prefill_s * 1000.0,
        "tpot_ms_per_token": decode_s * 1000.0 / len(gaps) if gaps else None,
        "tpot_p50_ms": percentile([gap * 1000.0 for gap in gaps], 0.50),
        "tpot_p90_ms": percentile([gap * 1000.0 for gap in gaps], 0.90),
        "prefill_tokens_per_s": input_tokens / prefill_s,
        "decode_tokens_per_s": len(gaps) / decode_s if decode_s > 0 else None,
        "e2e_ms": e2e_s * 1000.0,
        "e2e_tokens_per_s": len(arrivals) / e2e_s,
        "run_start": started,
        "run_end": finished,
    }


def median_metric(runs, key):
    values = [run[key] for run in runs if run[key] is not None]
    return statistics.median(values) if values else None


def format_number(value, digits):
    return "N/A" if value is None else round(value, digits)


def cuda_version():
    output = run_command(["nvcc", "--version"])
    match = re.search(r"release\s+([0-9.]+)", output)
    return match.group(1) if match else "unknown"


def default_environment_text():
    gpu_names = []
    out = run_command(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    )
    for line in out.splitlines():
        name = line.strip()
        if name and name not in gpu_names:
            gpu_names.append(name)
    gpu_text = ", ".join(gpu_names) if gpu_names else "N/A"
    cpu_text = "N/A"
    lscpu = run_command(["bash", "-lc", "lscpu | grep 'Model name' | head -n 1"])
    if ":" in lscpu:
        cpu_text = lscpu.split(":", 1)[1].strip()
    return f"GPU:{gpu_text} / CPU: {cpu_text}"


def environment_text_for_scenario(gpu_ids, tp, pp, input_tokens):
    if not gpu_ids:
        base = default_environment_text()
    else:
        names = {device[0]: device[1] for device in gpu_devices()}
        counts = {}
        for gpu_id in gpu_ids:
            name = names.get(gpu_id, f"GPU{gpu_id}")
            counts[name] = counts.get(name, 0) + 1
        gpu_desc = ", ".join(
            f"{name}×{count}" if count > 1 else name
            for name, count in counts.items()
        )
        if len(gpu_ids) > 1:
            topology = f"多卡 GPU {len(gpu_ids)}（TP={tp}, PP={pp}）"
        else:
            topology = "单卡 GPU 1"
        base = f"{gpu_desc}，{topology}"
    if input_tokens is not None:
        base += f"，输入 {input_tokens:,} tokens"
    return base


def parse_input_tokens(text):
    if not text:
        return None
    match = re.search(
        r"(?:输入|input)\s*([0-9][0-9,]*)\s*tokens", str(text), re.IGNORECASE
    )
    return int(match.group(1).replace(",", "")) if match else None


def template_scenarios(sheet):
    scenarios = []
    for row in range(2, max(sheet.max_row, 2) + 1):
        env_value = sheet.cell(row=row, column=1).value
        soft_value = sheet.cell(row=row, column=2).value
        if not env_value and not soft_value:
            continue
        scenarios.append({"row": row, "input_tokens": parse_input_tokens(env_value)})
    if not scenarios:
        scenarios.append({"row": 2, "input_tokens": None})
    return scenarios


def build_messages_for_tokens(engine, target_tokens):
    """构造聊天模板编码后恰好为 target_tokens 个 token 的消息。"""
    tokenizer = engine.tokenizer
    seed_ids = tokenizer.encode(
        "The quick brown fox jumps over the lazy dog. ", add_special_tokens=False
    )
    if not seed_ids:
        raise RuntimeError("seed 文本分词结果为空")

    def encode_chat(content):
        conversation = [{"role": "user", "content": [{"type": "text", "text": content}]}]
        prompt = engine.apply_chat_template(conversation, add_generation_prompt=True)
        return tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def content_for_tokens(count):
        if count <= 0:
            return ""
        repeats = (count + len(seed_ids) - 1) // len(seed_ids)
        return tokenizer.decode((seed_ids * repeats)[:count])

    overhead = len(encode_chat("x")) - 1
    k = max(0, target_tokens - overhead)
    seen = set()
    for _ in range(128):
        if k in seen:
            break
        seen.add(k)
        content = content_for_tokens(k)
        actual = len(encode_chat(content))
        if actual == target_tokens:
            return [[{"role": "user", "content": [{"type": "text", "text": content}]}]]
        delta = target_tokens - actual
        k = max(0, k + (delta if abs(delta) > 1 else (1 if delta > 0 else -1)))
    for candidate in range(max(0, k - 64), k + 65):
        content = content_for_tokens(candidate)
        if len(encode_chat(content)) == target_tokens:
            return [[{"role": "user", "content": [{"type": "text", "text": content}]}]]
    raise RuntimeError(f"无法构造恰好 {target_tokens} 个输入 token 的 prompt")


def scenario_values(runs, load_ms_value, memory_text, sm_text):
    ttft_ms = format_number(median_metric(runs, "ttft_ms"), 2)
    tpot_ms = format_number(median_metric(runs, "tpot_ms_per_token"), 2)
    p50 = median_metric(runs, "tpot_p50_ms")
    p90 = median_metric(runs, "tpot_p90_ms")
    tpot_percentiles = (
        "N/A" if p50 is None or p90 is None else f"{p50:.2f} / {p90:.2f}"
    )
    prefill_throughput = format_number(median_metric(runs, "prefill_tokens_per_s"), 1)
    decode_throughput = format_number(median_metric(runs, "decode_tokens_per_s"), 1)
    e2e_ms = format_number(median_metric(runs, "e2e_ms"), 1)
    e2e_throughput = format_number(median_metric(runs, "e2e_tokens_per_s"), 1)
    return [
        load_ms_value,
        ttft_ms,
        tpot_ms,
        tpot_percentiles,
        prefill_throughput,
        decode_throughput,
        e2e_ms,
        e2e_throughput,
        memory_text,
        sm_text,
    ]


def gpu_devices():
    out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    devices = []
    for line in out.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            try:
                devices.append((int(parts[0]), parts[1], float(parts[2])))
            except ValueError:
                continue
    devices.sort(key=lambda item: (-item[2], item[0]))
    return devices


def model_weight_bytes(model_path):
    total = sum(path.stat().st_size for path in sorted(model_path.glob("*.safetensors")))
    if total == 0:
        total = sum(path.stat().st_size for path in sorted(model_path.glob("*.bin")))
    return total


def pipeline_layer_counts(num_layers, pp_size):
    counts = [num_layers // pp_size] * pp_size
    for i in range(num_layers % pp_size):
        counts[i] += 1
    if len(counts) >= 2 and counts[-1] > 3:
        counts[0] += 2
        counts[-1] -= 2
    return counts


def select_topology(args, model_path):
    if args.device != "cuda":
        return args.tensor_parallel_size, max(1, args.pipeline_parallel_size), [], []
    devices = gpu_devices()
    if not devices:
        return args.tensor_parallel_size, max(1, args.pipeline_parallel_size), [], []
    model_bytes = model_weight_bytes(model_path)
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    text_cfg = config.get("text_config", config)
    num_layers = int(text_cfg.get("num_hidden_layers", 1))
    vocab_size = int(text_cfg.get("vocab_size", 0))
    hidden_size = int(text_cfg.get("hidden_size", 0))
    embed_bytes = vocab_size * hidden_size * 2
    tied = bool(config.get("tie_word_embeddings", text_cfg.get("tie_word_embeddings", True)))
    mm_extra = 1.2e9 if config.get("vision_config") is not None else 0.0
    layer_bytes = max(0.0, (model_bytes - embed_bytes) / max(num_layers, 1))
    overhead = 2.5e9

    def tp_needs(tp):
        if tp > len(devices):
            return None
        needs = []
        for rank in range(tp):
            need = max(0.0, (model_bytes - embed_bytes) / tp) + embed_bytes + overhead
            if rank == 0:
                need += mm_extra
            needs.append(need)
        return needs

    def pp_needs(pp):
        if pp < 2 or pp > len(devices):
            return None
        counts = pipeline_layer_counts(num_layers, pp)
        needs = []
        for stage, count in enumerate(counts):
            need = count * layer_bytes + overhead
            if stage == 0:
                need += embed_bytes + mm_extra
            if stage == pp - 1 and tied:
                need += embed_bytes
            needs.append(need)
        return needs

    def fits(needs):
        for index, need in enumerate(needs or []):
            if devices[index][2] * 1024 * 1024 < need:
                return False
        return needs is not None

    requested_tp = max(1, args.tensor_parallel_size)
    requested_pp = args.pipeline_parallel_size
    notes = []
    if requested_pp > 0:
        pp = requested_pp
        tp = requested_tp if pp == 1 else 1
        needs = tp_needs(tp) if pp == 1 else pp_needs(pp)
        if not fits(needs):
            raise RuntimeError(
                f"指定的并行配置 tp={tp}, pp={pp} 预估显存不足: "
                f"需求 {[round(x / 1e9, 1) for x in (needs or [])]} GB，"
                f"GPU 显存 {[round(d[2] * 1024 * 1024 / 1e9, 1) for d in devices]} GB"
            )
        gpu_ids = [device[0] for device in devices[: pp if pp > 1 else tp]]
        return tp, pp, gpu_ids, notes

    if fits(tp_needs(requested_tp)):
        tp = requested_tp
        pp = 1
        gpu_ids = [device[0] for device in devices[:tp]]
        return tp, pp, gpu_ids, notes

    if requested_tp > 1:
        notes.append(
            f"--tensor-parallel-size {requested_tp} 所需单卡显存超过当前可用 GPU 显存，"
            "自动切换为流水线并行"
        )
    for pp_try in range(2, len(devices) + 1):
        needs = pp_needs(pp_try)
        if fits(needs):
            notes.append(
                f"使用流水线并行 pp={pp_try}, tp=1，GPU 顺序: "
                + ", ".join(str(device[0]) for device in devices[:pp_try])
            )
            return 1, pp_try, [device[0] for device in devices[:pp_try]], notes
    raise RuntimeError(
        f"模型权重约 {model_bytes / 1e9:.1f} GB，当前 GPU 显存不足以容纳该模型: "
        + ", ".join(
            f"GPU{d[0]} {d[1]} {d[2] * 1024 * 1024 / 1e9:.1f}GB" for d in devices
        )
    )


def free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class PipelineWorkers:
    """启动非首阶段的 pipeline_worker 子进程，并在结束时回收。"""

    def __init__(self, model_path, args, tp, pp, gpu_ids, max_cache_len, master_port):
        self.log_dir = Path(tempfile.mkdtemp(prefix="gemma4_31B_pp_"))
        self.processes = []
        base_env = os.environ.copy()
        for stage in range(1, pp):
            command = [
                sys.executable,
                "-m",
                "infinilm.server.pipeline_worker",
                "--model",
                str(model_path),
                "--device",
                args.device,
                "--dtype",
                args.dtype,
                "--tp",
                str(tp),
                "--pp",
                str(pp),
                "--pp-stage",
                str(stage),
                "--master-addr",
                "127.0.0.1",
                "--master-port",
                str(master_port),
                "--attn",
                args.attn,
                "--max-cache-len",
                str(max_cache_len),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--disable-prefix-caching",
            ]
            env = base_env.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[stage])
            env["PYTHONUNBUFFERED"] = "1"
            log_path = self.log_dir / f"pipeline_stage{stage}.log"
            log_handle = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
            self.processes.append((stage, process, log_handle, log_path))

    def dump_logs(self, tail_lines=80):
        for stage, _, _, log_path in self.processes:
            print(f"\n===== pipeline stage {stage} 日志末尾 =====", file=sys.stderr)
            try:
                lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                print("\n".join(lines[-tail_lines:]), file=sys.stderr)
            except OSError as error:
                print(f"<读取日志失败: {error}>", file=sys.stderr)

    def stop(self, keep_logs=False):
        for _, process, _, _ in self.processes:
            if process.poll() is None:
                process.terminate()
        for stage, process, log_handle, _ in self.processes:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            log_handle.close()
        if not keep_logs:
            shutil.rmtree(self.log_dir, ignore_errors=True)


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.is_dir():
        raise FileNotFoundError(f"模型目录不存在: {model_path}")
    if not args.template.is_file():
        raise FileNotFoundError(f"模板文件不存在: {args.template}")

    workbook = load_workbook(args.template)
    sheet = workbook.active
    scenarios = template_scenarios(sheet)
    target_tokens_list = [
        scenario["input_tokens"]
        for scenario in scenarios
        if scenario["input_tokens"] is not None
    ]
    max_cache_len = max(
        args.max_cache_len,
        (max(target_tokens_list) if target_tokens_list else 0)
        + args.max_new_tokens
        + 64,
    )

    tp, pp, gpu_ids, topology_notes = select_topology(args, model_path)
    for note in topology_notes:
        print(f"[并行配置] {note}", flush=True)
    print(
        f"[并行配置] tp={tp}, pp={pp}, 使用 GPU: {gpu_ids if gpu_ids else 'CPU/default'}",
        flush=True,
    )
    if args.enable_graph and pp > 1:
        raise RuntimeError("pipeline parallel 暂不支持 --enable-graph")
    if args.device == "cuda" and gpu_ids:
        if pp > 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpu_ids[:tp])

    from infinilm.llm.llm import LLM
    from infinilm.llm.sampling_params import SamplingParams

    baseline = gpu_usage() if args.device != "cpu" else {}
    sampler = GpuSampler(args.sampler_interval_ms / 1000.0)
    if args.device != "cpu":
        sampler.start()

    master_port = free_tcp_port() if pp > 1 else None
    workers = None
    model = None
    failed = False
    load_start = time.perf_counter()
    try:
        if pp > 1:
            workers = PipelineWorkers(
                model_path, args, tp, pp, gpu_ids, max_cache_len, master_port
            )
        llm_kwargs = dict(
            model_path=str(model_path),
            device=args.device,
            dtype=args.dtype,
            tensor_parallel_size=tp,
            cache_type=args.cache_type,
            max_batch_size=1,
            max_cache_len=max_cache_len,
            max_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            enable_graph=args.enable_graph,
            attn_backend=args.attn,
            enable_prefix_caching=False,
        )
        if pp > 1:
            llm_kwargs.update(
                pipeline_parallel_size=pp,
                pipeline_parallel_stage=0,
                master_addr="127.0.0.1",
                master_port=master_port,
            )
        model = LLM(**llm_kwargs)
        load_ms = (time.perf_counter() - load_start) * 1000.0

        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_new_tokens,
            ignore_eos=args.ignore_eos,
        )

        results = []
        for scenario in scenarios:
            target_tokens = scenario["input_tokens"]
            if target_tokens is None:
                messages = [
                    [{"role": "user", "content": [{"type": "text", "text": args.prompt}]}]
                ]
            else:
                messages = build_messages_for_tokens(model.engine, target_tokens)
            for _ in range(args.warmup):
                model.chat(messages, sampling_params=sampling_params, use_tqdm=False)
            runs = []
            for _ in range(args.repeat):
                runs.append(measure_run(model, messages, sampling_params))
            actual_tokens = runs[0]["input_tokens"]
            if target_tokens is not None and actual_tokens != target_tokens:
                raise RuntimeError(
                    f"第 {scenario['row']} 行要求输入 {target_tokens} tokens，"
                    f"实际为 {actual_tokens} tokens"
                )
            results.append(
                {
                    "row": scenario["row"],
                    "target_tokens": target_tokens,
                    "runs": runs,
                    "text": runs[0]["text"],
                }
            )
    except BaseException:
        failed = True
        raise
    finally:
        if model is not None:
            model.close()
        if workers is not None:
            workers.stop(keep_logs=failed)
            if failed:
                workers.dump_logs()
            shutil.rmtree(workers.log_dir, ignore_errors=True)
        if args.device != "cpu":
            sampler.stop()

    load_ms_value = round(load_ms, 1)
    cache_label = "静态 KV cache" if args.cache_type == "static" else "Paged KV cache"
    default_soft = (
        f"InfiniLM / CUDA {cuda_version()} / {args.dtype.upper()} / "
        f"batch 1 / {cache_label}"
    )
    for result in results:
        row = result["row"]
        runs = result["runs"]
        run_start = min(run["run_start"] for run in runs)
        run_end = max(run["run_end"] for run in runs)
        memory_text, sm_text = (
            sampler.summarize(baseline, run_start, run_end, gpu_ids)
            if args.device != "cpu"
            else ("N/A", "N/A")
        )
        result["memory_text"] = memory_text
        result["sm_text"] = sm_text
        result["values"] = scenario_values(runs, load_ms_value, memory_text, sm_text)
        sheet.cell(row=row, column=1).value = environment_text_for_scenario(
            gpu_ids, tp, pp, result["target_tokens"]
        )
        if not sheet.cell(row=row, column=2).value:
            sheet.cell(row=row, column=2).value = default_soft
        for column, value in enumerate(result["values"], start=3):
            sheet.cell(row=row, column=column).value = value

    max_memory_len = max((len(str(r["memory_text"])) for r in results), default=0)
    max_sm_len = max((len(str(r["sm_text"])) for r in results), default=0)
    sheet.column_dimensions["K"].width = max(
        sheet.column_dimensions["K"].width or 8.43, min(80.0, max_memory_len * 1.1 + 2)
    )
    sheet.column_dimensions["L"].width = max(
        sheet.column_dimensions["L"].width or 8.43, min(80.0, max_sm_len * 1.1 + 2)
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp_output = args.output.with_name(args.output.name + ".tmp")
    workbook.save(temp_output)
    temp_output.replace(args.output)

    print(
        f"模型: {model_path} (tensor_parallel_size={tp}, "
        f"pipeline_parallel_size={pp}, gpus={gpu_ids})"
    )
    for result in results:
        runs = result["runs"]
        values = result["values"]
        print(f"\n场景行 {result['row']} (输入 {runs[0]['input_tokens']} tokens，"
              f"输出 {runs[0]['output_tokens']} tokens):")
        print(f"生成文本: {result['text']}")
        print(f"模型加载时间: {values[0]} ms")
        print(f"TTFT: {values[1]} ms")
        print(f"TPOT: {values[2]} ms/token  (p50 / p90: {values[3]})")
        print(f"Prefill 吞吐: {values[4]} tokens/s")
        print(f"Decode 吞吐: {values[5]} tokens/s")
        print(f"端到端: {values[6]} ms  ({values[7]} tokens/s)")
        print(f"显存占用: {values[8]}  SM利用率: {values[9]}")
    print(f"\n模板（未覆盖）: {args.template}")
    print(f"结果已写入新文件: {args.output}")


if __name__ == "__main__":
    main()
