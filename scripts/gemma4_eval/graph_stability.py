"""Run one isolated Mars or MetaX graph regression. Generate the eager baseline first."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from runners import NativeRunner
from workloads import Case, Workloads


def free_memory(device):
    free, total = ctypes.c_size_t(), ctypes.c_size_t()
    prefix = {"mars": "hc", "metax": "mc"}[device]
    runtime = ctypes.CDLL(f"lib{prefix}runtime.so")
    query = getattr(runtime, f"{prefix}MemGetInfo")
    status = query(ctypes.byref(free), ctypes.byref(total))
    if status:
        raise RuntimeError(f"{prefix}MemGetInfo failed: {status}")
    return free.value


def digest(value):
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def loaded_libraries():
    return sorted(
        {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(
                k in line
                for k in (
                    "libinfiniops.so",
                    "libhcFlashAttn",
                    "libmcFlashAttn",
                    "_infinilm.",
                    "libinfinilm_runtime",
                )
            )
        }
    )


def comparison_lengths(reference, tokens):
    """Count identical tokens and the logits rows generated from a common prefix."""
    if len(reference) != len(tokens):
        raise ValueError("graph reference length differs from the generated sequence")
    for i, (expected, actual) in enumerate(zip(reference, tokens)):
        if expected != actual:
            return i, i + 1
    return len(tokens), len(tokens)


def validate_capture(key, tokens, logits, count):
    if len(tokens) != count or len(logits) != count:
        raise ValueError(f"{key} expected {count} tokens and matching logits rows")
    if not np.isfinite(logits).all():
        raise ValueError(f"{key} produced non-finite logits")


def check(args, runner):
    graph = args.mode != "eager"
    config = json.loads((args.model / "config.json").read_text())
    window = config.get("text_config", config)["sliding_window"]
    work = Workloads(args.eval_root)
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    baseline = root / "eager.json"
    reference = json.loads(baseline.read_text())["cases"] if graph else {}
    captured = (
        json.loads((root / "device_graph.json").read_text())["cases"]
        if args.mode == "host_replay"
        else None
    )
    report = {
        "cache_len": args.cache_len,
        "model": str(args.model),
        "device": args.device,
        "rounds": args.rounds if graph else 0,
        "cases": {},
        "free_bytes": [],
        "libraries": loaded_libraries(),
    }
    print(report["libraries"], flush=True)
    results = report["cases"]

    def run(case, count, length=None):
        data = runner.run(case, count, True, capture_logits=True)
        n = len(data["input_ids"])
        if length is not None and n != length:
            raise ValueError(f"{case.id} expected {length} input tokens, received {n}")
        tokens = data["token_ids"]
        logits = np.stack(data["logits"])
        validate_capture(case.id, tokens, logits, count)
        key = case.id
        item = {
            "length": n,
            "input": digest(data["input_ids"]),
            "tokens": tokens,
            "logits": digest(logits),
        }
        if key in results:
            for field, value in item.items():
                if results[key][field] != value:
                    raise RuntimeError(f"{key} {field} changed on repeat")
            return n
        results[key] = item
        path = root / f"{key}.npy"
        if graph:
            ref = reference[key]
            if ref["input"] != item["input"]:
                raise ValueError(f"{key} graph input differs from eager")
            common, stop = comparison_lengths(ref["tokens"], tokens)
            item["same_tokens"] = tokens == ref["tokens"]
            item["same_logits"] = item["logits"] == ref["logits"]
            item["common_steps"] = common
            item["compared_steps"] = stop
            if captured is not None:
                item["matches_capture"] = all(
                    item[field] == captured[key][field]
                    for field in ("input", "tokens", "logits")
                )
            expected = np.load(path, mmap_mode="r")
            if expected.shape != logits.shape or digest(expected) != ref["logits"]:
                raise ValueError(f"{key} saved logits differ from the eager report")
            item["first_equal"] = np.array_equal(expected[0], logits[0])
            item["max_abs"] = float(np.abs(expected[:stop] - logits[:stop]).max())
        else:
            np.save(path, logits)
        print(key, n, count, item.get("same_tokens"), item.get("max_abs"), flush=True)
        return n

    def text(key, repeats):
        return Case(key, "text", " hello" * repeats)

    short = text("short", 16)
    overhead = run(short, 8) - 16
    # A prefill of W-2 followed by five decode writes covers W-1 through W+3.
    cross = text("window", window - 2 - overhead)
    edge = text("capacity", args.cache_len - 4 - overhead)
    sequence = [
        (cross, 6, window - 2),
        (work.cases["image"][0], 8, None),
        (short, 8, None),
        (edge, 5, args.cache_len - 4),
    ]
    if config.get("audio_config"):
        sequence.append((work.cases["audio"][0], 8, None))
    sequence.append((short, 8, None))
    passes = 2 if graph else 1
    for _ in range(passes):
        for case, count, length in sequence:
            run(case, count, length)
    if graph:
        mode = args.mode
        steps = 7 + passes * sum(count - 1 for _, count, _ in sequence)
        prefills = 1 + passes * len(sequence)
        report["free_bytes"].append(free_memory(args.device))
        for i in range(args.rounds):
            run(short, 8)
            if (i + 1) % 10 == 0 or i + 1 == args.rounds:
                report["free_bytes"].append(free_memory(args.device))
        report["execution"] = runner.execution
        print(runner.execution, report["free_bytes"], flush=True)
        required = {mode: steps + 7 * args.rounds, "eager": prefills + args.rounds}
        actual = {k: v["steps"] for k, v in runner.execution.items()}
        if actual != required:
            raise RuntimeError(f"expected execution counts {required}, got {actual}")
        if mode == "device_graph":
            example = runner.execution[mode]["example"]
            if example["device_graph_segments"] != 1 or example["host_segments"] != 0:
                raise RuntimeError(
                    "expected one device graph segment and no host segments"
                )
    (root / f"{args.mode}.json").write_text(json.dumps(report, indent=2))
    if graph:
        required_fields = ["first_equal"]
        if captured is not None:
            required_fields.append("matches_capture")
        if args.mode == "mixed_graph":
            required_fields.extend(("same_logits", "same_tokens"))
        for key, result in results.items():
            for field in required_fields:
                if not result[field]:
                    raise RuntimeError(f"{key} failed graph validation for {field}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=["mars", "metax"], default="mars")
    parser.add_argument(
        "mode", choices=["eager", "mixed_graph", "device_graph", "host_replay"]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    parser.add_argument("--cache-len", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    graph = args.mode != "eager"
    if args.rounds < 0:
        parser.error("--rounds must be non-negative")
    if args.mode == "host_replay":
        os.environ.pop("INFINILM_REQUIRE_DEVICE_GRAPH", None)
        os.environ["INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS"] = "1"
    elif graph:
        os.environ.pop("INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS", None)
        os.environ["INFINILM_REQUIRE_DEVICE_GRAPH"] = "1"
    runner = NativeRunner(args.model, args.device, 1, args.cache_len, graph=graph)
    try:
        check(args, runner)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
