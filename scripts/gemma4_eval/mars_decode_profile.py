"""Summarize one-token X203 hcTracer graphs from the Gemma 4 native FA path."""

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path


def classify(events, layers, ple):
    names = [i["name"] for i in events]
    linear = [i for i, n in enumerate(names) if "gemvt" in n or "FixedGemv" in n]
    gelus = [i for i, n in enumerate(names) if "Gelutanh" in n]
    if len(gelus) != layers * (2 if ple else 1) or not linear:
        raise ValueError("Unexpected MLP layout")
    labels = {i: "QKV/O" for i in linear}
    labels[linear[-1]] = "LM head"
    if ple:
        labels[linear[0]] = "PLE input"
    for j, k in enumerate(gelus):
        group = "PLE" if ple and j % 2 else "MLP"
        if (
            k - 1 not in linear
            or k + 2 not in linear
            or "MulKernel" not in names[k + 1]
        ):
            raise ValueError("Unexpected gate/up and down projection order")
        labels[k - 1] = group + " gate/up"
        labels[k + 2] = group + " down"
        labels[k] = labels[k + 1] = group + " activation"
    attention = collections.Counter()
    for n in names:
        if "flash_fwd" in n:
            kind = (
                "window"
                if "traits<256," in n
                else "global"
                if "traits<512," in n
                else "unknown"
            )
            attention[kind, "combine" in n] += 1
    full = 7 if ple else 10
    expected = {
        (key, combine): count
        for key, count in (("window", layers - full), ("global", full))
        for combine in (False, True)
    }
    if attention != expected or len(linear) != (
        6 * layers + 2 if ple else 4 * layers + full + 1
    ):
        raise ValueError("Incomplete or unsupported native graph layout")
    for i, n in enumerate(names):
        if i in labels:
            yield labels[i]
        elif "flash_fwd" in n:
            yield "FA window" if "traits<256," in n else "FA global"
        else:
            yield next(
                (
                    v
                    for k, v in [
                        ("FusedAddRmsNorm", "Add+Norm"),
                        ("RmsNorm", "Norm"),
                        ("Rotary", "RoPE"),
                        ("ReshapeAndCache", "KV write"),
                        ("Embedding", "Embedding"),
                        ("memcpy", "Transfers"),
                        ("Reduce", "Sampling"),
                        ("StoreIndex", "Sampling"),
                        ("AddKernel", "Add"),
                        ("MulScalar", "Scale"),
                        ("Sigmoid", "Sigmoid"),
                    ]
                    if k in n
                ),
                "Other",
            )


def summarize(path, model):
    layers = {"E2B": 35, "E4B": 42, "31B": 60}[model]
    events = json.loads(path.read_text(encoding="utf8"))["traceEvents"]
    launches = sorted(e["ts"] for e in events if e.get("name") == "hcGraphLaunch")
    if len(launches) < 3:
        raise ValueError("Need three or more device graph launches")
    device = sorted(
        (e for e in events if e.get("cat") == "1" and e.get("ph") == "X"),
        key=lambda e: e["ts"],
    )
    # HPCC 3.8.2.5 exports nanoseconds. Discard the first launch and
    # the last launch without a subsequent boundary. The runner synchronizes
    # each generated token before it submits the next graph.
    rows = []
    for a, b in zip(launches[1:], launches[2:]):
        step = [i for i in device if a <= i["ts"] < b]
        times = collections.Counter()
        labels = list(classify(step, layers, model != "31B"))
        for label, e in zip(labels, step):
            times[label] += e["dur"] / 1e6
        counts = collections.Counter(labels)
        if rows and rows[0][0] != counts:
            raise ValueError("Inconsistent operation counts")
        rows.append((counts, times, (b - a) / 1e6))
    total = statistics.mean(t.total() for _, t, _ in rows)
    interval = statistics.mean(d for _, _, d in rows)
    print(model, len(rows), round(total, 3), round(interval, 3))
    result = []
    for key, n in rows[0][0].items():
        ms = statistics.mean(t[key] for _, t, _ in rows)
        result.append(
            [
                model,
                key,
                n,
                round(ms, 5),
                round(ms / total * 100, 2),
                round(interval, 4),
            ]
        )
    return sorted(result, key=lambda r: -r[3])


def probe(model, eval_root, cache_len):
    from run import NativeRunner, Workloads

    runner = NativeRunner(str(model), "mars", 1, cache_len, graph=True)
    try:
        case = Workloads(eval_root).performance_case("text", runner.tokenizer)
        result = runner.run(case, 12, True, measure=True)
        if runner.execution.get("device_graph", {}).get("steps") != 11:
            raise RuntimeError(
                f"Expected 11 full graph replays, got {runner.execution}"
            )
        print(
            len(result["input_ids"]),
            result["token_ids"],
            runner.execution,
            result["metrics"]["tpot_ms_per_token"],
        )
    finally:
        runner.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    modes = p.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("probe")
    run.add_argument("model", type=Path)
    run.add_argument("--eval-root", type=Path, required=True)
    run.add_argument("--cache-len", type=int, required=True)
    report = modes.add_parser("report")
    report.add_argument("model", choices=["E2B", "E4B", "31B"])
    report.add_argument("trace", type=Path)
    report.add_argument("output", type=Path)
    args = p.parse_args()
    if args.mode == "probe":
        probe(args.model, args.eval_root, args.cache_len)
        raise SystemExit(0)
    rows = summarize(args.trace, args.model)
    with args.output.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "group",
                "calls_per_step",
                "mean_ms",
                "device_pct",
                "launch_interval_ms",
            ]
        )
        writer.writerows(rows)
