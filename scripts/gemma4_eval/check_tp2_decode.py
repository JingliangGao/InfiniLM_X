"""Check Gemma 4 26B-A4B single-request TP2 decode collectives in an isolated trace."""

import argparse
import json
from collections import Counter
from pathlib import Path


def check(lines):
    active, steps = {}, Counter()
    expected = Counter({2816 * 2: 30, 2816 * 4: 30})
    for line in lines:
        prefix = "[INFINILM_BENCH_TRACE] "
        if not line.startswith(prefix):
            continue
        row = json.loads(line[len(prefix) :])
        if row["phase"] != "decode":
            continue
        rank, event = row["device"], row["event"]
        if event == "begin":
            if rank in active:
                raise ValueError(f"Nested decode scope on {rank}")
            active[rank] = Counter()
        elif event == "allreduce":
            if rank not in active:
                raise ValueError(f"AllReduce outside decode scope on {rank}")
            active[rank][row["bytes"]] += 1
        elif event == "end":
            counts = active.pop(rank, None)
            if counts != expected:
                raise ValueError(
                    f"{rank} decode {steps[rank]} expected {expected}, got {counts}"
                )
            steps[rank] += 1
    if (
        active
        or set(steps) != {"metax:0", "metax:1"}
        or steps["metax:0"] != steps["metax:1"]
    ):
        raise ValueError(f"Missing or unbalanced TP2 scopes {steps}")
    return dict(steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    with args.trace.open(encoding="utf-8") as lines:
        print(json.dumps(check(lines)))
