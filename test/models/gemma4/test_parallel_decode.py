"""Full Gemma 4 MoE decode regression on two accelerators."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

MODEL = Path(os.getenv("GEMMA4_26B_MODEL_DIR", "/data/models/gemma-4-26B-A4B-it"))
DEVICE = os.getenv("GEMMA4_DEVICE", "metax")
STEPS = 8


def _run_probe(ep):
    from infinilm.llm.llm import LLM, SamplingParams

    llm = LLM(
        model_path=str(MODEL),
        device=DEVICE,
        dtype="bfloat16",
        tensor_parallel_size=2,
        moe_ep_backend="local_allreduce" if ep else "disabled",
        moe_ep_size=2 if ep else 1,
        cache_type="static",
        max_batch_size=1,
        max_cache_len=256,
        enable_graph=False,
        enable_prefix_caching=False,
    )
    try:
        for enabled in ("0", "1"):
            os.environ["INFINILM_GEMMA4_DEVICE_DECODE"] = enabled
            print(f"BEGIN_MODE {enabled}", flush=True)
            answer = llm.chat(
                messages=[[{"role": "user", "content": "What is 13 + 29?"}]],
                sampling_params=SamplingParams(
                    max_tokens=STEPS, temperature=0.0, top_k=1, ignore_eos=True
                ),
                use_tqdm=False,
            )
            print(
                "GENERATED",
                json.dumps(list(answer[0].outputs[0].token_ids)),
                flush=True,
            )
    finally:
        llm.close()


@pytest.mark.parametrize("ep", [False, True], ids=["tp", "ep"])
def test_paired_reduction(ep):
    if (
        DEVICE not in ("mars", "metax")
        or not (MODEL / "model.safetensors.index.json").is_file()
    ):
        pytest.skip("requires the Gemma 4 26B MoE checkpoint on Mars or MetaX")
    from infinilm import _core

    if _core.get_device_count(DEVICE) < 2:
        pytest.skip("requires two accelerators")
    # A clean process is needed because the native trace switch is cached.
    proc = subprocess.run(
        [sys.executable, "-u", __file__, "ep" if ep else "tp"],
        env={**os.environ, "INFINILM_BENCH_TRACE": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout[-2000:]
    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))[
        "text_config"
    ]
    calls = {"0": Counter(), "1": Counter()}
    outputs = {}
    mode = None
    for line in proc.stdout.splitlines():
        if line.startswith("BEGIN_MODE "):
            mode = line.split()[1]
        elif line.startswith("GENERATED "):
            outputs[mode] = json.loads(line.partition(" ")[2])
        elif mode is not None and line.startswith("[INFINILM_BENCH_TRACE] "):
            event = json.loads(line.partition(" ")[2])
            if event["event"] == "allreduce" and event["phase"] == "decode":
                calls[mode][event["device"], event["bytes"]] += 1
    assert len(outputs["0"]) == STEPS and outputs["1"] == outputs["0"]
    _check_reductions(
        calls, config["hidden_size"], (STEPS - 1) * config["num_hidden_layers"]
    )


def _check_reductions(calls, hidden_size, expected):
    """Test both SDK contracts and preserve every unrelated collective."""
    baseline, paired = calls["0"], calls["1"]
    by_rank = {device for device, _ in baseline}
    assert len(by_rank) == 2
    shared_bytes = 2 * hidden_size
    # The expert reduction can be BF16 or FP32. Both ranks must use the same
    # format. Where the sizes coincide, require two independent baseline sums.
    for expert_bytes in (shared_bytes, 2 * shared_bytes):
        target = baseline.copy()
        for device in by_rank:
            target[device, shared_bytes] -= expected
            target[device, expert_bytes] -= expected
            target[device, 2 * expert_bytes] += expected
        if all(n >= 0 for n in target.values()) and paired == +target:
            return
    pytest.fail(f"Unexpected AllReduce sizes. Baseline {baseline}, paired {paired}")


@pytest.mark.parametrize("expert_bytes", [16, 32])
def test_reduction_trace_contract(expert_bytes):
    calls = {"0": Counter(), "1": Counter()}
    for rank in ("mars:0", "mars:1"):
        calls["0"][rank, 16] += 6  # Shared MLP and attention.
        calls["0"][rank, expert_bytes] += 3
        calls["1"][rank, 16] += 3
        calls["1"][rank, 2 * expert_bytes] += 3
    _check_reductions(calls, 8, 3)
    calls["1"]["mars:1", 16] += 1
    with pytest.raises(pytest.fail.Exception, match="Unexpected AllReduce"):
        _check_reductions(calls, 8, 3)


if __name__ == "__main__":
    _run_probe(sys.argv[1] == "ep")
