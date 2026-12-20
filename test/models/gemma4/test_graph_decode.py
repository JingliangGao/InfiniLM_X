"""Real-device Gemma 4 static decode regression, including a sliding-window crossing."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


def _graph_model():
    default = os.getenv("GEMMA4_E2B_MODEL_DIR", "/data/models/gemma-4-E2B-it")
    return Path(os.getenv("GEMMA4_GRAPH_MODEL_DIR", default))


def test_graph_decode_matches_eager(monkeypatch):
    model = _graph_model()
    if not (model / "config.json").exists():
        pytest.skip(f"Gemma 4 weights unavailable at {model}")
    if os.getenv("GEMMA4_DEVICE", "metax") not in ("metax", "mars"):
        pytest.skip("Requires a Mars or MetaX provider")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts" / "gemma4_eval")
    )
    from runners import NativeRunner
    from workloads import Case

    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    window = config.get("text_config", config)["sliding_window"]
    cache_len = int(os.getenv("GEMMA4_GRAPH_CACHE_LEN", "2048"))
    prompts = [
        "Count from one to ten.",
        " hello" * (window - 16),
        "What is the capital of France?",
    ]
    cases = [Case(str(i), "text", p) for i, p in enumerate(prompts)]

    def run(graph):
        runner = NativeRunner(
            model, os.getenv("GEMMA4_DEVICE", "metax"), 1, cache_len, graph=graph
        )
        try:
            outputs = [
                runner.run(case, 16, True, capture_logits=True) for case in cases
            ]
            if graph:
                modes = runner.execution
                assert modes["eager"]["steps"] == len(cases)
                assert sum(
                    modes.get(k, {}).get("steps", 0)
                    for k in ("device_graph", "mixed_graph")
                ) == 15 * len(cases), modes
            return outputs
        finally:
            runner.close()

    expected = run(False)
    monkeypatch.setenv("INFINILM_REQUIRE_DEVICE_GRAPH", "1")
    actual = run(True)
    n = len(expected[1]["input_ids"])
    assert n < window < n + 15
    for case, ref, out in zip(cases, expected, actual):
        assert len(out["token_ids"]) == len(ref["token_ids"]) == 16
        assert ref["input_ids"] == out["input_ids"]
        assert ref["token_ids"] == out["token_ids"], case.id
        for step, (lhs, rhs) in enumerate(zip(ref["logits"], out["logits"])):
            assert np.isfinite(rhs).all()
            np.testing.assert_array_equal(
                lhs, rhs, err_msg=f"case {case.id}, step {step}"
            )


def test_graph_capacity_recovery(monkeypatch):
    """Exercise both sides of the static cache limit on one live engine."""
    model = _graph_model()
    if not (model / "config.json").exists():
        pytest.skip(f"Gemma 4 weights unavailable at {model}")
    device = os.getenv("GEMMA4_DEVICE", "metax")
    if device not in ("mars", "metax"):
        pytest.skip("Requires a Mars or MetaX provider")
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[3] / "scripts" / "gemma4_eval")
    )
    from runners import NativeRunner
    from workloads import Case

    monkeypatch.setenv("INFINILM_REQUIRE_DEVICE_GRAPH", "1")
    capacity = int(os.getenv("GEMMA4_GRAPH_CACHE_LEN", "4096"))
    runner = NativeRunner(model, device, 1, capacity, graph=True)
    try:
        short = Case("short", "text", " hello" * 16)
        ref = runner.run(short, 8, True, capture_logits=True)
        overhead = len(ref["input_ids"]) - 16

        def at_length(n, count):
            case = Case(str(n), "text", " hello" * (n - overhead))
            result = runner.run(case, count, True)
            assert len(result["input_ids"]) == n
            return result["token_ids"]

        # The final emitted token need not occupy a KV slot. An exactly
        # full prefill can emit one token but cannot decode another one.
        assert len(at_length(capacity, 2)) == 1
        assert not at_length(capacity + 1, 2)
        assert len(at_length(capacity - 1, 3)) == 2
        for _ in range(2):
            out = runner.run(short, 8, True, capture_logits=True)
            assert out["token_ids"] == ref["token_ids"]
            np.testing.assert_array_equal(out["logits"], ref["logits"])
        # Exercise a long generation without overflowing shortened 31B caches.
        # Use a distinct prompt with a known length near the capacity limit.
        long_case = Case("long", "text", " hello" * 32)
        long_count = min(2049, capacity - (32 + overhead) + 1)
        assert long_count > 1, "cache is too small to exercise graph decode"
        first = runner.run(long_case, long_count, True)
        reset = runner.run(short, 8, True, capture_logits=True)
        np.testing.assert_array_equal(reset["logits"], ref["logits"])
        second = runner.run(long_case, long_count, True)
        assert len(first["token_ids"]) == long_count
        assert first["token_ids"] == second["token_ids"]
        assert runner.execution["eager"]["steps"] == 8
        assert sum(
            runner.execution.get(k, {}).get("steps", 0)
            for k in ("device_graph", "mixed_graph")
        ) == 29 + 2 * (long_count - 1), runner.execution
    finally:
        runner.close()
