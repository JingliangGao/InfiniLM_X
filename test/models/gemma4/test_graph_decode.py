"""Real-device Gemma 4 static decode regression, including a sliding-window crossing."""

import json
import os
from pathlib import Path

import numpy as np
import pytest


def test_graph_decode_matches_eager(monkeypatch):
    default = os.getenv("GEMMA4_E2B_MODEL_DIR", "/data/models/gemma-4-E2B-it")
    model = Path(os.getenv("GEMMA4_GRAPH_MODEL_DIR", default))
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
