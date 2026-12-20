"""Paired Gemma 4 images must stay isolated and in prompt order."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("height,width", [(3, 6), (6, 3), (6, 9)])
def test_paired_attention_and_pooling_layout(height, width):
    # Match the native layout after RMSNorm and 2-D rotary embeddings.
    tokens, heads, dim, kernel = height * width, 3, 4, 3
    rng = np.random.default_rng(42)
    q, k, v = rng.standard_normal((3, heads, 2 * tokens, dim))

    def encode(q, k, v, count):
        shape = (heads * count, tokens, dim)
        scores = q.reshape(shape) @ k.reshape(shape).swapaxes(-1, -2)
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attention = (probs / probs.sum(axis=-1, keepdims=True)) @ v.reshape(shape)
        rows = attention.reshape(heads, count * tokens, dim).transpose(1, 0, 2)
        return rows.reshape(
            count * (height // kernel), kernel, width // kernel, kernel, heads * dim
        ).mean(axis=(1, 3))

    sequential = [
        encode(q[:, s], k[:, s], v[:, s], 1)
        for s in (slice(None, tokens), slice(tokens, None))
    ]
    paired = encode(q, k, v, 2)
    np.testing.assert_allclose(paired, np.concatenate(sequential), atol=1e-12)
    v[:, tokens:] += 10
    np.testing.assert_array_equal(encode(q, k, v, 2)[: height // kernel], sequential[0])


def _probe(model, tmp):
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/gemma4_eval"))
    from runners import NativeRunner

    images = {}
    for key, size, color in [
        ("a", (384, 384), "red"),
        ("b", (384, 384), "blue"),
        ("c", (576, 192), "green"),
    ]:
        image = tmp / f"{key}.png"
        Image.new("RGB", size, color).save(image)
        images[key] = {"type": "image_url", "image_url": {"url": str(image)}}

    runner = NativeRunner(model, os.environ.get("GEMMA4_DEVICE", "metax"), 1, 4096)
    try:
        for keys in ["a", "ab", "ba", "ac", "aba"]:
            content = [images[k] for k in keys]
            content.append({"type": "text", "text": "Name the colors in image order."})
            case = SimpleNamespace(
                messages=lambda: [{"role": "user", "content": content}]
            )
            results = []
            for enabled in ("0", "1"):
                os.environ["INFINILM_GEMMA4_VISION_BATCH"] = enabled
                print(f"VISION_CASE {keys}{enabled}", file=sys.stderr, flush=True)
                results.append(runner.run(case, 1, True, capture_logits=True))
            base, paired = results
            assert base["input_ids"] == paired["input_ids"]
            assert base["token_ids"] == paired["token_ids"]
            a, b = (item["logits"][0] for item in results)
            error = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12))
            print(
                f"{keys}: first token {base['token_ids']}, relative L2 {error:.6g}",
                flush=True,
            )
            if keys in ("a", "ac"):
                np.testing.assert_array_equal(a, b)
            else:
                # Regression tolerance for BF16 projections with different GEMM row counts.
                assert error < 0.02
    finally:
        runner.close()


def _model_path():
    return Path(
        os.getenv("GEMMA4_VISION_MODEL_DIR")
        or os.getenv("GEMMA4_26B_MODEL_DIR")
        or "/data/models/gemma-4-26B-A4B-it"
    )


def test_image_resize_matches_eager_reference():
    model = _model_path()
    if not (model / "processor_config.json").is_file():
        pytest.skip(f"Gemma 4 processor unavailable at {model}")

    import torch
    from infinilm.processors.gemma4_processor import Gemma4Processor
    from PIL import Image
    from transformers.models.gemma4.image_processing_pil_gemma4 import (
        Gemma4ImageProcessorPil,
    )

    # Solid colors hide differences between the PIL and torchvision resizers.
    rng = np.random.default_rng(42)
    image = Image.fromarray(rng.integers(0, 256, (379, 641, 3), dtype=np.uint8))
    expected = Gemma4ImageProcessorPil.from_pretrained(model, local_files_only=True)
    actual = Gemma4Processor(str(model)).processor.image_processor
    ref = expected(images=[image], return_tensors="pt")
    got = actual(images=[image], return_tensors="pt")
    for key in ("image_position_ids", "pixel_values"):
        assert torch.equal(got[key], ref[key]), key


def test_native_paired_vision(tmp_path):
    model = _model_path()
    if not (model / "config.json").exists() or not any(model.glob("*.safetensors")):
        pytest.skip(f"Gemma 4 weights unavailable at {model}")
    # The provider caches its trace setting. Start a clean process to count
    # real invocations and catch silent fallback to two independent forwards.
    probe = subprocess.run(
        [sys.executable, __file__, str(model), str(tmp_path)],
        env={**os.environ, "INFINI_OPS_TRACE_CALLS": "1"},
        text=True,
        capture_output=True,
        check=False,
    )
    print(probe.stdout)
    assert probe.returncode == 0, probe.stderr[-3000:]
    counts = Counter()
    case = None
    for line in probe.stderr.splitlines():
        if line.startswith("VISION_CASE "):
            case = line.split()[1]
        elif case and line.startswith("[INFINI_OPS_TRACE_CALLS] "):
            op = json.loads(line.split(" ", 1)[1])
            assert op["device_type"] != "cpu"
            if op["operator_name"] == "RotaryEmbedding":
                counts[case] += 1
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    vision = config["vision_config"]
    layers = vision["num_hidden_layers"]
    # Each layer applies the 2-D rotary embedding once per axis.
    calls_per_layer = 2
    for keys in ("a", "ab", "ba", "ac", "aba"):
        assert counts[keys + "1"] > 0
        expected_saving = 0 if keys in ("a", "ac") else calls_per_layer * layers
        assert counts[keys + "0"] - counts[keys + "1"] == expected_saving


if __name__ == "__main__":
    _probe(Path(sys.argv[1]), Path(sys.argv[2]))
