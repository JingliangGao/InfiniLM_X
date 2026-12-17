"""MoE configuration, checkpoint remap, and 26B-A4B inference tests for Gemma 4."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from infinilm.llm.llm import LLM, SamplingParams
from infinilm.modeling_utils import _remap_gemma4

DEFAULT_26B_DIR = "/data/models/gemma-4-26B-A4B-it"
DEFAULT_MANIFEST = "/data/eval_gemma4/assets/media_manifest.json"


def _model_dir() -> Path:
    return Path(os.environ.get("GEMMA4_26B_MODEL_DIR", DEFAULT_26B_DIR))


def test_gemma4_moe_checkpoint_remap():
    import torch

    sample = {
        "model.language_model.embed_tokens.weight": torch.zeros((4, 8)),
        "model.language_model.layers.0.router.proj.weight": torch.zeros((128, 8)),
        "model.language_model.layers.0.router.scale": torch.ones((8,)),
        "model.language_model.layers.0.router.per_expert_scale": torch.ones((128,)),
        "model.language_model.layers.0.experts.gate_up_proj": torch.zeros((128, 16, 8)),
        "model.language_model.layers.0.experts.down_proj": torch.zeros((128, 8, 8)),
        "model.vision_tower.patch_embedder.input_proj.weight": torch.zeros((8, 8)),
        "model.audio_tower.output_proj.weight": torch.zeros((8, 8)),
    }
    cfg = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {
            "num_hidden_layers": 30,
            "num_kv_shared_layers": 0,
            "enable_moe_block": True,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "hidden_size_per_layer_input": 0,
        },
        "vision_config": {"hidden_size": 1152},
    }
    remapped = _remap_gemma4(sample, cfg, defer_tie=False)
    for key in (
        "model.language_model.layers.0.router.proj.weight",
        "model.language_model.layers.0.router.scale",
        "model.language_model.layers.0.router.per_expert_scale",
        "model.language_model.layers.0.experts.gate_up_proj",
        "model.language_model.layers.0.experts.down_proj",
        "model.vision_tower.patch_embedder.input_proj.weight",
        "lm_head.weight",
    ):
        assert key in remapped, f"Missing expected MoE key after remap: {key}"
    assert "model.audio_tower.output_proj.weight" not in remapped


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("tokens", [1, 17])
def test_gemma4_moe_tp_projection_pairing(tp_size, tokens):
    import torch
    import torch.nn.functional as F

    # Compare a complete expert MLP with the sum of its rank-local outputs.
    rng = torch.Generator().manual_seed(42)
    e, h, width = 3, 16, 24
    gu_key = "model.language_model.layers.0.experts.gate_up_proj"
    down_key = "model.language_model.layers.0.experts.down_proj"
    packed = torch.randn(e, 2 * width, h, generator=rng, dtype=torch.float64)
    down = torch.randn(e, h, width, generator=rng, dtype=torch.float64)
    x = torch.randn(e, tokens, h, generator=rng, dtype=torch.float64)
    weights = {gu_key: packed, down_key: down}
    assert _remap_gemma4(weights)[gu_key] is packed
    mapped = _remap_gemma4(weights, tp_size=tp_size)
    assert mapped[gu_key].shape == (e, 2, width, h)
    assert mapped[gu_key].data_ptr() == packed.data_ptr()
    assert mapped[down_key] is down

    def project(gu, d):
        gate, up = (x @ gu.transpose(-2, -1)).chunk(2, dim=-1)
        return (F.gelu(gate, approximate="tanh") * up) @ d.transpose(-2, -1)

    partials = [
        project(gu.contiguous().flatten(1, 2), d)
        for gu, d in zip(
            mapped[gu_key].chunk(tp_size, dim=2),
            mapped[down_key].chunk(tp_size, dim=2),
        )
    ]
    torch.testing.assert_close(sum(partials), project(packed, down))


def test_gemma4_moe_tp_native_checkpoint_view():
    import numpy as np
    from infinilm import _core

    key = "model.language_model.layers.0.experts.gate_up_proj"
    source = _core.from_numpy(np.arange(2 * 16 * 4, dtype=np.float32).reshape(2, 16, 4))
    view = _remap_gemma4({key: source}, tp_size=2)[key]
    assert tuple(view.shape) == (2, 2, 8, 4)
    assert view.data_ptr() == source.data_ptr()
    with pytest.raises(ValueError, match="TP=3"):
        _remap_gemma4({key: source}, tp_size=3)


def test_gemma4_26b_moe_config_contract():
    model_dir = _model_dir()
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        pytest.skip(f"Gemma 4 26B-A4B config not found at {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_type"] == "gemma4"
    assert not cfg.get("audio_config")
    assert cfg.get("vision_config")
    text_cfg = cfg["text_config"]
    assert text_cfg["enable_moe_block"] is True
    assert text_cfg["num_experts"] == 128
    assert text_cfg["top_k_experts"] == 8
    assert text_cfg["moe_intermediate_size"] > 0
    assert text_cfg.get("hidden_size_per_layer_input", 0) == 0


@pytest.mark.parametrize(
    "tp_size,ep", [(1, False), (2, False), (2, True)], ids=["tp1", "tp2", "ep2"]
)
def test_gemma4_26b_moe_text_vision_and_zero_cpu_fallback(tp_size, ep):
    model_dir = _model_dir()
    manifest_path = Path(os.environ.get("GEMMA4_MEDIA_MANIFEST", DEFAULT_MANIFEST))
    if (
        not (model_dir / "model.safetensors.index.json").exists()
        or not (model_dir / "model-00001-of-00002.safetensors").exists()
    ):
        pytest.skip(f"Gemma 4 26B-A4B weights not found at {model_dir}")

    from infinilm import _core

    device = os.environ.get("GEMMA4_TEST_DEVICE", "metax")
    if device not in {"metax", "mars"}:
        raise ValueError("GEMMA4_TEST_DEVICE must be metax or mars")
    if ep and (device != "metax" or os.environ.get("GEMMA4_TEST_EP") != "1"):
        pytest.skip("Set GEMMA4_TEST_EP=1 with the MetaX expert_map operator build")
    backend = "local_allreduce" if ep else "disabled"
    ep_size = tp_size if ep else 1
    if _core.get_device_count(device) < tp_size:
        pytest.skip(f"Gemma4 TP={tp_size} requires {tp_size} {device} devices")

    llm = LLM(
        model_path=str(model_dir),
        device=device,
        tensor_parallel_size=tp_size,
        moe_ep_backend=backend,
        moe_ep_size=ep_size,
        cache_type="static",
        max_batch_size=1,
        max_cache_len=4096,
        max_tokens=64,
        temperature=0.0,
        top_k=1,
    )
    try:
        if ep:
            # Check the actual per-rank banks in every layer, without reading
            # device data. A silently disabled EP backend would have 128 x 352.
            states = llm.engine.model_runner.model_engine.state_dict()
            assert len(states) == tp_size
            for state in states:
                for layer in range(30):
                    prefix = f"model.language_model.layers.{layer}.experts."
                    assert tuple(state[prefix + "gate_up_proj"].shape) == (
                        64,
                        2,
                        704,
                        2816,
                    )
                    assert tuple(state[prefix + "down_proj"].shape) == (64, 2816, 704)
            del states, state
        out_text = llm.chat(
            messages=[
                [
                    {
                        "role": "user",
                        "content": "What is the capital of France? Answer in one word.",
                    }
                ]
            ],
            sampling_params=SamplingParams(max_tokens=16, temperature=0.0, top_k=1),
            use_tqdm=False,
        )
        ans = out_text[0].outputs[0].text.strip()
        assert ans == "Paris", f"Expected exact 'Paris', got {ans!r}"

        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            img_item = manifest["images"][0]
            img_file = str((manifest_path.parent.parent / img_item["path"]).resolve())
            out_vis = llm.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": img_file}},
                                {
                                    "type": "text",
                                    "text": "What creature is shown in this image? Answer briefly.",
                                },
                            ],
                        }
                    ]
                ],
                sampling_params=SamplingParams(max_tokens=48, temperature=0.0, top_k=1),
                use_tqdm=False,
            )
            vis_ans = out_vis[0].outputs[0].text.strip()
            assert "pikachu" in vis_ans.lower(), (
                f"Unexpected 26B-A4B vision output: {vis_ans!r}"
            )
    finally:
        llm.close()

    # Trace a fresh process to audit the device of dispatched operators.
    env = os.environ.copy()
    env["INFINI_OPS_TRACE_CALLS"] = "1"
    probe = f"""
import json
from infinilm.llm.llm import LLM, SamplingParams
llm = LLM(model_path={str(model_dir)!r}, device={device!r}, tensor_parallel_size={tp_size}, moe_ep_backend={backend!r}, moe_ep_size={ep_size}, cache_type="static", max_batch_size=1, max_cache_len=256, max_tokens=8, temperature=0.0, top_k=1)
try:
    out = llm.chat(messages=[[{{"role": "user", "content": "1 + 1 ="}}]], sampling_params=SamplingParams(max_tokens=4, temperature=0.0, top_k=1), use_tqdm=False)
    print("PROBE_TEXT:", repr(out[0].outputs[0].text.strip()))
finally:
    llm.close()
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    devs = {
        json.loads(line[len("[INFINI_OPS_TRACE_CALLS] ") :])["device_type"]
        for line in proc.stderr.splitlines()
        if line.startswith("[INFINI_OPS_TRACE_CALLS] ")
    }
    assert devs == {device}, f"Unexpected execution devices for 26B-A4B MoE: {devs}"
