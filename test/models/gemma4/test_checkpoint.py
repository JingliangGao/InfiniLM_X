import json
import os
from pathlib import Path

import pytest
from infinilm.modeling_utils import _remap_gemma4
from safetensors import safe_open

CANDIDATE_MODELS = [
    "/data/models/gemma-4-E2B-it",
    "/data/models/gemma-4-E4B-it",
    "/data/models/gemma-4-31B-it",
    "/data/models/gemma-4-26B-A4B-it",
]


def _available_models():
    return [p for p in CANDIDATE_MODELS if os.path.isdir(p)]


def _collect_safetensor_keys(model_dir: str) -> dict[str, tuple[int, ...]]:
    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    files = []
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        files = sorted({root / fname for fname in weight_map.values()})
    elif single_path.is_file():
        files = [single_path]
    else:
        pytest.skip(f"No safetensors weights found in {model_dir}")

    shapes: dict[str, tuple[int, ...]] = {}
    for fpath in files:
        if not fpath.is_file():
            pytest.skip(f"Weight shard missing (download incomplete?): {fpath}")
        with safe_open(str(fpath), framework="pt", device="cpu") as f:
            for k in f.keys():
                shapes[k] = tuple(f.get_slice(k).get_shape())
    return shapes


@pytest.mark.parametrize("model_dir", CANDIDATE_MODELS)
def test_gemma4_checkpoint_layout(model_dir: str):
    if not os.path.isdir(model_dir):
        pytest.skip(f"Model directory not present: {model_dir}")

    cfg_path = Path(model_dir) / "config.json"
    assert cfg_path.is_file(), f"Missing config.json in {model_dir}"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg.get("model_type") == "gemma4"

    shapes = _collect_safetensor_keys(model_dir)
    text_cfg = cfg["text_config"]
    num_layers = int(text_cfg["num_hidden_layers"])
    num_kv_shared = int(text_cfg.get("num_kv_shared_layers", 0) or 0)
    first_shared = num_layers - num_kv_shared
    hidden_size = int(text_cfg["hidden_size"])
    inter_size = int(text_cfg["intermediate_size"])
    ple_size = int(text_cfg.get("hidden_size_per_layer_input", 0) or 0)
    double_wide = bool(text_cfg.get("use_double_wide_mlp", False))
    enable_moe = bool(text_cfg.get("enable_moe_block", False))

    assert "model.language_model.embed_tokens.weight" in shapes
    assert "model.language_model.norm.weight" in shapes

    if ple_size > 0:
        assert "model.language_model.embed_tokens_per_layer.weight" in shapes
        assert "model.language_model.per_layer_model_projection.weight" in shapes
        assert "model.language_model.per_layer_projection_norm.weight" in shapes
    else:
        assert "model.language_model.embed_tokens_per_layer.weight" not in shapes

    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        assert f"{prefix}.input_layernorm.weight" in shapes
        assert f"{prefix}.self_attn.q_proj.weight" in shapes
        assert f"{prefix}.self_attn.o_proj.weight" in shapes
        assert f"{prefix}.layer_scalar" in shapes

        is_shared = num_kv_shared > 0 and i >= first_shared
        if not is_shared:
            assert f"{prefix}.self_attn.k_proj.weight" in shapes

        expected_inter = inter_size * (2 if (double_wide and is_shared) else 1)
        assert shapes[f"{prefix}.mlp.gate_proj.weight"] == (expected_inter, hidden_size)
        assert shapes[f"{prefix}.mlp.down_proj.weight"] == (hidden_size, expected_inter)

        if enable_moe:
            num_experts = int(text_cfg["num_experts"])
            moe_inter = int(text_cfg["moe_intermediate_size"])
            assert shapes[f"{prefix}.router.proj.weight"] == (num_experts, hidden_size)
            assert shapes[f"{prefix}.router.scale"] == (hidden_size,)
            assert shapes[f"{prefix}.router.per_expert_scale"] == (num_experts,)
            assert shapes[f"{prefix}.experts.gate_up_proj"] == (
                num_experts,
                2 * moe_inter,
                hidden_size,
            )
            assert shapes[f"{prefix}.experts.down_proj"] == (
                num_experts,
                hidden_size,
                moe_inter,
            )
            assert f"{prefix}.post_feedforward_layernorm_1.weight" in shapes
            assert f"{prefix}.pre_feedforward_layernorm_2.weight" in shapes
            assert f"{prefix}.post_feedforward_layernorm_2.weight" in shapes

    if "vision_config" in cfg and cfg["vision_config"]:
        v_layers = int(cfg["vision_config"]["num_hidden_layers"])
        assert "model.embed_vision.embedding_projection.weight" in shapes
        assert (
            f"model.vision_tower.encoder.layers.{v_layers - 1}.input_layernorm.weight"
            in shapes
        )

    if "audio_config" in cfg and cfg["audio_config"]:
        a_layers = int(cfg["audio_config"]["num_hidden_layers"])
        assert "model.embed_audio.embedding_projection.weight" in shapes
        assert f"model.audio_tower.layers.{a_layers - 1}.norm_out.weight" in shapes

    remapped = _remap_gemma4(shapes, cfg, defer_tie=True)
    for i in range(first_shared, num_layers):
        assert (
            f"model.language_model.layers.{i}.self_attn.k_proj.weight" not in remapped
        )
        assert (
            f"model.language_model.layers.{i}.self_attn.v_proj.weight" not in remapped
        )


def test_gemma4_checkpoint_remap_offline():
    import torch

    sample = {
        "model.language_model.embed_tokens.weight": torch.zeros((8, 4)),
        "model.language_model.layers.0.self_attn.k_proj.weight": torch.zeros((4, 4)),
        "model.language_model.layers.1.self_attn.k_proj.weight": torch.zeros((4, 4)),
        "model.language_model.layers.1.self_attn.v_proj.weight": torch.zeros((4, 4)),
        "model.language_model.layers.1.layer_scalar": torch.tensor(1.0),
    }
    cfg = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {"num_hidden_layers": 2, "num_kv_shared_layers": 1},
    }
    remapped = _remap_gemma4(sample, cfg, defer_tie=False)
    assert "model.language_model.layers.0.self_attn.k_proj.weight" in remapped
    assert "model.language_model.layers.1.self_attn.k_proj.weight" not in remapped
    assert "model.language_model.layers.1.self_attn.v_proj.weight" not in remapped
    assert tuple(remapped["model.language_model.layers.1.layer_scalar"].shape) == (1,)
    assert "lm_head.weight" in remapped


def test_at_least_one_gemma4_checkpoint_present():
    if not _available_models():
        pytest.skip("No local Gemma 4 checkpoints available")
