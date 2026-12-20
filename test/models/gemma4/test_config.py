"""Configuration, processor, and weight-remapper tests for Gemma 4."""

import json
import os
from pathlib import Path

import pytest
from infinilm.modeling_utils import _WEIGHT_REMAPPER, _remap_gemma4
from infinilm.processors import AutoInfinilmProcessor

DEFAULT_E2B_DIR = "/data/models/gemma-4-E2B-it"


def _e2b_model_dir():
    return Path(os.environ.get("GEMMA4_E2B_MODEL_DIR", DEFAULT_E2B_DIR))


def test_gemma4_remapper_registered():
    import torch

    assert _WEIGHT_REMAPPER.get("gemma4") is _remap_gemma4
    sample = {
        "model.language_model.embed_tokens.weight": "emb",
        "model.language_model.layers.0.self_attn.k_proj.weight": "k0",
        "model.language_model.layers.15.self_attn.k_proj.weight": "k15",
        "model.language_model.layers.15.self_attn.v_proj.weight": "v15",
        "model.language_model.layers.15.self_attn.k_norm.weight": "kn15",
        "model.vision_tower.patch_embedder.input_proj.weight": "vis",
        "model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min": torch.tensor(
            -1.0
        ),
        "model.audio_tower.output_proj.weight": "aud",
    }
    cfg_no_vis = {
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "text_config": {"num_hidden_layers": 35, "num_kv_shared_layers": 20},
    }
    remapped = _remap_gemma4(sample, cfg_no_vis, defer_tie=False)
    assert "model.language_model.embed_tokens.weight" in remapped
    assert "model.language_model.layers.0.self_attn.k_proj.weight" in remapped
    assert remapped["lm_head.weight"] == "emb"
    assert "model.language_model.layers.15.self_attn.k_proj.weight" not in remapped
    assert "model.language_model.layers.15.self_attn.v_proj.weight" not in remapped
    assert "model.language_model.layers.15.self_attn.k_norm.weight" not in remapped
    assert "model.vision_tower.patch_embedder.input_proj.weight" not in remapped
    assert "model.audio_tower.output_proj.weight" not in remapped

    cfg_vis = {
        **cfg_no_vis,
        "vision_config": {"hidden_size": 768},
    }
    remapped_vis = _remap_gemma4(sample, cfg_vis, defer_tie=False)
    assert remapped_vis["model.vision_tower.patch_embedder.input_proj.weight"] == "vis"
    assert tuple(
        remapped_vis[
            "model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min"
        ].shape
    ) == (1,)
    assert "model.audio_tower.output_proj.weight" not in remapped_vis

    cfg_aud = {
        **cfg_vis,
        "audio_config": {"hidden_size": 1024},
    }
    remapped_aud = _remap_gemma4(sample, cfg_aud, defer_tie=False)
    assert remapped_aud["model.audio_tower.output_proj.weight"] == "aud"


def test_audio_checkpoint_reports_unavailable_processor(monkeypatch, tmp_path):
    from infinilm.processors import gemma4_processor as module

    def missing(*args, **kwargs):
        raise OSError("no processor files")

    (tmp_path / "config.json").write_text('{"audio_config": {}}')
    monkeypatch.setattr(module.AutoProcessor, "from_pretrained", missing)
    monkeypatch.setattr(
        module.AutoTokenizer, "from_pretrained", lambda *a, **k: object()
    )
    proc = module.Gemma4Processor(str(tmp_path))
    assert proc.supports_audio
    with pytest.raises(RuntimeError, match="AutoProcessor"):
        proc("Listen", audios=["clip.wav"])


def test_gemma4_e2b_config_and_processor():
    model_dir = _e2b_model_dir()
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        pytest.skip(f"Gemma 4 E2B config not found at {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_type"] == "gemma4"
    text_cfg = cfg["text_config"]
    assert text_cfg["num_hidden_layers"] == 35
    assert text_cfg["hidden_size"] == 1536
    assert text_cfg["head_dim"] == 256
    assert text_cfg["global_head_dim"] == 512
    assert text_cfg["num_kv_shared_layers"] == 20
    assert text_cfg["hidden_size_per_layer_input"] == 256

    proc = AutoInfinilmProcessor.from_pretrained(str(model_dir))
    assert proc.supports_audio
    rendered = proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
        add_generation_prompt=True,
        tokenize=False,
    )
    encoded = proc(rendered)
    assert encoded["input_ids"][0] == 2


def test_gemma4_26b_moe_config_fields():
    model_dir = Path(
        os.environ.get("GEMMA4_26B_MODEL_DIR", "/data/models/gemma-4-26B-A4B-it")
    )
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        pytest.skip(f"Gemma 4 26B-A4B config not found at {cfg_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["model_type"] == "gemma4"
    text_cfg = cfg["text_config"]
    assert text_cfg["enable_moe_block"] is True
    assert text_cfg["num_experts"] == 128
    assert text_cfg["top_k_experts"] == 8
    assert text_cfg["moe_intermediate_size"] == 704
    assert text_cfg["attention_k_eq_v"] is True
    assert text_cfg["num_global_key_value_heads"] == 2
    assert cfg["vision_config"]["standardize"] is True
    assert cfg["vision_config"]["use_clipped_linears"] is False
