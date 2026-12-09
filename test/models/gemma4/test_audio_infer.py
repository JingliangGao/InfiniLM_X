"""Audio encoder and audio+text inference tests for Gemma 4."""

import json
import os
from pathlib import Path

import pytest
from infinilm.llm.llm import LLM, SamplingParams

DEFAULT_E2B_DIR = "/data/models/gemma-4-E2B-it"
DEFAULT_MANIFEST = "/data/eval_gemma4/assets/media_manifest.json"


def _model_dir():
    return Path(os.environ.get("GEMMA4_E2B_MODEL_DIR", DEFAULT_E2B_DIR))


def _manifest_path():
    return Path(os.environ.get("GEMMA4_MEDIA_MANIFEST", DEFAULT_MANIFEST))


def test_gemma4_e2b_fixed_2_audios():
    model_dir = _model_dir()
    manifest_path = _manifest_path()
    if not (model_dir / "model.safetensors").exists() or not manifest_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed media_manifest.json not available")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audios = manifest.get("audios", [])
    if not audios:
        pytest.skip("No audio entries in media_manifest.json")
    eval_root = manifest_path.parent.parent

    llm = LLM(
        model_path=str(model_dir),
        device="metax",
        cache_type="static",
        max_batch_size=1,
        max_cache_len=4096,
        max_tokens=128,
        temperature=0.0,
        top_k=1,
    )
    try:
        expected_any = {
            "audio-001": ["师傅", "高老庄", "老猪", "包子", "猴哥"],
            "audio-002": [
                "klaus",
                "privilege",
                "forum",
                "business",
                "荣誉",
                "荣幸",
                "论坛",
            ],
        }
        for item in audios:
            aud_file = str((eval_root / item["path"]).resolve())
            outputs = llm.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio_url", "audio_url": {"url": aud_file}},
                                {"type": "text", "text": item["prompt"]},
                            ],
                        }
                    ]
                ],
                sampling_params=SamplingParams(
                    max_tokens=128, temperature=0.0, top_k=1
                ),
                use_tqdm=False,
            )
            resp = outputs[0].outputs[0].text.strip()
            assert resp, f"Empty output for {item['id']}"
            keywords = expected_any.get(item["id"], [])
            if keywords:
                assert any(k in resp.lower() for k in keywords), (
                    f"{item['id']} response {resp!r} missing expected keywords {keywords}"
                )
    finally:
        llm.close()
