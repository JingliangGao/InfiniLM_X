"""Vision encoder and image+text inference tests for Gemma 4."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from infinilm.llm.llm import LLM, SamplingParams

DEVICE = os.environ.get("GEMMA4_DEVICE", "metax")
DEFAULT_E2B_DIR = "/data/models/gemma-4-E2B-it"
DEFAULT_MANIFEST = "/data/eval_gemma4/assets/media_manifest.json"


def _model_dir():
    return Path(os.environ.get("GEMMA4_E2B_MODEL_DIR", DEFAULT_E2B_DIR))


def _manifest_path():
    return Path(os.environ.get("GEMMA4_MEDIA_MANIFEST", DEFAULT_MANIFEST))


def test_gemma4_e2b_fixed_3_images():
    model_dir = _model_dir()
    manifest_path = _manifest_path()
    if not (model_dir / "model.safetensors").exists() or not manifest_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed media_manifest.json not available")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = manifest["images"]
    eval_root = manifest_path.parent.parent

    llm = LLM(
        model_path=str(model_dir),
        device=DEVICE,
        cache_type="static",
        max_batch_size=1,
        max_cache_len=4096,
        max_tokens=128,
        temperature=0.0,
        top_k=1,
    )
    try:
        expected_any = {
            "image-001": ["皮卡丘", "pikachu", "黄色", "宝可梦"],
            "image-002": ["道路", "公路", "汽车", "城市"],
            "image-003": ["壁画", "岩画", "鸟", "化石", "雕刻"],
        }
        for item in images:
            img_file = str((eval_root / item["path"]).resolve())
            outputs = llm.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": img_file}},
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
            keywords = expected_any[item["id"]]
            assert any(k in resp.lower() for k in keywords), (
                f"{item['id']} response {resp!r} missing expected concepts {keywords}"
            )
    finally:
        llm.close()


def test_gemma4_e2b_multi_image_no_crash():
    model_dir = _model_dir()
    manifest_path = _manifest_path()
    if not (model_dir / "model.safetensors").exists() or not manifest_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed media_manifest.json not available")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eval_root = manifest_path.parent.parent
    img1 = str((eval_root / manifest["images"][0]["path"]).resolve())
    img2 = str((eval_root / manifest["images"][1]["path"]).resolve())

    llm = LLM(
        model_path=str(model_dir),
        device=DEVICE,
        cache_type="static",
        max_batch_size=1,
        max_cache_len=4096,
        max_tokens=64,
        temperature=0.0,
        top_k=1,
    )
    try:
        outputs = llm.chat(
            messages=[
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": img1}},
                            {"type": "image_url", "image_url": {"url": img2}},
                            {
                                "type": "text",
                                "text": "分别用一句话概括这两张图片的内容。",
                            },
                        ],
                    }
                ]
            ],
            sampling_params=SamplingParams(max_tokens=64, temperature=0.0, top_k=1),
            use_tqdm=False,
        )
        resp = outputs[0].outputs[0].text.strip()
        assert len(resp) > 0
    finally:
        llm.close()


def test_gemma4_e2b_image_zero_cpu_fallback():
    model_dir = _model_dir()
    manifest_path = _manifest_path()
    if not (model_dir / "model.safetensors").exists() or not manifest_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed media_manifest.json not available")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    img_item = manifest["images"][0]
    img_file = str((manifest_path.parent.parent / img_item["path"]).resolve())

    env = os.environ.copy()
    env["INFINI_OPS_TRACE_CALLS"] = "1"
    probe = f"""
from infinilm.llm.llm import LLM, SamplingParams
llm = LLM(model_path={str(model_dir)!r}, device={DEVICE!r}, cache_type="static", max_batch_size=1, max_cache_len=1024, max_tokens=8, temperature=0.0, top_k=1)
try:
    out = llm.chat(
        messages=[[{{
            "role": "user",
            "content": [
                {{"type": "image_url", "image_url": {{"url": {img_file!r}}}}},
                {{"type": "text", "text": {img_item["prompt"]!r}}},
            ],
        }}]],
        sampling_params=SamplingParams(max_tokens=8, temperature=0.0, top_k=1),
        use_tqdm=False,
    )
    assert len(out[0].outputs[0].text.strip()) > 0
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
    assert devs == {DEVICE}, f"Unexpected execution devices for E2B image: {devs}"
