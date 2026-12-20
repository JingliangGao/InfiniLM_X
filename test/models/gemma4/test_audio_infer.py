"""Audio encoder and audio+text inference tests for Gemma 4."""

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


def test_gemma4_e2b_audio_zero_cpu_fallback():
    model_dir = _model_dir()
    manifest_path = _manifest_path()
    if not (model_dir / "model.safetensors").exists() or not manifest_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed media_manifest.json not available")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audios = manifest.get("audios", [])
    if not audios:
        pytest.skip("No audio entries in media_manifest.json")
    aud_item = audios[0]
    aud_file = str((manifest_path.parent.parent / aud_item["path"]).resolve())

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
                {{"type": "audio_url", "audio_url": {{"url": {aud_file!r}}}}},
                {{"type": "text", "text": {aud_item["prompt"]!r}}},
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
    records = [
        json.loads(line[len("[INFINI_OPS_TRACE_CALLS] ") :])
        for line in proc.stderr.splitlines()
        if line.startswith("[INFINI_OPS_TRACE_CALLS] ")
    ]
    devs = {record["device_type"] for record in records}
    assert devs == {DEVICE}, f"Unexpected execution devices for E2B audio: {devs}"
    names = {record["operator_name"] for record in records}
    assert {"Cast", "Softplus", "Clip"} <= names
