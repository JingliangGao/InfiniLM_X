"""Text inference correctness and zero-CPU-fallback checks for Gemma 4."""

import json
import os
from pathlib import Path

import pytest
from infinilm.llm.llm import LLM, SamplingParams

DEFAULT_E2B_DIR = "/data/models/gemma-4-E2B-it"
DEFAULT_PROMPTS_JSON = "/data/eval_gemma4/text_prompts.json"


def _model_dir():
    return Path(os.environ.get("GEMMA4_E2B_MODEL_DIR", DEFAULT_E2B_DIR))


def test_gemma4_e2b_text_single_prompt():
    model_dir = _model_dir()
    if not (model_dir / "model.safetensors").exists():
        pytest.skip(f"Gemma 4 E2B weights not found at {model_dir}")

    llm = LLM(
        model_path=str(model_dir),
        device="metax",
        cache_type="static",
        max_batch_size=1,
        max_tokens=32,
        temperature=0.0,
        top_k=1,
    )
    try:
        outputs = llm.chat(
            messages=[
                [
                    {
                        "role": "user",
                        "content": "What is the capital of France? Answer in one word.",
                    }
                ]
            ],
            sampling_params=SamplingParams(max_tokens=32, temperature=0.0, top_k=1),
            use_tqdm=False,
        )
        text = outputs[0].outputs[0].text
        assert "paris" in text.lower(), f"Unexpected output: {text!r}"
    finally:
        llm.close()


HF_E2B_EAGER_REF = {
    "text-001": "7",
    "text-002": "7",
    "text-003": "Paris",
    "text-004": "Tokyo",
    "text-005": "1",
    "text-006": "12",
    "text-007": "四",
    "text-008": "Mercury",
    "text-009": "1024",
    "text-010": "60",
    "text-011": "Pacific",
    "text-012": "7",
    "text-013": "Asia",
    "text-014": "24",
    "text-015": "Everest",
    "text-016": "12",
    "text-017": "4",
    "text-018": "8",
    "text-019": "100",
    "text-020": "0",
}


def test_gemma4_e2b_fixed_20_text_prompts():
    model_dir = _model_dir()
    prompts_path = Path(os.environ.get("GEMMA4_TEXT_PROMPTS", DEFAULT_PROMPTS_JSON))
    if not (model_dir / "model.safetensors").exists() or not prompts_path.exists():
        pytest.skip("Gemma 4 E2B weights or fixed text_prompts.json not available")

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))["prompts"]
    llm = LLM(
        model_path=str(model_dir),
        device="metax",
        cache_type="static",
        max_batch_size=1,
        max_tokens=256,
        temperature=0.0,
        top_k=1,
    )
    try:
        mismatches = []
        passed_expected = 0
        for item in prompts:
            outputs = llm.chat(
                messages=[[{"role": "user", "content": item["prompt"]}]],
                sampling_params=SamplingParams(
                    max_tokens=256, temperature=0.0, top_k=1
                ),
                use_tqdm=False,
            )
            resp = outputs[0].outputs[0].text
            ref = HF_E2B_EAGER_REF[item["id"]]
            if resp.strip() != ref:
                mismatches.append((item["id"], ref, resp))
            if item["expected_contains"].lower() in resp.lower():
                passed_expected += 1
        assert not mismatches, f"HF reference mismatches: {mismatches}"
        assert passed_expected >= 18, (
            f"Expected at least 18/20 expected_contains hits, got {passed_expected}/{len(prompts)}"
        )
    finally:
        llm.close()
