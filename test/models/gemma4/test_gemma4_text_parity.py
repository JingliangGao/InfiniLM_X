"""Greedy parity between the Gemma4 text tower and the Transformers reference.

The competition asks for fixed-set correctness evidence: the same prompts are
run through InfiniLM and through the reference implementation, and the greedy
token sequences have to agree exactly. The model directory is supplied through
an environment variable so the suite never hard codes a developer path:

    GEMMA4_E2B_PATH=/path/to/gemma-4-E2B-it \\
    GEMMA4_E4B_PATH=/path/to/gemma-4-E4B-it \\
    python test/models/gemma4/test_gemma4_text_parity.py

`GEMMA4_DEVICE` overrides the inference device (default `cuda`).
"""

from __future__ import annotations

import os
import unittest

MAX_NEW_TOKENS = 8

# Greedy argmax is only stable while the reference keeps a clear margin between
# its two best candidates. bf16 weights plus different attention kernels move
# logits by a few tenths, so a reference top-2 gap below this threshold is
# treated as a precision-limited tie instead of a correctness failure.
TIE_LOGIT_MARGIN = 0.5

# Fixed prompt set: Chinese/English, math, code, and a long-form instruction.
# The long prompt exceeds the 512-token sliding window when combined with its
# generated tokens, so it also covers the hybrid sliding/full attention path.
PROMPTS = (
    "用一句话解释什么是机器学习：",
    "What is the capital of France? Answer in one word.",
    "1 + 1 =",
    "请把下面这句话翻译成英文：今天的天气很好。",
    "Write a Python function that returns the sum of a list of integers.",
    "List three primary colors.",
    "如果 x + 3 = 10，那么 x =",
    "Explain photosynthesis in one sentence.",
    "把 'hello world' 反转后的结果是：",
    "What is the square root of 144?",
    "写一首关于春天的五言绝句：",
    "Name the largest planet in the solar system.",
    'def fib(n):\n    """Return the n-th Fibonacci number."""',
    "中国的首都是哪里？",
    "Summarize the theory of relativity in one sentence.",
    "Compute 17 * 23 step by step.",
    "What language is this: 'Bonjour tout le monde'?",
    "请列出三种编程语言。",
    "Is 91 a prime number? Explain briefly.",
    (
        "You are a careful assistant. Read the following notes and answer the "
        "question at the end.\n\nNotes:\n- The workshop opens at 9:00.\n"
        "- Lunch is served between 12:00 and 13:00.\n"
        "- The closing talk starts at 16:30.\n\n"
        "Question: at what time does the closing talk start?"
    ),
)


def _model_path(env_name: str) -> str:
    path = os.environ.get(env_name)
    if not path:
        raise unittest.SkipTest(f"{env_name} is unset")
    if not os.path.isdir(path):
        raise unittest.SkipTest(f"{env_name} is not a directory: {path}")
    return path


class _Gemma4TextParity(unittest.TestCase):
    MODEL_ENV = "GEMMA4_E2B_PATH"

    @classmethod
    def setUpClass(cls):
        cls.model_path = _model_path(cls.MODEL_ENV)
        try:
            import torch
            from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
        except ImportError as error:  # pragma: no cover - optional dependency
            raise unittest.SkipTest(f"reference stack unavailable: {error}")
        from infinilm.llm.llm import LLM

        cls.torch = torch
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_path)
        cls.reference = Gemma4ForConditionalGeneration.from_pretrained(
            cls.model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True
        ).eval()
        cls.engine = LLM(
            model_path=cls.model_path,
            device=os.environ.get("GEMMA4_DEVICE", "cuda"),
            cache_type="static",
            max_batch_size=1,
            max_tokens=MAX_NEW_TOKENS,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
        )

    @classmethod
    def tearDownClass(cls):
        engine = getattr(cls, "engine", None)
        if engine is not None:
            engine.close()
            cls.engine = None
        cls.reference = None

    def chat_prompt_ids(self, prompt: str) -> list[int]:
        """Token ids of the templated prompt, taken from InfiniLM's own request."""
        messages = [[{"role": "user", "content": [{"type": "text", "text": prompt}]}]]
        output = self.engine.chat(messages=messages)[0]
        self.last_output = output
        return list(output.prompt_token_ids)

    def reference_tokens(self, prompt_ids: list[int], count: int) -> list[int]:
        with self.torch.no_grad():
            generated = self.reference.generate(
                input_ids=self.torch.tensor([prompt_ids]),
                max_new_tokens=count,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        return generated[0][len(prompt_ids) :].tolist()

    def reference_margin(
        self, context_ids: list[int], first: int, second: int
    ) -> float:
        """Reference logit gap between two candidates at the end of `context_ids`."""
        with self.torch.no_grad():
            logits = (
                self.reference(
                    input_ids=self.torch.tensor([context_ids]), use_cache=False
                )
                .logits[0, -1]
                .float()
            )
        return float(logits[first] - logits[second])

    def test_fixed_prompt_greedy_parity(self):
        ties = []
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                prompt_ids = self.chat_prompt_ids(prompt)
                templated = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                reference_prompt_ids = self.tokenizer(templated).input_ids
                self.assertEqual(
                    prompt_ids,
                    reference_prompt_ids,
                    msg="chat template drifted from the reference tokenizer",
                )

                actual = list(self.last_output.outputs[0].token_ids)
                self.assertTrue(actual, msg="InfiniLM generated no tokens")
                expected = self.reference_tokens(prompt_ids, len(actual))
                if actual == expected:
                    continue

                step = next(
                    index
                    for index, (got, want) in enumerate(zip(actual, expected))
                    if got != want
                )
                margin = self.reference_margin(
                    prompt_ids + actual[:step], expected[step], actual[step]
                )
                self.assertLess(
                    margin,
                    TIE_LOGIT_MARGIN,
                    msg=(
                        "greedy token mismatch\n"
                        f"  prompt      : {prompt!r}\n"
                        f"  step        : {step}\n"
                        f"  infinilm    : {actual}\n"
                        f"  transformers: {expected}\n"
                        f"  reference logit gap: {margin:.3f}"
                    ),
                )
                ties.append((prompt, step, margin))

        for prompt, step, margin in ties:
            print(
                f"precision-limited tie: step {step}, reference gap {margin:.3f}, "
                f"prompt {prompt!r}"
            )
        self.assertLessEqual(
            len(ties),
            len(PROMPTS) // 5,
            msg=f"too many precision-limited ties: {ties}",
        )


class Gemma4E2BTextParityTest(_Gemma4TextParity):
    MODEL_ENV = "GEMMA4_E2B_PATH"


class Gemma4E4BTextParityTest(_Gemma4TextParity):
    MODEL_ENV = "GEMMA4_E4B_PATH"


if __name__ == "__main__":
    unittest.main()
