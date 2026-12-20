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

# Keep the fixed list stable. The sliding-window boundary is tested separately.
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


class _Gemma4TextParity:
    MODEL_ENV: str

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
            cls.model_path,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            attn_implementation="eager",
        ).eval()
        cls.engine = LLM(
            model_path=cls.model_path,
            device=os.environ.get("GEMMA4_DEVICE", "cuda"),
            dtype="bfloat16",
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
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        with self.torch.no_grad():
            generated = self.reference.generate(
                input_ids=self.torch.tensor([prompt_ids]),
                max_new_tokens=count,
                do_sample=False,
                use_cache=False,
                pad_token_id=pad_id,
            )
        return generated[0][len(prompt_ids) :].tolist()

    def assert_greedy_tokens(self, prompt_ids: list[int], actual: list[int]):
        """Compare independent generations including early stops and EOS."""
        expected = self.reference_tokens(prompt_ids, MAX_NEW_TOKENS)
        self.assertTrue(expected, msg="Transformers generated no tokens.")
        if actual == expected:
            return
        step = next(
            (i for i, (a, b) in enumerate(zip(actual, expected)) if a != b),
            min(len(actual), len(expected)),
        )
        got = actual[step] if step < len(actual) else "<end>"
        want = expected[step] if step < len(expected) else "<end>"
        self.fail(
            f"Greedy mismatch at step {step + 1}. InfiniLM {got}, Transformers {want}. "
            f"Generated lengths {len(actual)} and {len(expected)}. "
            f"InfiniLM IDs {actual}, Transformers IDs {expected}."
        )

    def check_prompt(self, prompt: str, *, min_prompt_tokens: int = 1):
        prompt_ids = self.chat_prompt_ids(prompt)
        templated = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Gemma4's chat template already includes the beginning-of-sequence token.
        reference_prompt_ids = self.tokenizer(
            templated, add_special_tokens=False
        ).input_ids
        self.assertEqual(
            prompt_ids,
            reference_prompt_ids,
            msg="The chat template differs from the reference tokenizer.",
        )
        self.assertGreaterEqual(len(prompt_ids), min_prompt_tokens)
        self.assert_greedy_tokens(
            prompt_ids, list(self.last_output.outputs[0].token_ids)
        )

    def test_fixed_prompt_greedy_parity(self):
        for prompt in PROMPTS:
            with self.subTest(prompt=prompt):
                self.check_prompt(prompt)

    def test_past_sliding_window(self):
        window = self.reference.config.text_config.sliding_window
        prompt = "Remember the number 17. " + " fox" * window
        self.check_prompt(
            prompt + " What was the number?", min_prompt_tokens=window + 1
        )


class Gemma4E2BTextParityTest(_Gemma4TextParity, unittest.TestCase):
    MODEL_ENV = "GEMMA4_E2B_PATH"


class Gemma4E4BTextParityTest(_Gemma4TextParity, unittest.TestCase):
    MODEL_ENV = "GEMMA4_E4B_PATH"


class GreedyParityContractTest(unittest.TestCase):
    """Exercise the pass condition without loading either model."""

    def test_length_and_token_mismatches(self):
        for actual, expected, step in (
            ([], [7], 1),
            ([7], [7, 2], 2),
            ([7, 2, 4], [7, 2], 3),
            ([7, 0, 8], [7, 4, 8], 2),
            (list(range(7)) + [9], list(range(8)), 8),
        ):
            with self.subTest(actual=actual, expected=expected):
                case = Gemma4E2BTextParityTest()
                case.reference_tokens = lambda ids, count, expected=expected: expected[
                    :count
                ]
                with self.assertRaisesRegex(AssertionError, f"step {step}\\."):
                    case.assert_greedy_tokens([10, 11], actual)

    def test_matching_early_eos(self):
        case = Gemma4E2BTextParityTest()
        case.reference_tokens = lambda ids, count: [7, 2]
        case.assert_greedy_tokens([10, 11], [7, 2])


if __name__ == "__main__":
    unittest.main()
