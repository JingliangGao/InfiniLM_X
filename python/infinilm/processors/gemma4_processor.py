from transformers import AutoTokenizer
from typing_extensions import override

from .basic_llm_processor import BasicLLMProcessor


class Gemma4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir_path, trust_remote_code=True
        )

    @staticmethod
    @override
    def _normalize_text_messages(conversation):
        normalized = []
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                text_parts = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_parts.append(item.get("text", ""))
                    else:
                        raise ValueError(
                            f"Gemma4Processor Milestone-1 text path only supports text items, got {item}"
                        )
                normalized.append({**message, "content": "".join(text_parts)})
            else:
                normalized.append(message)
        return normalized
