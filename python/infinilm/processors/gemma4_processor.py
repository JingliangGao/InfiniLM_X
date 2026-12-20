import json
import os

from transformers import AutoProcessor, AutoTokenizer
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


class Gemma4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        self.pixel_values_dtype = None
        self.audio_features_dtype = None
        self.image_token_id = 258880
        self.audio_token_id = 258881
        self.supports_audio = False

        config_path = os.path.join(model_dir_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.supports_audio = isinstance(cfg.get("audio_config"), dict)
            self.image_token_id = int(cfg.get("image_token_id", 258880))
            self.audio_token_id = int(cfg.get("audio_token_id", 258881))
            import torch

            vis_dtype_name = (
                (cfg.get("vision_config") or {}).get("dtype")
                or cfg.get("dtype")
                or cfg.get("torch_dtype")
                or cfg.get("text_config", {}).get("dtype")
            )
            if vis_dtype_name is not None:
                self.pixel_values_dtype = getattr(torch, str(vis_dtype_name))
            aud_dtype_name = (
                (cfg.get("audio_config") or {}).get("dtype")
                or cfg.get("dtype")
                or cfg.get("torch_dtype")
                or cfg.get("text_config", {}).get("dtype")
            )
            if aud_dtype_name is not None:
                self.audio_features_dtype = getattr(torch, str(aud_dtype_name))

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
            self.tokenizer = self.processor.tokenizer
        except Exception:
            self.processor = None
            self.supports_audio = False
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
        if getattr(self.processor, "image_processor", None) is not None:
            # Select PIL only for images. Applying the backend option to the
            # whole processor can break its other modalities.
            from transformers.models.gemma4.image_processing_pil_gemma4 import (
                Gemma4ImageProcessorPil,
            )

            if not isinstance(self.processor.image_processor, Gemma4ImageProcessorPil):
                self.processor.image_processor = (
                    Gemma4ImageProcessorPil.from_pretrained(
                        model_dir_path, local_files_only=True
                    )
                )
        tok_img_id = getattr(self.tokenizer, "image_token_id", None)
        if tok_img_id is not None:
            self.image_token_id = int(tok_img_id)
        tok_aud_id = getattr(self.tokenizer, "audio_token_id", None)
        if tok_aud_id is not None:
            self.audio_token_id = int(tok_aud_id)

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
                            f"Gemma4Processor text path only supports text items, got {item}"
                        )
                normalized.append({**message, "content": "".join(text_parts)})
            else:
                normalized.append(message)
        return normalized

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = []
        has_media = False
        for message in conversation:
            content = message.get("content")
            if not isinstance(content, list):
                normalized_conversation.append(message)
                continue

            normalized_content = []
            for item in content:
                item_type = item.get("type") if isinstance(item, dict) else None
                if item_type == "text":
                    normalized_content.append(
                        {"type": "text", "text": item.get("text", "")}
                    )
                elif item_type == "image_url":
                    has_media = True
                    normalized_content.append({"type": "image"})
                elif item_type == "audio_url":
                    has_media = True
                    normalized_content.append({"type": "audio"})
                else:
                    raise NotImplementedError(
                        f"Unsupported Gemma4 content type: {item_type}"
                    )
            normalized_conversation.append(
                {
                    **message,
                    "role": message.get("role", "user"),
                    "content": normalized_content,
                }
            )

        owner = (
            self.processor
            if (has_media and self.processor is not None)
            else self.tokenizer
        )
        return owner.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if not images and not videos and not audios:
            return self.tokenizer(
                prompt, return_tensors=return_tensors, add_special_tokens=False
            )
        if audios and not self.supports_audio:
            raise NotImplementedError(
                "This Gemma 4 checkpoint does not support audio input."
            )
        if videos:
            raise NotImplementedError(
                "Gemma4Processor currently supports text, image, and audio inputs only"
            )
        if self.processor is None:
            raise RuntimeError("Gemma4 multimodal AutoProcessor is not available")

        results = self.processor(
            text=prompt,
            images=images if images else None,
            audio=audios if audios else None,
            return_tensors=return_tensors or "pt",
            add_special_tokens=False,
            **kwargs,
        )
        self._prepare_multimodal_metadata(results)
        return results

    def _find_spans(self, token_ids, target_token_id):
        spans = []
        i = 0
        while i < len(token_ids):
            if int(token_ids[i]) != target_token_id:
                i += 1
                continue
            start = i
            while i < len(token_ids) and int(token_ids[i]) == target_token_id:
                i += 1
            spans.append([start, i])
        return spans

    def _prepare_multimodal_metadata(self, processed_inputs: dict) -> None:
        if "input_ids" not in processed_inputs:
            return
        if (
            "pixel_values" not in processed_inputs
            and "input_features" not in processed_inputs
        ):
            return
        import torch

        input_ids = processed_inputs["input_ids"]
        token_ids = (
            input_ids[0].tolist()
            if isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2
            else (
                input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids
            )
        )

        entries = []
        if "pixel_values" in processed_inputs:
            pixel_values = processed_inputs["pixel_values"]
            image_pos = processed_inputs["image_position_ids"]
            img_bounds = self._find_spans(token_ids, self.image_token_id)
            if pixel_values.shape[0] != len(img_bounds):
                raise RuntimeError(
                    f"Gemma4 image count ({pixel_values.shape[0]}) != image token spans ({len(img_bounds)})"
                )
            vis_dtype = self.pixel_values_dtype or torch.bfloat16
            for idx in range(pixel_values.shape[0]):
                pos = image_pos[idx]
                valid_mask = (pos[:, 0] >= 0) & (pos[:, 1] >= 0)
                valid_pos = pos[valid_mask].to(dtype=torch.int64).contiguous()
                valid_pix = (
                    pixel_values[idx][valid_mask].to(dtype=vis_dtype).contiguous()
                )
                patch_w = int(valid_pos[:, 0].max().item()) + 1
                patch_h = int(valid_pos[:, 1].max().item()) + 1
                if valid_pos.shape[0] != patch_h * patch_w:
                    raise RuntimeError(
                        f"Gemma4 image valid patches ({valid_pos.shape[0]}) != {patch_h}x{patch_w}"
                    )
                entries.append(
                    (
                        img_bounds[idx],
                        valid_pix,
                        valid_pos,
                        torch.tensor([1, patch_h, patch_w], dtype=torch.int64),
                    )
                )

        if "input_features" in processed_inputs:
            input_features = processed_inputs["input_features"]
            input_mask = processed_inputs["input_features_mask"]
            aud_bounds = self._find_spans(token_ids, self.audio_token_id)
            if input_features.shape[0] != len(aud_bounds):
                raise RuntimeError(
                    f"Gemma4 audio count ({input_features.shape[0]}) != audio token spans ({len(aud_bounds)})"
                )
            aud_dtype = self.audio_features_dtype or torch.bfloat16
            for idx in range(input_features.shape[0]):
                mask = input_mask[idx].to(dtype=torch.bool)
                valid_mel = int(mask.sum().item())
                feat = input_features[idx].to(dtype=aud_dtype).contiguous()
                entries.append(
                    (
                        aud_bounds[idx],
                        feat,
                        mask.to(dtype=torch.int64).contiguous(),
                        torch.tensor(
                            [2, valid_mel, aud_bounds[idx][1] - aud_bounds[idx][0]],
                            dtype=torch.int64,
                        ),
                    )
                )

        entries.sort(key=lambda item: item[0][0])
        processed_inputs["gemma4_mm_tensors"] = [e[1] for e in entries]
        processed_inputs["gemma4_mm_positions"] = [e[2] for e in entries]
        processed_inputs["gemma4_mm_grids"] = [e[3] for e in entries]
        processed_inputs["image_bound"] = torch.tensor(
            [e[0] for e in entries], dtype=torch.int64
        )

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
            if scheduler_output.is_prefill and scheduler_output.num_requests == 1:
                self._append_gemma4_mm_inputs(
                    model_inputs,
                    [
                        (
                            scheduler_output.scheduled_requests[0],
                            scheduler_output.prefix_hit_len,
                        )
                    ],
                )
            return model_inputs
        if isinstance(scheduler_output, SchedulerOutput):
            model_inputs = self._build_model_input_from_batch_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
            if scheduler_output.num_decode_requests == 0:
                req_pairs = [
                    (req, req.num_local_cached_tokens)
                    for req in scheduler_output.scheduled_requests
                ]
                self._append_gemma4_mm_inputs(model_inputs, req_pairs)
            return model_inputs
        raise ValueError(
            "scheduler_output must be an instance of SchedulerOutput or StaticSchedulerOutput"
        )

    def _append_gemma4_mm_inputs(self, model_inputs: dict, req_pairs) -> None:
        import torch

        from .. import _core as infinicore

        pixel_values = []
        tgt_sizes = []
        image_grid_thw = []
        image_bound = []
        image_req_ids = []

        for req_id, (req, num_cached) in enumerate(req_pairs):
            processed = getattr(req, "processed_inputs", None)
            if not processed or "gemma4_mm_tensors" not in processed:
                continue
            bounds = processed["image_bound"]
            if bounds.numel() == 0:
                continue
            partial = (bounds[:, 0] < num_cached) & (bounds[:, 1] > num_cached)
            if partial.any().item():
                raise RuntimeError(
                    "Gemma4 does not support partially cached multimodal spans"
                )

            for idx, (pix, pos, grid) in enumerate(
                zip(
                    processed["gemma4_mm_tensors"],
                    processed["gemma4_mm_positions"],
                    processed["gemma4_mm_grids"],
                )
            ):
                if bounds[idx, 1].item() <= num_cached:
                    continue
                pixel_values.append(infinicore.from_torch(pix.contiguous()))
                tgt_sizes.append(infinicore.from_torch(pos.contiguous()))
                image_grid_thw.append(infinicore.from_torch(grid.contiguous()))
                image_bound.append(
                    infinicore.from_torch(
                        (bounds[idx] - num_cached).to(torch.int64).contiguous()
                    )
                )
                image_req_ids.append(req_id)

        if pixel_values:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["tgt_sizes"] = tgt_sizes
            model_inputs["image_grid_thw"] = image_grid_thw
            model_inputs["image_bound"] = image_bound
            model_inputs["image_req_ids"] = image_req_ids

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        mm_token_index_list = []
        image_ids = image_ids or []
        audio_ids = audio_ids or []

        img_spans = self._find_spans(prompt_token_ids, self.image_token_id)
        if len(img_spans) != len(image_ids):
            raise RuntimeError(
                f"Gemma4 image token span count ({len(img_spans)}) != image_ids ({len(image_ids)})"
            )
        for (start, end), img_id in zip(img_spans, image_ids):
            mm_token_index_list.append(
                {"start_index": start, "end_index": end - 1, "identifier": img_id}
            )

        aud_spans = self._find_spans(prompt_token_ids, self.audio_token_id)
        if len(aud_spans) != len(audio_ids):
            raise RuntimeError(
                f"Gemma4 audio token span count ({len(aud_spans)}) != audio_ids ({len(audio_ids)})"
            )
        for (start, end), aud_id in zip(aud_spans, audio_ids):
            mm_token_index_list.append(
                {"start_index": start, "end_index": end - 1, "identifier": aud_id}
            )

        mm_token_index_list.sort(key=lambda entry: entry["start_index"])
        return mm_token_index_list
