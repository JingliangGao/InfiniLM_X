"""Execute benchmark cases through the normal InfiniLM and Transformers entry points."""

import ctypes
import subprocess
import time
from contextlib import ExitStack
from unittest.mock import patch

from workloads import metrics


class NativeRunner:
    def __init__(
        self,
        model,
        device,
        tp,
        cache_len,
        *,
        graph=False,
        expert_parallel=False,
        pre_transpose=False,
        weight_load_mode="async",
    ):
        from infinilm.llm.llm import LLM

        start = time.perf_counter()
        self.llm = LLM(
            model_path=str(model),
            device=device,
            dtype="bfloat16",
            tensor_parallel_size=tp,
            moe_ep_backend="local_allreduce" if expert_parallel else "disabled",
            moe_ep_size=tp if expert_parallel else 1,
            max_batch_size=1,
            max_cache_len=cache_len,
            cache_type="static",
            attn_backend="default",
            pre_transpose=pre_transpose,
            weight_load_mode=weight_load_mode,
            enable_graph=graph,
            enable_prefix_caching=False,
        )
        self.execution = {}
        if graph:
            self.llm.engine.model_runner.model_engine._execution_observer = (
                self._record_step
            )
        self.load_ms = (time.perf_counter() - start) * 1000

    def _record_step(self, report):
        mode = report["mode"]
        entry = self.execution.setdefault(mode, {"steps": 0, "example": report})
        entry["steps"] += 1

    @property
    def tokenizer(self):
        return self.llm.engine.tokenizer

    def close(self):
        self.llm.close()

    def run(self, case, max_tokens, ignore_eos, *, capture_logits=False, measure=False):
        from infinilm.llm.sampling_params import SamplingParams

        engine = self.llm.engine
        runner = engine.model_runner
        native = runner.model_engine
        add, step, execute = engine.add_request, engine.step, runner.execute_model
        requests, arrivals, logits = [], [], []
        prefill = None

        def observe_request(request):
            requests.append(request)
            return add(request)

        def observe_prefill(scheduler_output):
            nonlocal prefill
            if prefill is not None or not scheduler_output.is_prefill:
                return execute(scheduler_output)
            started = time.perf_counter()
            result = execute(scheduler_output)
            prefill = time.perf_counter() - started
            return result

        def record_step():
            before = len(requests[0].generated_token_ids)
            result = step()
            emitted = len(requests[0].generated_token_ids) - before
            if emitted > 1:
                raise RuntimeError(
                    "Per-token timing requires one emitted token per engine step"
                )
            if emitted:
                arrivals.append(time.perf_counter())
            return result

        options = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            ignore_eos=ignore_eos,
        )
        with ExitStack() as stack:
            stack.enter_context(patch.object(engine, "add_request", observe_request))
            if measure:
                stack.enter_context(
                    patch.object(runner, "execute_model", observe_prefill)
                )
                stack.enter_context(patch.object(engine, "step", record_step))
            if capture_logits:
                stack.enter_context(
                    patch.object(
                        native,
                        "_logits_observer",
                        lambda tensor: logits.append(_last_logits(tensor)),
                    )
                )
            started = time.perf_counter()
            output = self.llm.chat(
                case.messages(), sampling_params=options, use_tqdm=False
            )[0].outputs[0]
            finished = time.perf_counter()

        ids = list(requests[0].prompt_token_ids)
        tokens = list(output.token_ids)
        if measure and len(arrivals) != len(tokens):
            raise RuntimeError(
                "The timing timestamps do not match the generated token IDs"
            )
        if capture_logits and len(logits) != len(tokens):
            raise RuntimeError(
                "The native forward did not yield one logits row per generated token"
            )
        return {
            "input_ids": ids,
            "token_ids": tokens,
            "text": output.text,
            "metrics": metrics(len(ids), started, prefill, arrivals, finished)
            if measure
            else None,
            "logits": logits,
        }


def _last_logits(tensor):
    """Snapshot the last query row before the engine reuses its output buffer."""
    import numpy as np
    from infinilm import _core

    if tensor.ndim not in (2, 3) or (tensor.ndim == 3 and tensor.shape[0] != 1):
        raise ValueError(f"Expected single-request logits, got shape {tensor.shape}")
    rows = tensor.squeeze(0) if tensor.ndim == 3 else tensor
    last = rows.narrow(0, rows.shape[0] - 1, 1).contiguous()
    if last.dtype == _core.bfloat16:
        host = last.to("cpu")
        words = np.frombuffer(
            ctypes.string_at(host.data_ptr(), host.numel() * 2), dtype=np.uint16
        )
        return (words.astype(np.uint32) << 16).view(np.float32)
    return last.to_numpy().reshape(-1).astype(np.float32, copy=False)


def _rank_empty_kv(layer, keys, values):
    # torch-mars cannot concatenate the 1-D empty sentinel with rank-4 KV.
    # Give zero-length tensors the correct non-sequence dimensions. Leave
    # populated caches and the normal Transformers update code untouched.
    if (
        layer.keys.shape == (0,)
        and layer.values.shape == (0,)
        and keys.ndim == values.ndim == 4
    ):
        layer.keys = keys.new_empty((*keys.shape[:-2], 0, keys.shape[-1]))
        layer.values = values.new_empty((*values.shape[:-2], 0, values.shape[-1]))


def _mars_dynamic_cache():
    from transformers.cache_utils import DynamicLayer

    initialize = DynamicLayer.lazy_initialization

    def init(layer, key_states, value_states):
        initialize(layer, key_states, value_states)
        _rank_empty_kv(layer, key_states, value_states)

    return patch.object(DynamicLayer, "lazy_initialization", init)


class ReferenceRunner:
    def __init__(self, model, device, device_map, *, mars_compat=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.gemma4.image_processing_pil_gemma4 import (
            Gemma4ImageProcessorPil,
        )

        start = time.perf_counter()
        self.torch = torch
        self.mars_compat = mars_compat
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        self.processor.image_processor = Gemma4ImageProcessorPil.from_pretrained(
            model, local_files_only=True
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            local_files_only=True,
            device_map=device_map,
        ).eval()
        text_config = self.model.config.text_config
        if mars_compat and getattr(text_config, "num_experts", 0):
            # grouped_mm is unavailable on the Mars PyTorch build.
            self.model.set_experts_implementation("eager")
        self.experts = getattr(text_config, "_experts_implementation", None)
        self.use_cache = self.model.generation_config.use_cache
        if device_map is None:
            self.model.to(device)
        self.device = self.model.get_input_embeddings().weight.device
        self.device_map = {
            name: str(placement)
            for name, placement in getattr(
                self.model, "hf_device_map", {"": self.device}
            ).items()
        }
        self.load_ms = (time.perf_counter() - start) * 1000

    def run(self, case, max_tokens):
        import numpy as np
        from PIL import Image

        content = [{"type": "text", "text": case.prompt}]
        media = {}
        if case.modality != "text":
            content.append({"type": case.modality})
        if case.modality == "image":
            with Image.open(case.asset) as image:
                media["images"] = [image.convert("RGB")]
        elif case.modality == "audio":
            rate = int(self.processor.feature_extractor.sampling_rate)
            decoded = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-i",
                    str(case.asset),
                    "-vn",
                    "-ar",
                    str(rate),
                    "-ac",
                    "1",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                check=True,
                capture_output=True,
                timeout=120,
            ).stdout
            if not decoded or len(decoded) % 4:
                raise ValueError(f"Invalid decoded audio for {case.id}")
            media.update(
                audio=[np.frombuffer(decoded, dtype="<f4")], sampling_rate=rate
            )
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=prompt,
            add_special_tokens=False,
            return_tensors="pt",
            **media,
        ).to(device=self.device, dtype=self.torch.bfloat16)
        prefix = inputs["input_ids"][0].tolist()
        with self.torch.inference_mode(), ExitStack() as stack:
            if self.mars_compat:
                stack.enter_context(_mars_dynamic_cache())
            result = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_tokens,
                return_dict_in_generate=True,
                output_logits=True,
            )
        tokens = result.sequences[0, len(prefix) :].tolist()
        return {
            "input_ids": prefix,
            "token_ids": tokens,
            "text": self.processor.decode(tokens, skip_special_tokens=True),
            "logits": [row[0].float().cpu().numpy() for row in result.logits],
        }
