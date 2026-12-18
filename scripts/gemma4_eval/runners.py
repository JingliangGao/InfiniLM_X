"""Execute benchmark cases through the normal InfiniLM and Transformers entry points."""

import ctypes
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from unittest.mock import patch

from workloads import metrics


def _gpu_devices_by_memory():
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    devices = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            try:
                devices.append((int(parts[0]), parts[1], float(parts[2])))
            except ValueError:
                continue
    devices.sort(key=lambda item: (-item[2], item[0]))
    return devices


def _free_tcp_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class NativeRunner:
    def __init__(
        self,
        model,
        device,
        tp,
        cache_len,
        *,
        pre_transpose=False,
        weight_load_mode="async",
        pp=1,
    ):
        self.pp = pp
        self._workers = []
        self._worker_dir = None
        self._master_port = None
        start = time.perf_counter()
        if pp > 1:
            if tp != 1:
                raise ValueError("pipeline parallel requires tensor parallel size 1")
            if device != "cuda":
                raise ValueError("pipeline worker launch currently supports only cuda")
            devices = _gpu_devices_by_memory()
            if len(devices) < pp:
                raise RuntimeError(
                    f"pipeline parallel requires {pp} GPUs, found {len(devices)}"
                )
            gpu_ids = [item[0] for item in devices[:pp]]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
            self._master_port = _free_tcp_port()
            self._worker_dir = tempfile.mkdtemp(prefix="gemma4_eval_pp_")
            for stage in range(1, pp):
                command = [
                    sys.executable,
                    "-m",
                    "infinilm.server.pipeline_worker",
                    "--model",
                    str(model),
                    "--device",
                    device,
                    "--dtype",
                    "bfloat16",
                    "--tp",
                    str(tp),
                    "--pp",
                    str(pp),
                    "--pp-stage",
                    str(stage),
                    "--master-addr",
                    "127.0.0.1",
                    "--master-port",
                    str(self._master_port),
                    "--attn",
                    "default",
                    "--max-cache-len",
                    str(cache_len),
                    "--disable-prefix-caching",
                ]
                if pre_transpose:
                    command.append("--pre-transpose")
                command += ["--weight-load-mode", weight_load_mode]
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[stage])
                env["PYTHONUNBUFFERED"] = "1"
                log_path = os.path.join(self._worker_dir, f"stage{stage}.log")
                log_handle = open(log_path, "w", encoding="utf-8")
                process = subprocess.Popen(
                    command,
                    env=env,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                self._workers.append((stage, process, log_handle, log_path))

        from infinilm.llm.llm import LLM

        kwargs = dict(
            model_path=str(model),
            device=device,
            dtype="bfloat16",
            tensor_parallel_size=tp,
            max_batch_size=1,
            max_cache_len=cache_len,
            cache_type="static",
            attn_backend="default",
            pre_transpose=pre_transpose,
            weight_load_mode=weight_load_mode,
            enable_graph=False,
            enable_prefix_caching=False,
        )
        if pp > 1:
            kwargs.update(
                pipeline_parallel_size=pp,
                pipeline_parallel_stage=0,
                master_addr="127.0.0.1",
                master_port=self._master_port,
            )
        try:
            self.llm = LLM(**kwargs)
        except BaseException:
            self._stop_workers(dump=True)
            raise
        self.load_ms = (time.perf_counter() - start) * 1000

    def _stop_workers(self, dump=False):
        if dump and self._worker_dir:
            for stage, _, _, log_path in self._workers:
                print(f"===== pipeline stage {stage} log =====", file=sys.stderr)
                try:
                    with open(log_path, encoding="utf-8", errors="replace") as handle:
                        print("".join(handle.readlines()[-80:]), file=sys.stderr)
                except OSError:
                    pass
        for _, process, _, _ in self._workers:
            if process.poll() is None:
                process.terminate()
        for _, process, log_handle, _ in self._workers:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            log_handle.close()
        self._workers = []
        if self._worker_dir:
            shutil.rmtree(self._worker_dir, ignore_errors=True)
            self._worker_dir = None

    @property
    def tokenizer(self):
        return self.llm.engine.tokenizer

    def close(self):
        first_error = None
        try:
            self.llm.close()
        except BaseException as error:
            first_error = error
        finally:
            self._stop_workers()
        if first_error is not None:
            raise first_error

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


class ReferenceRunner:
    def __init__(self, model, device, device_map):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from transformers.models.gemma4.image_processing_pil_gemma4 import (
            Gemma4ImageProcessorPil,
        )

        start = time.perf_counter()
        self.torch = torch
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
        with self.torch.inference_mode():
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
