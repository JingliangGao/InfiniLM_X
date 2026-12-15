"""Workloads and metric definitions shared by the benchmark runners."""

import hashlib
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

MODALITIES = ("text", "image", "audio")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Case:
    id: str
    modality: str
    prompt: str
    asset: Path | None = None
    asset_hash: str | None = None
    expected: str | None = None

    def messages(self):
        content = self.prompt
        if self.asset is not None:
            kind = f"{self.modality}_url"
            content = [
                {"type": "text", "text": self.prompt},
                {"type": kind, kind: {"url": str(self.asset)}},
            ]
        return [{"role": "user", "content": content}]

    def identity(self):
        return {
            "id": self.id,
            "modality": self.modality,
            "prompt": self.prompt,
            "asset_sha256": self.asset_hash,
            "expected_contains": self.expected,
        }


class Workloads:
    def __init__(self, root):
        self.root = root.resolve()
        assets = self.root / "assets"
        self.config = json.loads(
            (assets / "benchmark_config.json").read_text(encoding="utf-8")
        )
        media = json.loads((assets / "media_manifest.json").read_text(encoding="utf-8"))
        texts = json.loads((assets / "text_prompts.json").read_text(encoding="utf-8"))
        self.assets_sha256 = {
            path.name: sha256(path)
            for path in (
                assets / "benchmark_config.json",
                assets / "media_manifest.json",
                assets / "text_prompts.json",
            )
        }
        self.cases = {
            "text": [
                Case(
                    item["id"],
                    "text",
                    item["prompt"],
                    expected=item["expected_contains"],
                )
                for item in texts["prompts"]
            ],
            "image": [self._media_case("image", item) for item in media["images"]],
            "audio": [self._media_case("audio", item) for item in media["audios"]],
        }

    def _media_case(self, kind, item):
        path = (self.root / item["path"]).resolve()
        expected = item["sha256"]
        if (
            not path.is_relative_to(self.root)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError(f"Media asset failed validation: {item['path']}")
        return Case(item["id"], kind, item["prompt"], asset=path, asset_hash=expected)

    def performance_case(self, modality, tokenizer):
        if modality != "text":
            return self.cases[modality][0]
        count = self.config["text"]["input_len_tokens"]
        ids = tokenizer.encode("The quick brown fox jumps over the lazy dog. ")
        if not ids or count <= 0:
            raise ValueError(
                "The official text prompt requires positive length and nonempty seed tokens"
            )
        prompt = tokenizer.decode((ids * ((count + len(ids) - 1) // len(ids)))[:count])
        return Case("text-fixed", modality, prompt)


def percentile(samples, q):
    values = sorted(samples)
    if not values:
        return None
    left, fraction = divmod((len(values) - 1) * q, 1)
    index = int(left)
    return (
        values[index]
        + (values[min(index + 1, len(values) - 1)] - values[index]) * fraction
    )


def metrics(input_tokens, start, prefill, arrivals, end):
    if not arrivals or not end > start:
        raise ValueError("A measured run must generate at least one token")
    if (
        prefill is None
        or prefill <= 0
        or not start <= arrivals[0] <= arrivals[-1] <= end
    ):
        raise ValueError("Invalid benchmark clock observations")
    gaps = [right - left for left, right in zip(arrivals, arrivals[1:])]
    decode = arrivals[-1] - arrivals[0]
    return {
        "input_tokens": input_tokens,
        "output_tokens": len(arrivals),
        "ttft_ms": (arrivals[0] - start) * 1000,
        "prefill_ms": prefill * 1000,
        "tpot_ms_per_token": decode * 1000 / len(gaps) if gaps else None,
        "tpot_p50_ms": percentile([x * 1000 for x in gaps], 0.50),
        "tpot_p90_ms": percentile([x * 1000 for x in gaps], 0.90),
        "prefill_tokens_per_s": input_tokens / prefill,
        "decode_tokens_per_s": len(gaps) / decode if decode else None,
        "e2e_ms": (end - start) * 1000,
        "e2e_tokens_per_s": len(arrivals) / (end - start),
        "token_arrival_ms": [(arrival - start) * 1000 for arrival in arrivals],
    }


def summarize(runs):
    summary = {}
    for key in runs[0]:
        if key == "token_arrival_ms":
            continue
        values = [run[key] for run in runs if run[key] is not None]
        summary[key] = statistics.median(values) if values else None
    return summary
