import base64
import binascii
import hashlib
import os
import subprocess
import tempfile
import urllib.request
from io import BytesIO
from typing import List, Union

from PIL import Image


def _resample_16k_mono(audio_np, orig_sr: int):
    import numpy as np

    arr = np.asarray(audio_np, dtype=np.float32)
    if arr.ndim == 2:
        # Handle both channel-first and sample-first layouts.
        if arr.shape[0] <= 8 and arr.shape[1] > 8:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)
    if orig_sr == 16000 or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(orig_sr), 16000)
        arr = resample_poly(arr, 16000 // g, int(orig_sr) // g)
        return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception:
        new_len = max(1, int(round(arr.shape[0] * 16000.0 / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        return np.ascontiguousarray(np.interp(x_new, x_old, arr), dtype=np.float32)


def _decode_audio_from_path(path: str):
    import numpy as np

    if path.lower().endswith(".wav"):
        try:
            from scipy.io import wavfile

            sr, data = wavfile.read(path)
            if np.issubdtype(data.dtype, np.integer):
                info = np.iinfo(data.dtype)
                scale = float(max(abs(info.min), info.max))
                data = data.astype(np.float32) / scale
            return _resample_16k_mono(data, int(sr))
        except Exception:
            pass

    for loader in ("soundfile", "torchcodec", "torchaudio", "ffmpeg"):
        try:
            if loader == "soundfile":
                import soundfile as sf

                data, sr = sf.read(path, dtype="float32", always_2d=False)
                return _resample_16k_mono(data, int(sr))
            if loader == "torchcodec":
                from torchcodec.decoders import AudioDecoder

                dec = AudioDecoder(path, sample_rate=16000, num_channels=1)
                samples = dec.get_all_samples()
                return np.ascontiguousarray(
                    samples.data.squeeze(0).cpu().numpy(), dtype=np.float32
                )
            if loader == "torchaudio":
                import torchaudio

                wav, sr = torchaudio.load(path)
                return _resample_16k_mono(wav.cpu().numpy(), int(sr))
            if loader == "ffmpeg":
                res = subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        path,
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-f",
                        "f32le",
                        "pipe:1",
                    ],
                    capture_output=True,
                    check=True,
                )
                return np.frombuffer(res.stdout, dtype=np.float32).copy()
        except Exception:
            continue

    raise RuntimeError(f"Failed to decode audio from path: {path}")


def _decode_audio_bytes(data: bytes, suffix: str):
    """Close the temporary file before decoding and clean up on failure."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "audio" + suffix)
        with open(path, "wb") as stream:
            stream.write(data)
        return _decode_audio_from_path(path)


def _load_audio(audio_url):
    if isinstance(audio_url, str) and audio_url.startswith("data:audio/"):
        try:
            header, encoded = audio_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc
        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc
        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        subtype = header.split(";")[0].split("/")[-1].lower()
        suffix = (
            f".{subtype}" if subtype in ("wav", "mp3", "flac", "ogg", "m4a") else ".wav"
        )
        return _decode_audio_bytes(audio_data, suffix), audio_id

    if isinstance(audio_url, str) and audio_url.startswith("file://"):
        path = audio_url[len("file://") :]
        return _decode_audio_from_path(path), audio_url

    if isinstance(audio_url, str) and audio_url.startswith(("http://", "https://")):
        audio_id = audio_url
        with urllib.request.urlopen(audio_url, timeout=30) as resp:
            data = resp.read()
        return _decode_audio_bytes(data, ".audio"), audio_id

    return _decode_audio_from_path(audio_url), audio_url


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(
    messages: Union[List[dict], dict], *, supports_audio: bool = False
):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                if not supports_audio:
                    raise NotImplementedError(
                        "This processor does not support audio input."
                    )
                audio, audio_id = _load_audio(item["audio_url"]["url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError(
                    f"Unsupported multimodal input type: {item.get('type')}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
