"""Exercise media dispatch without loading a model or native runtime."""

import importlib.util
from pathlib import Path

import pytest
from PIL import Image


@pytest.fixture
def media():
    path = (
        Path(__file__).resolve().parents[2] / "python/infinilm/multimodal/multimodal.py"
    )
    spec = importlib.util.spec_from_file_location("multimodal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audio_message(url):
    return {"content": [{"type": "audio_url", "audio_url": {"url": url}}]}


def test_audio_is_opt_in_before_io(media, monkeypatch):
    monkeypatch.setattr(
        media, "_load_audio", lambda url: pytest.fail("Unexpected audio read.")
    )
    with pytest.raises(NotImplementedError, match="audio"):
        media.resolve_multimodal_inputs(audio_message("absent.wav"))


def test_audio_enabled_and_local_file(media, monkeypatch):
    monkeypatch.setattr(media, "_decode_audio_from_path", lambda path: path)
    result = media.resolve_multimodal_inputs(
        audio_message("file://sample.wav"), supports_audio=True
    )
    assert result["audios"] == ["sample.wav"]
    assert result["audio_urls"] == ["file://sample.wav"]


@pytest.mark.parametrize("fail", [False, True])
def test_temporary_audio_cleanup(media, monkeypatch, fail):
    paths = []

    def decode(path):
        paths.append(Path(path))
        assert paths[0].read_bytes() == b"abc"
        if fail:
            raise ValueError("Decode failed.")
        return "decoded"

    monkeypatch.setattr(media, "_decode_audio_from_path", decode)
    message = audio_message("data:audio/wav;base64,YWJj")
    if fail:
        with pytest.raises(ValueError, match="Decode failed"):
            media.resolve_multimodal_inputs(message, supports_audio=True)
    else:
        assert media.resolve_multimodal_inputs(message, supports_audio=True)[
            "audios"
        ] == ["decoded"]
    assert not paths[0].exists()


def test_image_without_audio_support(media, tmp_path):
    path = str(tmp_path / "image.png")
    Image.new("RGB", (3, 2)).save(path)
    result = media.resolve_multimodal_inputs(
        {"content": [{"type": "image_url", "image_url": {"url": path}}]}
    )
    assert result["images"][0].size == (3, 2)
    assert result["image_urls"] == [path]
    assert result["audios"] == []
