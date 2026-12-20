"""Native device selection and CUDA-compatible Torch tensor import."""

import pytest
from infinilm import _core as core


@pytest.mark.parametrize("backend", ["mars", "metax"])
def test_provider_device_round_trip(backend):
    device = core.device(f"{backend}:0")
    assert str(device) == f"{backend}:0"
    assert device == core.device(backend, 0)
    assert core.device._from_underlying(device._underlying) == device


@pytest.mark.parametrize("backend", ["mars", "metax"])
def test_provider_runtime(backend):
    count = core.get_device_count(backend)
    if not count:
        pytest.skip(f"{backend} is unavailable")
    previous = core.get_device()
    target = core.device(backend, 0)
    try:
        core.set_device(target)
        assert core.get_device() == target
        with pytest.raises(ValueError, match="device index"):
            core.set_device(core.device(backend, count))
        assert core.get_device() == target
        assert core.from_list([1], dtype=core.int32).device == core.device("cpu")
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("requires a CUDA-compatible Torch build for tensor import")
        tensor = torch.ones(4, device="cuda:0")
        assert core.from_torch(tensor, device=target).device == target
    finally:
        core.set_device(previous)
