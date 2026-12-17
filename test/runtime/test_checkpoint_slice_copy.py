"""Regression tests for packing checkpoint slices before TP transfers."""

import numpy as np
import pytest
from infinilm import _core


@pytest.mark.parametrize(
    "shape,axis",
    [
        ((4, 2, 24, 16), 2),  # paired expert gate/up
        ((4, 16, 24), 2),  # expert down
        ((8, 24), 1),
        ((4, 1, 24, 1), 2),
    ],
)
@pytest.mark.parametrize("rank", [0, 1])
def test_checkpoint_slice_copy(shape, axis, rank):
    src = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    offset = rank * (shape[axis] // 2)
    width = shape[axis] // 2
    view = _core.from_numpy(src).narrow(axis, offset, width)
    actual = _core.empty(view.shape, dtype=view.dtype, device="cpu")
    actual.copy_(view)
    expected = np.split(src, 2, axis=axis)[rank]
    np.testing.assert_array_equal(actual.to_numpy(), expected)


def test_overlapping_strided_copy_preserves_original_rows():
    original = np.arange(4 * 7 * 5, dtype=np.int32).reshape(4, 7, 5)
    base = _core.from_numpy(original)
    base.narrow(1, 1, 6).copy_(base.narrow(1, 0, 6))
    expected = original.copy()
    expected[:, 1:] = original[:, :-1]
    np.testing.assert_array_equal(base.to_numpy(), expected)


def test_permuted_copy_into_noncontiguous_destination():
    src = np.arange(3 * 7 * 4, dtype=np.float32).reshape(3, 7, 4)
    dst = np.zeros((3, 4, 9), dtype=np.float32)
    out = _core.from_numpy(dst)
    out.narrow(2, 1, 7).copy_(_core.from_numpy(src).permute((0, 2, 1)))
    dst[:, :, 1:8] = src.transpose(0, 2, 1)
    np.testing.assert_array_equal(out.to_numpy(), dst)
