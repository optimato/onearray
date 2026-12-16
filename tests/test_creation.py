import numpy as np
import pytest

import onearray as oa


def test_eye_defaults_to_numpy():
    result = oa.eye(3)
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.eye(3))


def test_eye_infers_numpy_dtype_from_like():
    result = oa.eye(2, like=np.zeros(1, dtype=np.float32))
    assert result.dtype == np.float32


def test_eye_rejects_mode_with_like():
    with pytest.raises(ValueError, match="mode and like"):
        oa.eye(2, mode="numpy", like=np.zeros(1))


def test_eye_preserves_torch_device_and_dtype_from_like():
    torch = pytest.importorskip("torch")
    reference = torch.zeros(1, dtype=torch.float64)
    result = oa.eye(2, like=reference)
    assert result.device == reference.device
    assert result.dtype == reference.dtype
    assert torch.equal(result, torch.eye(2, dtype=torch.float64))
