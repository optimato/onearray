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


def test_eye_supports_zero_size_and_explicit_numpy_dtype_override():
    result = oa.eye(0, mode="numpy", dtype=np.complex64)
    assert result.shape == (0, 0)
    assert result.dtype == np.complex64


@pytest.mark.parametrize("n", [-1, 1.5, True, "2"])
def test_eye_rejects_invalid_dimensions(n):
    with pytest.raises(ValueError, match="non-negative integer"):
        oa.eye(n)


def test_eye_rejects_invalid_numpy_dtype():
    with pytest.raises(TypeError):
        oa.eye(2, dtype="not-a-dtype")

    with pytest.raises(TypeError):
        oa.eye(2, dtype=False, like=np.zeros(1))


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


def test_eye_torch_defaults_and_dtype_override():
    torch = pytest.importorskip("torch")
    default = oa.eye(0, mode="torch")
    assert default.shape == (0, 0)
    assert default.dtype == torch.get_default_dtype()
    override = oa.eye(
        2, like=torch.zeros(1, dtype=torch.float64), dtype=torch.complex64
    )
    assert override.dtype == torch.complex64


def test_eye_reports_unavailable_cuda(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        oa.eye(2, mode="torch_cuda")


def test_eye_preserves_exact_cuda_reference_device_when_available():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    index = 1 if torch.cuda.device_count() > 1 else 0
    reference = torch.zeros(1, device=torch.device("cuda", index))
    assert oa.eye(2, like=reference).device == reference.device
