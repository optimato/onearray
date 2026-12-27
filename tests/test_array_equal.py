import numpy as np
import pytest

import onearray as oa


def test_array_equal_supports_numpy_arrays():
    assert oa.array_equal(np.array([1, 2]), np.array([1, 2]))
    assert not oa.array_equal(np.array([1, 2]), np.array([1, 3]))
    assert not oa.array_equal(np.ones((1, 2)), np.ones((2, 1)))
    assert oa.array_equal(np.array([], dtype=float), np.array([], dtype=int))


def test_array_equal_compares_values_across_numeric_dtypes():
    assert oa.array_equal(np.array([1], dtype=np.int64), np.array([1.0]))


def test_array_equal_supports_torch_tensors():
    torch = pytest.importorskip("torch")
    assert oa.array_equal(torch.tensor([1, 2]), torch.tensor([1, 2]))
    assert not oa.array_equal(torch.tensor([1, 2]), torch.tensor([2, 1]))
    assert oa.array_equal(
        torch.tensor([float("nan"), 1.0]),
        torch.tensor([float("nan"), 1.0]),
        equal_nan=True,
    )
    assert oa.array_equal(torch.tensor([1]), torch.tensor([1.0]), equal_nan=True)


def test_array_equal_supports_zero_dimensional_and_complex_arrays():
    assert oa.array_equal(np.array(2), np.array(2))
    assert oa.array_equal(np.array(1 + 2j), np.array(1 + 2j))
    assert not oa.array_equal(np.array(1 + 2j), np.array(1 + 3j))


@pytest.mark.parametrize("value", [2, [1, 2], (1, 2)])
def test_array_equal_rejects_array_like_values_without_converting(value):
    array = np.array([1, 2])
    with pytest.raises(TypeError, match="expects two .* arrays"):
        oa.array_equal(array, value)
    with pytest.raises(TypeError, match="expects two .* arrays"):
        oa.array_equal(value, array)


def test_array_equal_treats_nan_as_unequal_and_rejects_non_numeric_inputs():
    assert not oa.array_equal(np.array([np.nan]), np.array([np.nan]))
    assert oa.array_equal(
        np.array([np.nan, 1.0]), np.array([np.nan, 1.0]), equal_nan=True
    )
    with pytest.raises(TypeError):
        oa.array_equal(["one"], ["one"])


def test_array_equal_rejects_mixed_backends_without_moving_tensors():
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(TypeError, match="same backend"):
        oa.array_equal(np.array([1, 2]), tensor)
    assert tensor.device.type == "cpu"
    assert tensor.requires_grad


def test_array_equal_compares_tensors_only_on_their_existing_device():
    torch = pytest.importorskip("torch")
    assert oa.array_equal(torch.tensor([1, 2]), torch.tensor([1, 2]))
    if torch.cuda.is_available():
        left = torch.tensor([1, 2], device="cuda")
        right = torch.tensor([1, 2], device="cuda")
        assert oa.array_equal(left, right)
        with pytest.raises(ValueError, match="same device"):
            oa.array_equal(left, right.cpu())
