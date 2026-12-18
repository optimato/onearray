import numpy as np
import pytest

import onearray as oa


def test_array_equal_supports_numpy_arrays_and_sequences():
    assert oa.array_equal(np.array([1, 2]), [1, 2])
    assert not oa.array_equal(np.array([1, 2]), [1, 3])
    assert not oa.array_equal(np.ones((1, 2)), np.ones((2, 1)))
    assert oa.array_equal(np.array([], dtype=float), np.array([], dtype=int))


def test_array_equal_compares_values_across_numeric_dtypes():
    assert oa.array_equal(np.array([1], dtype=np.int64), np.array([1.0]))


def test_array_equal_supports_torch_tensors():
    torch = pytest.importorskip("torch")
    assert oa.array_equal(torch.tensor([1, 2]), torch.tensor([1, 2]))
    assert not oa.array_equal(torch.tensor([1, 2]), torch.tensor([2, 1]))


def test_array_equal_supports_scalars_zero_dimensional_and_complex_values():
    assert oa.array_equal(2, np.array(2))
    assert oa.array_equal(np.array(1 + 2j), 1 + 2j)
    assert not oa.array_equal(np.array(1 + 2j), 1 + 3j)


def test_array_equal_treats_nan_as_unequal_and_rejects_non_numeric_inputs():
    assert not oa.array_equal(np.array([np.nan]), np.array([np.nan]))
    assert oa.array_equal(
        np.array([np.nan, 1.0]), np.array([np.nan, 1.0]), equal_nan=True
    )
    with pytest.raises(TypeError):
        oa.array_equal(["one"], ["one"])


def test_array_equal_compares_numpy_and_torch_without_mutating_inputs():
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([1.0, 2.0], requires_grad=True)
    assert oa.array_equal(np.array([1, 2]), tensor)
    assert oa.array_equal(
        np.array([np.nan]), torch.tensor([float("nan")]), equal_nan=True
    )
    if torch.cuda.is_available():
        assert oa.array_equal(np.array([1, 2]), tensor.detach().cuda())
