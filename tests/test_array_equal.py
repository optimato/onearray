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
