import numpy as np
import pytest

import onearray as oa


def test_permute_dims_matches_numpy():
    source = np.arange(24).reshape(2, 3, 4)
    result = oa.permute_dims(source, (2, 0, 1))
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.transpose(source, (2, 0, 1)))


def test_permute_dims_rejects_invalid_permutations():
    with pytest.raises(ValueError):
        oa.permute_dims(np.zeros((2, 3)), (0, 0))


def test_permute_dims_preserves_torch_autograd():
    torch = pytest.importorskip("torch")
    source = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    result = oa.permute_dims(source, (1, 0))
    result.sum().backward()
    assert result.shape == (3, 2)
    assert source.grad_fn is not None
