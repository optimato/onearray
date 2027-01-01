import numpy as np
import pytest

import onearray as oa


def test_transpose_matches_numpy():
    source = np.arange(24).reshape(2, 3, 4)
    result = oa.transpose(source, (2, 0, 1))
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, np.transpose(source, (2, 0, 1)))


def test_transpose_reverses_dimensions_when_axes_are_omitted():
    source = np.arange(24).reshape(2, 3, 4)
    np.testing.assert_array_equal(oa.transpose(source), np.transpose(source))


def test_transpose_rejects_invalid_permutations():
    source = np.zeros((2, 3))
    for axes in ((0, 0), (0,), (0, 2), (0, -3)):
        with pytest.raises(ValueError):
            oa.transpose(source, axes)

    for axes in ((True, 0), (np.int64(1), 0.5)):
        with pytest.raises(TypeError):
            oa.transpose(source, axes)


def test_transpose_supports_numpy_integer_and_negative_axes():
    source = np.empty((2, 1, 0))
    permuted = oa.transpose(source, (np.int64(-1), 0, 1))
    restored = oa.transpose(permuted, (1, 2, 0))
    assert permuted.shape == (0, 2, 1)
    assert restored.shape == source.shape

    nonempty = np.arange(24).reshape(2, 3, 4)
    view = oa.transpose(nonempty, (2, 0, 1))
    assert np.shares_memory(nonempty, view)
    assert not view.flags.c_contiguous


def test_transpose_preserves_torch_autograd():
    torch = pytest.importorskip("torch")
    source = torch.arange(6.0, requires_grad=True).reshape(2, 3)
    result = oa.transpose(source, (1, 0))
    result.sum().backward()
    assert result.shape == (3, 2)
    assert torch.equal(oa.transpose(source), source.permute(1, 0))
    assert source.grad_fn is not None


@pytest.mark.parametrize("axes", [(0, -1), (2, -1)])
def test_swapaxes_matches_numpy(axes):
    source = np.arange(24).reshape(2, 3, 4)
    result = oa.swapaxes(source, axis1=axes[0], axis2=axes[1])
    np.testing.assert_array_equal(result, np.swapaxes(source, *axes))
    assert np.shares_memory(source, result)


@pytest.mark.parametrize("axes", [(0, -1), (2, -1)])
def test_swapaxes_matches_torch(axes):
    torch = pytest.importorskip("torch")
    values = torch.arange(24.0, requires_grad=True)
    source = values.reshape(2, 3, 4)
    result = oa.swapaxes(source, axis1=axes[0], axis2=axes[1])
    torch.testing.assert_close(result, torch.swapaxes(source, *axes))
    assert result.data_ptr() == source.data_ptr()
    result.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))


def test_swapaxes_rejects_array_like_input():
    with pytest.raises(TypeError, match="numpy array or torch tensor"):
        oa.swapaxes([[1, 2]], 0, 1)
