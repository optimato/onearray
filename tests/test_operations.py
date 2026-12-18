import numpy as np
import pytest

import onearray as oa


def test_math_helpers_preserve_numpy_backend_and_values():
    source = np.array([-1.0, 0.0, 1.0])

    assert isinstance(oa.sum(source), np.floating)
    assert oa.sum(source) == 0.0
    np.testing.assert_allclose(oa.exp(source), np.exp(source))
    np.testing.assert_array_equal(oa.abs(source), np.array([1.0, 0.0, 1.0]))


def test_einsum_matches_numpy_matrix_multiplication():
    left = np.arange(6.0).reshape(2, 3)
    right = np.arange(12.0).reshape(3, 4)
    np.testing.assert_allclose(oa.einsum("ij,jk->ik", left, right), left @ right)


def test_einsum_rejects_mixed_backends():
    torch = pytest.importorskip("torch")
    with pytest.raises(TypeError, match="same backend"):
        oa.einsum("i,i->", np.ones(2), torch.ones(2))


def test_einsum_covers_reduction_diagonal_ellipsis_and_batches():
    vector = np.arange(3.0)
    matrix = np.arange(9.0).reshape(3, 3)
    batch = np.arange(24.0).reshape(2, 3, 4)
    assert oa.einsum("i->", vector) == vector.sum()
    np.testing.assert_array_equal(oa.einsum("ii->i", matrix), np.diag(matrix))
    np.testing.assert_array_equal(
        oa.einsum("...ij->...ji", batch), batch.swapaxes(-1, -2)
    )
    np.testing.assert_allclose(
        oa.einsum("...i,...i->...", batch, batch), (batch * batch).sum(-1)
    )


def test_einsum_rejects_backend_divergent_ellipsis_reduction():
    with pytest.raises(ValueError, match="ellipsis"):
        oa.einsum("...i->i", np.ones((2, 3)))


@pytest.mark.parametrize("operation", [oa.sum, oa.exp, oa.abs])
def test_math_helpers_reject_non_array_inputs(operation):
    with pytest.raises(TypeError):
        operation([1, 2])


def test_fft_and_ifft_round_trip_numpy_values():
    source = np.array([1.0, 2.0, 3.0, 4.0])

    transformed = oa.fft(source)

    assert isinstance(transformed, np.ndarray)
    np.testing.assert_allclose(oa.ifft(transformed), source)


def test_fft_helpers_match_numpy_for_axes_and_shifts():
    source = np.arange(6).reshape(2, 3)

    np.testing.assert_allclose(oa.fft(source, axis=1), np.fft.fft(source, axis=1))
    np.testing.assert_array_equal(oa.fftshift(source), np.fft.fftshift(source))
    np.testing.assert_array_equal(oa.ifftshift(source), np.fft.ifftshift(source))


def test_fftfreq_matches_numpy():
    np.testing.assert_allclose(oa.fftfreq(4, d=0.5), np.fft.fftfreq(4, d=0.5))


def test_multidimensional_fftfreq_preserves_numpy_meshgrid_container():
    result = oa.fftfreq((2, 3), d=(0.5, 1.0), mode="numpy")
    expected = np.meshgrid(
        np.fft.fftfreq(2, 0.5), np.fft.fftfreq(3, 1.0), indexing="ij"
    )

    assert type(result) is type(expected)
    assert len(result) == len(expected)
    for actual, expected_component in zip(result, expected):
        np.testing.assert_allclose(actual, expected_component)
