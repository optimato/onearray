import numpy as np
import pytest

import onearray as oa


def test_math_helpers_preserve_numpy_backend_and_values():
    source = np.array([-1.0, 0.0, 1.0])

    assert isinstance(oa.sum(source), np.floating)
    assert oa.sum(source) == 0.0
    np.testing.assert_allclose(oa.exp(source), np.exp(source))
    np.testing.assert_array_equal(oa.abs(source), np.array([1.0, 0.0, 1.0]))


def test_clip_supports_one_and_two_sided_numpy_bounds():
    source = np.array([-1.0, 0.5, 2.0])
    np.testing.assert_array_equal(oa.clip(source, min=0), [0.0, 0.5, 2.0])
    np.testing.assert_array_equal(oa.clip(source, max=1), [-1.0, 0.5, 1.0])
    np.testing.assert_array_equal(oa.clip(source, min=0, max=1), [0.0, 0.5, 1.0])


def test_clip_requires_a_bound():
    with pytest.raises(ValueError, match="At least one"):
        oa.clip(np.array([1]))


def test_clip_rejects_array_bounds_and_preserves_input_dtype_nan_and_storage():
    source = np.array([1, 2, 3], dtype=np.int16)
    result = oa.clip(source, min=2)
    assert result.dtype == source.dtype
    assert not np.shares_memory(result, source)
    assert np.isnan(oa.clip(np.array([np.nan]), min=0)[0])
    with pytest.raises(TypeError, match="scalar"):
        oa.clip(source, min=np.array([0]))


def test_clip_reversed_bounds_match_backend_contract():
    np.testing.assert_array_equal(
        oa.clip(np.array([-1, 1, 3]), min=2, max=0), [0, 0, 0]
    )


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
