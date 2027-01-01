import numpy as np
import pytest

import onearray as oa


def test_math_helpers_preserve_numpy_backend_and_values():
    source = np.array([-1.0, 0.0, 1.0])

    assert isinstance(oa.sum(source), np.floating)
    assert oa.sum(source) == 0.0
    np.testing.assert_allclose(oa.exp(source), np.exp(source))
    np.testing.assert_array_equal(oa.abs(source), np.array([1.0, 0.0, 1.0]))


def test_sqrt_matches_numpy_and_preserves_backend():
    source = np.array([0.0, 1.0, 4.0])
    result = oa.sqrt(source)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [0.0, 1.0, 2.0])


def test_sqrt_preserves_zero_dimensional_numpy_array():
    result = oa.sqrt(np.array(16.0))

    assert isinstance(result, np.ndarray)
    assert result.shape == ()
    assert result.item() == 4.0
    assert oa.sqrt(result).item() == 2.0


def test_sqrt_respects_numpy_invalid_error_setting():
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        oa.sqrt(np.array(-1.0))


def test_sqrt_covers_negative_complex_integer_boolean_and_empty_numpy_inputs():
    with np.errstate(invalid="ignore"):
        assert np.isnan(oa.sqrt(np.array([-1.0]))[0])
    np.testing.assert_allclose(oa.sqrt(np.array([-1 + 0j])), np.array([1j]))
    assert oa.sqrt(np.array([4], dtype=np.int16)).dtype.kind == "f"
    assert oa.sqrt(np.array([], dtype=float)).shape == (0,)
    flags = np.array([True, False])
    result = oa.sqrt(flags)
    assert result.dtype == np.sqrt(flags).dtype
    np.testing.assert_array_equal(result, [1.0, 0.0])


@pytest.mark.parametrize("operation", [oa.sum, oa.exp, oa.abs, oa.sqrt])
@pytest.mark.parametrize("dtype", [str, object, "datetime64[D]", "timedelta64[D]"])
def test_math_helpers_reject_invalid_numpy_dtypes(operation, dtype):
    source = np.array([1], dtype=dtype)
    with pytest.raises(TypeError, match="numeric or boolean dtype"):
        operation(source)


@pytest.mark.parametrize("operation", [oa.sum, oa.exp, oa.abs, oa.sqrt])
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
