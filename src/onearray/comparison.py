"""Backend-preserving comparison helpers."""

from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)
from .types import Array
from .validation import is_array

__all__ = ["array_equal"]


def _numpy_array_equal(left: Array, right: Array, equal_nan: bool) -> bool:
    np = require_numpy()
    return bool(np.array_equal(left, right, equal_nan=equal_nan))


def _torch_array_equal(left: Array, right: Array, equal_nan: bool) -> bool:
    if left.device != right.device:
        raise ValueError("left and right must be on the same device")

    torch = require_torch()
    if not equal_nan or left.shape != right.shape:
        return bool(torch.equal(left, right))

    equal = left == right
    both_nan = torch.isnan(left) & torch.isnan(right)
    return bool(torch.all(equal | both_nan))


def array_equal(left: Array, right: Array, equal_nan: bool = False) -> bool:
    """Compare two arrays exactly without converting them.

    The values are equal when their shapes and every element match. Numeric
    dtypes may differ; no tolerance is applied. NaNs compare unequal unless
    ``equal_nan`` is true, following ``numpy.array_equal``.

    Parameters
    ----------
    left : Array
        First array to compare.
    right : Array
        Second array to compare.
    equal_nan : bool, optional
        Whether NaNs in the same position compare equal, by default False.

    Returns
    -------
    bool
        True when the arrays have the same shape and values; False otherwise.

    Raises
    ------
    TypeError
        If either argument is not an array or the arrays use different
        backends.
    ValueError
        If the arrays are on different devices.

    Notes
    -----
    This function never converts an argument or transfers it to another
    device. Callers must perform any required conversion explicitly.
    """
    if not is_array(left) or not is_array(right):
        raise TypeError(
            "array_equal expects two numeric or boolean arrays. "
            f"Got left={type(left).__name__} (dtype={getattr(left, 'dtype', None)}) "
            f"and right={type(right).__name__} (dtype={getattr(right, 'dtype', None)})."
        )

    if isinstance(left, numpy_array_types) and isinstance(right, numpy_array_types):
        return _numpy_array_equal(left, right, equal_nan)
    elif isinstance(left, torch_tensor_types) and isinstance(right, torch_tensor_types):
        return _torch_array_equal(left, right, equal_nan)
    else:
        left_type = type(left)
        right_type = type(right)
        raise TypeError(
            "array_equal requires left and right to use the same backend. "
            f"Got left={left_type.__module__}.{left_type.__qualname__} and "
            f"right={right_type.__module__}.{right_type.__qualname__}."
        )
