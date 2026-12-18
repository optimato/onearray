"""Backend-independent comparison helpers."""

from typing import Any

from ._backend import (
    require_numpy,
    require_torch,
    torch_tensor_types,
)
from .validation import is_array_like

__all__ = ["array_equal"]


def array_equal(left: Any, right: Any, equal_nan: bool = False) -> bool:
    """Compare two numeric or boolean array-like values exactly.

    The values are equal when their shapes and every element match. Numeric
    dtypes may differ; no tolerance is applied. NaNs compare unequal unless
    ``equal_nan`` is true, following ``numpy.array_equal``.

    Returns a Python ``bool``. PyTorch inputs must both be tensors on the same
    device and are compared there without an implicit transfer. Mixing NumPy
    and PyTorch raises ``TypeError``; mixing tensor devices raises ``ValueError``.
    Ragged, string-valued, and other unsupported inputs raise ``TypeError``.
    """
    if not is_array_like(left) or not is_array_like(right):
        raise TypeError("array_equal expects two numeric or boolean array-like values")
    left_is_torch = isinstance(left, torch_tensor_types)
    right_is_torch = isinstance(right, torch_tensor_types)
    if left_is_torch != right_is_torch:
        raise TypeError("left and right must use the same backend")
    if left_is_torch:
        if left.device != right.device:
            raise ValueError("left and right must be on the same device")
        torch = require_torch()
        if not equal_nan or left.shape != right.shape:
            return bool(torch.equal(left, right))
        equal = left == right
        both_nan = torch.isnan(left) & torch.isnan(right)
        return bool(torch.all(equal | both_nan))
    np = require_numpy()
    return bool(
        np.array_equal(np.asarray(left), np.asarray(right), equal_nan=equal_nan)
    )
