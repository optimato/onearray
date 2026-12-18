"""Backend-independent comparison helpers."""

from typing import Any

from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)
from .validation import is_array_like

__all__ = ["array_equal"]


def array_equal(left: Any, right: Any, equal_nan: bool = False) -> bool:
    """Compare two numeric or boolean array-like values exactly.

    The values are equal when their shapes and every element match. Their
    numeric dtypes and array backends may differ; no tolerance is applied.
    NaNs compare unequal unless ``equal_nan`` is true, following
    ``numpy.array_equal``.

    Returns a Python ``bool``. PyTorch inputs are detached and copied to CPU as
    needed, so cross-backend and cross-device comparisons may transfer data and
    never participate in autograd. Ragged, string-valued, and other unsupported
    inputs raise ``TypeError``.
    """
    if not is_array_like(left) or not is_array_like(right):
        raise TypeError("array_equal expects two numeric or boolean array-like values")
    if isinstance(left, torch_tensor_types) or isinstance(right, torch_tensor_types):
        torch = require_torch()

        def as_cpu_tensor(value: Any):
            if isinstance(value, torch_tensor_types):
                return value.detach().cpu()
            if isinstance(value, numpy_array_types):
                return torch.as_tensor(
                    value.copy() if not value.flags.writeable else value
                )
            return torch.as_tensor(value)

        left_tensor = as_cpu_tensor(left)
        right_tensor = as_cpu_tensor(right)
        if not equal_nan or left_tensor.shape != right_tensor.shape:
            return bool(torch.equal(left_tensor, right_tensor))
        equal = left_tensor == right_tensor
        both_nan = torch.isnan(left_tensor) & torch.isnan(right_tensor)
        return bool(torch.all(equal | both_nan))
    np = require_numpy()
    return bool(
        np.array_equal(np.asarray(left), np.asarray(right), equal_nan=equal_nan)
    )
