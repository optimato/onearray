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


def array_equal(left: Any, right: Any) -> bool:
    """Compare two numeric or boolean array-like values exactly.

    The values are equal when their shapes and every element match. Their
    numeric dtypes and array backends may differ; no tolerance is applied.
    NaNs compare unequal, following ``numpy.array_equal`` and ``torch.equal``.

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

        return bool(torch.equal(as_cpu_tensor(left), as_cpu_tensor(right)))
    np = require_numpy()
    return bool(np.array_equal(np.asarray(left), np.asarray(right)))
