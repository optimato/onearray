from numbers import Integral

from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)
from .errors import ArrayError
from .validation import is_valid_array_mode

__all__ = ["eye"]


def eye(n, mode=None, dtype=None, like=None):
    """Create an ``(n, n)`` identity matrix.

    ``n`` is a non-negative integer, and zero creates an empty ``(0, 0)``
    matrix. ``mode`` selects ``"numpy"``, ``"torch"`` (CPU), or
    ``"torch_cuda"``; omitting it selects NumPy. Alternatively, ``like`` may be
    a NumPy array or PyTorch tensor whose exact backend, dtype, and device
    (including its CUDA index) are copied. ``mode`` and ``like`` are mutually
    exclusive. ``dtype`` must be valid for the selected backend and overrides
    only the inferred/default dtype.

    NumPy defaults to ``float64``. Torch modes use the current
    ``torch.get_default_dtype()``. The returned matrix owns new storage and does
    not require gradients. Invalid dimensions or modes raise ``ValueError``;
    invalid references or dtypes raise ``TypeError`` or the backend dtype error.
    Requesting unavailable CUDA raises ``RuntimeError`` before allocation.
    """
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if mode is not None and like is not None:
        raise ValueError("mode and like cannot be used together")
    if like is not None:
        if isinstance(like, numpy_array_types):
            dtype = like.dtype if dtype is None else dtype
            return require_numpy().eye(n, dtype=dtype)
        if isinstance(like, torch_tensor_types):
            torch = require_torch()
            dtype = like.dtype if dtype is None else dtype
            return torch.eye(n, dtype=dtype, device=like.device)
        raise TypeError("like must be a numpy array or torch tensor")

    mode = "numpy" if mode is None else mode
    if not is_valid_array_mode(mode):
        raise ValueError(ArrayError.INVALID_ARRAY_MODE.value)
    if mode == "numpy":
        return require_numpy().eye(n, dtype=dtype)
    torch = require_torch()
    if mode == "torch_cuda" and not torch.cuda.is_available():
        raise RuntimeError(ArrayError.CUDA_NOT_AVAILABLE.value)
    device = "cuda" if mode == "torch_cuda" else "cpu"
    return torch.eye(n, dtype=dtype, device=device)
