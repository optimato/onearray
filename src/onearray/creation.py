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
    """Create an identity matrix for a selected backend or reference array."""
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if mode is not None and like is not None:
        raise ValueError("mode and like cannot be used together")
    if like is not None:
        if isinstance(like, numpy_array_types):
            return require_numpy().eye(n, dtype=dtype or like.dtype)
        if isinstance(like, torch_tensor_types):
            torch = require_torch()
            return torch.eye(n, dtype=dtype or like.dtype, device=like.device)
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
