from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["solve"]


def solve(a, b):
    """Solve one or more square linear systems ``a @ x = b``.

    ``a`` has shape ``(..., M, M)``. ``b`` may contain vectors with shape
    ``(..., M)`` or matrices with shape ``(..., M, K)``; their batch dimensions
    broadcast. A right-hand side with one fewer dimension than ``a`` is always
    interpreted as batched vectors, even when a batch extent equals ``M``. Keep
    an explicit batch dimension to express matrix columns in that ambiguous
    case.

    Both inputs must be NumPy arrays or both PyTorch tensors; tensors must share
    a device. The result preserves backend, device, and PyTorch autograd. NumPy
    uses its floating/complex promotion rules, while PyTorch requires compatible
    floating or complex dtypes. Mixed backends and devices raise ``TypeError``
    or ``ValueError``. Non-square, singular, incompatible, or unsupported-dtype
    systems raise the selected backend's linear-algebra or value error.
    """
    if isinstance(a, numpy_array_types) and isinstance(b, numpy_array_types):
        np = require_numpy()
        if a.ndim > 2 and (b.ndim == 1 or b.ndim == a.ndim - 1):
            batch_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-1])
            b = np.broadcast_to(b, batch_shape + b.shape[-1:])
            return np.linalg.solve(a, b[..., None])[..., 0]
        return np.linalg.solve(a, b)
    if isinstance(a, torch_tensor_types) and isinstance(b, torch_tensor_types):
        if a.device != b.device:
            raise ValueError("a and b must be on the same device")
        torch = require_torch()
        if a.ndim > 2 and (b.ndim == 1 or b.ndim == a.ndim - 1):
            batch_shape = torch.broadcast_shapes(a.shape[:-2], b.shape[:-1])
            b = torch.broadcast_to(b, batch_shape + b.shape[-1:])
            return torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1)
        return torch.linalg.solve(a, b)
    if isinstance(a, numpy_array_types + torch_tensor_types) and isinstance(
        b, numpy_array_types + torch_tensor_types
    ):
        raise TypeError("a and b must use the same backend")
    raise TypeError("a and b must be numpy arrays or torch tensors")
