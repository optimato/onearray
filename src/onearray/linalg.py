from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["solve"]


def solve(a, b):
    """Solve a square linear system, preserving backend, device, and autograd."""
    if isinstance(a, numpy_array_types) and isinstance(b, numpy_array_types):
        np = require_numpy()
        if a.ndim > 2 and b.ndim == a.ndim - 1:
            return np.linalg.solve(a, b[..., None])[..., 0]
        return np.linalg.solve(a, b)
    if isinstance(a, torch_tensor_types) and isinstance(b, torch_tensor_types):
        if a.device != b.device:
            raise ValueError("a and b must be on the same device")
        torch = require_torch()
        if a.ndim > 2 and b.ndim == a.ndim - 1:
            return torch.linalg.solve(a, b.unsqueeze(-1)).squeeze(-1)
        return torch.linalg.solve(a, b)
    if isinstance(a, numpy_array_types + torch_tensor_types) and isinstance(
        b, numpy_array_types + torch_tensor_types
    ):
        raise TypeError("a and b must use the same backend")
    raise TypeError("a and b must be numpy arrays or torch tensors")
