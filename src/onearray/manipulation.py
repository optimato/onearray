from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["permute_dims"]


def permute_dims(arr, axes):
    """Permute every input axis exactly once, preserving its backend."""
    axes = tuple(axes)
    if isinstance(arr, numpy_array_types):
        return require_numpy().transpose(arr, axes)
    if isinstance(arr, torch_tensor_types):
        return require_torch().permute(arr, axes)
    raise TypeError("Input must be a numpy array or torch tensor")
