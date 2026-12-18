from ._backend import (
    numpy_array_types,
    require_numpy,
    require_torch,
    torch_tensor_types,
)

__all__ = ["permute_dims"]


def permute_dims(arr, axes):
    """Reorder an array's dimensions without copying its values.

    ``arr`` must be a NumPy array or PyTorch tensor. ``axes`` is an iterable
    containing every input dimension exactly once; negative axes count from the
    end. For example, ``(2, 0, 1)`` maps input dimension 2 to output dimension
    0, input dimension 0 to output dimension 1, and input dimension 1 to output
    dimension 2.

    The result preserves backend, device, dtype, and autograd. It is a view when
    the backend supports one, so it may share storage with the input and may be
    non-contiguous. Missing, duplicate, non-integer, and out-of-range axes raise
    ``ValueError``. A non-array input or non-iterable ``axes`` raises
    ``TypeError``.
    """
    if not isinstance(arr, numpy_array_types + torch_tensor_types):
        raise TypeError("Input must be a numpy array or torch tensor")
    try:
        axes = tuple(axes)
    except TypeError as error:
        raise TypeError("axes must be an iterable of integers") from error
    ndim = arr.ndim
    if len(axes) != ndim or any(not isinstance(axis, int) for axis in axes):
        raise ValueError("axes must contain one integer for every dimension")
    normalized = tuple(axis + ndim if axis < 0 else axis for axis in axes)
    if any(axis < 0 or axis >= ndim for axis in normalized):
        raise ValueError("axis is out of range")
    if len(set(normalized)) != ndim:
        raise ValueError("axes must not contain duplicates")
    if isinstance(arr, numpy_array_types):
        return require_numpy().transpose(arr, normalized)
    if isinstance(arr, torch_tensor_types):
        return require_torch().permute(arr, normalized)
